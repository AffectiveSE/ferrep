"""Tests of methods running on a prepared cache; the images are fake bytes."""
import copy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from ferrep.contracts import bind, dataset_id, make_protocol
from ferrep.frame_backend import source_id
from ferrep.media import fingerprint
from ferrep.metrics import score
from ferrep.prepared_cache import verify_indices
from ferrep.prepared_inputs import load_metadata, validate_prepared
from ferrep.resources import require_local
from ferrep.results import audit_result, compare
from ferrep.runner import run
from ferrep.storage import ContractError, digest, file_hash, read, seal, unseal, write


ADAPTER = '''import json
from pathlib import Path
class Constant:
    api_version=2
    def __init__(self,*,config,classes,seed): self.n=len(classes); self.epochs=0
    def train_epoch(self,samples,*,epoch):
        assert all(s['input']['kind']=='ordered-rgb-frames-v1' for s in samples)
        self.epochs=epoch
    def predict(self,samples):
        for s in samples:
            assert set(s)=={'id','input'}
            assert Path(s['input']['index_path']).is_absolute()
            assert json.loads(Path(s['input']['index_path']).read_text())['frames']
        return [dict(id=s['id'],probabilities=[1.]+[0.]*(self.n-1)) for s in samples]
    def state_dict(self): return dict(epochs=self.epochs)
    def load_state_dict(self,state): self.epochs=state['epochs']
'''


def fixture(root, rejected=False, name='fake-video-diagnostic'):
    root.mkdir()
    manifest = dict(schema='ferrep.dataset.v2', name=name, input_kind='video-file-v1', classes=['a', 'b'],
                    samples=[dict(id=f'{part}-{label}', split=part, label=label, group=part,
                                  input=dict(path=f'{part}-{label}.mp4', sha256=digest([part, label]), bytes=1,
                                             media_type='video/mp4'))
                             for part in ('test', 'train', 'validation') for label in range(2)])
    plan = dict(schema='ferrep.preparation-plan.v1', source_data_id=dataset_id(manifest), source_kind='video-file-v1',
                pipeline=[dict(name='fake', version='test', implementation_sha256='1' * 64,
                               parameters={}, artifacts={})],
                output_kind='ordered-rgb-frames-v1', audio_used=False,
                sample_policy='preserve_all_ids_labels_splits_groups',
                failure_policy='record_rejection_no_silent_drop', cost_scope='local_sources_to_prepared_inputs',
                shared_cost_policy='charge_full_to_each_method')
    for row in manifest['samples']:
        key = digest(row['id'])
        dest = root / 'clips' / key
        dest.mkdir(parents=True)
        image = dest / '0.jpg'
        image.write_bytes(row['id'].encode())
        noface = rejected and row['label'] == 1
        record = dict(source_ordinal=0, timestamp=0., source_sha256=digest(row['id']),
                      status='no_face' if noface else 'ok', reason='diagnostic_no_face' if noface else None,
                      detector='fake', output=None)
        if not noface:
            record['output'] = dict(path=f'clips/{key}/0.jpg', width=224, height=224, color_space='RGB',
                                    **fingerprint(image))
        write(dest / 'index.json', seal(dict(schema='ferrep.frame-index.v1', id=row['id'], source_id=source_id(row),
                                             plan_id=digest(plan), frames=[record])))
    infos = verify_indices(root, manifest, plan, decode_images=False)
    receipt = dict(schema='ferrep.preparation-receipt.v1', plan_id=digest(plan), source_data_id=dataset_id(manifest),
                   samples=[i['sample'] for i in infos],
                   attempts=[dict(id='failure', status='failed', elapsed_seconds=2.),
                             dict(id='success', status='complete', elapsed_seconds=5.)],
                   charged_seconds=7., actual_reuse_seconds=0.,
                   environment={'diagnostic': 'fake-image-environment'})
    write(root / 'receipt.json', receipt)
    write(root / 'job.json', seal(dict(job_id='diagnostic', manifest=manifest, plan=plan)))
    tokens = [i['token'] for i in infos]
    write(root / 'cache.json', seal(dict(schema='ferrep.prepared-cache.v1', job_id='diagnostic', clip_indices=tokens,
                                         cache_id=digest(dict(source_data_id=dataset_id(manifest),
                                                              plan_id=digest(plan), clip_indices=tokens)),
                                         receipt_sha256=file_hash(root / 'receipt.json'))))


class PreparedRunTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): require_local()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.cache = self.folder / 'cache'
        fixture(self.cache)
        self.adapter = self.folder / 'external.py'
        self.adapter.write_text(ADAPTER)
        self.protocol = self.folder / 'protocol.json'
        self.set_protocol()

    def set_protocol(self, **kwargs):
        manifest, _ = load_metadata(self.cache)
        write(self.protocol, make_protocol(manifest, epochs=2, **kwargs), replace=True)

    def execute(self, name='a', **kwargs):
        opts = dict(cache_path=self.cache, protocol_path=self.protocol, adapter_path=self.adapter,
                    adapter_class='Constant', name=name, config={}, output=self.folder / name)
        opts.update(kwargs)
        return run(**opts)

    def result(self, name='a'): return audit_result(self.folder / name / 'result.json')

    def test_resume_relocation_charge_once_and_state_matches_continuous(self):
        self.assertEqual(self.execute(max_epochs=1)['status'], 'paused')
        original, _ = load_metadata(self.cache)
        relocated = self.folder / 'relocated'
        self.cache.rename(relocated)
        self.cache = relocated
        self.assertEqual(load_metadata(self.cache)[0], original)
        self.assertEqual(self.execute(resume=True)['status'], 'complete')
        self.assertEqual(self.execute('b')['status'], 'complete')
        a, b = self.result(), self.result('b')
        self.assertEqual(a['predictions'], b['predictions'])
        self.assertEqual(a['history'], b['history'])
        self.assertEqual(a['selected']['epoch'], 1)
        for name, value in [('a', a), ('b', b)]:
            cost = value['cost']
            self.assertEqual(cost['preparation_charged_seconds'], 7.)
            self.assertEqual(cost['charged_seconds'], 7. + sum(s['charged_seconds'] for s in cost['sessions']))
        self.assertEqual(len(a['cost']['sessions']), 2)
        self.assertEqual(unseal(read(self.folder / 'a/checkpoint.json'))
                         ['model'], unseal(read(self.folder / 'b/checkpoint.json'))['model'])

    def test_rejections_remain_in_denominator_and_cannot_be_forged(self):
        shutil.rmtree(self.cache)
        fixture(self.cache, rejected=True)
        self.set_protocol()
        self.assertEqual(self.execute()['status'], 'complete')
        result = self.result()
        self.assertEqual(result['metrics']['coverage'], .5)
        self.assertEqual(result['metrics']['uar'], .5)
        self.assertEqual(result['metrics']['n'], 2)
        for p in result['predictions']:
            p['probabilities'] = [1., 0.]
        result['metrics'] = score(result['test'], result['predictions'], result['protocol']['classes'])
        path = self.folder / 'forged.json'
        write(path, seal(result))
        with self.assertRaisesRegex(ContractError, 'rejection'):
            audit_result(path)

    def test_corrupt_bytes_fail_before_adapter_import(self):
        marker = self.folder / 'imported'
        self.adapter.write_text(f'from pathlib import Path\nPath({str(marker)!r}).touch()\n' + ADAPTER)
        next((self.cache / 'clips').rglob('*.jpg')).write_bytes(b'changed')
        self.assertEqual(self.execute()['status'], 'failed')
        self.assertFalse(marker.exists())
        self.assertFalse((self.folder / 'a/result.json').exists())

    def test_adapter_mutation_of_cache_fails_postcheck(self):
        change = ("self.epochs=epoch; d=samples[0]['input']; idx=json.loads(Path(d['index_path']).read_text()); "
                  "(Path(d['cache_root'])/idx['frames'][0]['output']['path']).write_bytes(b'changed')")
        self.adapter.write_text(ADAPTER.replace('self.epochs=epoch', change))
        self.assertEqual(self.execute()['status'], 'failed')
        self.assertFalse((self.folder / 'a/result.json').exists())

    def test_preparation_can_exhaust_budget_before_adapter_load(self):
        self.set_protocol(max_seconds=7)
        self.assertEqual(self.execute()['status'], 'budget_exhausted')
        self.assertFalse((self.folder / 'a/worker.log').exists())
        self.assertEqual(self.execute(resume=True)['status'], 'budget_exhausted')

    def test_compare_without_code_or_cache_and_cost_provenance(self):
        self.execute()
        self.execute('b')
        paths = [self.folder / n / 'result.json' for n in ('a', 'b')]
        self.adapter.unlink()
        shutil.rmtree(self.cache)
        for n in ('a', 'b'):
            (self.folder / n / 'method.py').unlink()
        self.assertEqual(compare(paths)['status'], 'compatible')
        altered = unseal(read(paths[1]))
        altered['cost']['preparation_charged_seconds'] = 0.
        write(paths[1], seal(altered), replace=True)
        with self.assertRaisesRegex(ContractError, 'charge mismatch'):
            compare(paths)

    def test_protocol_purpose_and_preparation_environment_comparability(self):
        self.execute()
        self.execute('b')
        a, b = [self.folder / n / 'result.json' for n in ('a', 'b')]
        altered = unseal(read(b))
        altered['preparation']['environment'] = {'diagnostic': 'other-host'}
        write(b, seal(altered), replace=True)
        c = compare([a, b])
        self.assertEqual(c['status'], 'compatible')
        self.assertEqual(c['compatibility'][0]['cost'], 'incompatible')
        altered['protocol']['purpose'] = 'benchmark'
        altered['protocol_id'] = digest(altered['protocol'])
        write(b, seal(altered), replace=True)
        self.assertEqual(compare([a, b])['status'], 'incompatible')

    def test_cli_plan_and_inference_only(self):
        target = self.folder / 'inference.json'
        p = subprocess.run([sys.executable, '-m', 'ferrep', 'plan-prepared-run', '--cache', str(self.cache),
                            '--output', str(target), '--mode', 'inference_only', '--epochs', '0'],
                           capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)
        self.assertEqual(self.execute(protocol_path=target)['status'], 'complete')
        self.assertEqual(self.result()['history'], [])
        p = subprocess.run([sys.executable, '-m', 'ferrep', 'run', '--cache', str(self.cache),
                            '--protocol', str(target), '--adapter', str(self.adapter) + ':Constant',
                            '--name', 'cli', '--output', str(self.folder / 'cli')], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)

    def test_changed_metadata_and_api_fail_closed(self):
        m, _ = load_metadata(self.cache)
        p = read(self.protocol)
        other = copy.deepcopy(m)
        other['samples'][0]['label'] = 1
        with self.assertRaises(ContractError):
            bind(other, p)
        other = copy.deepcopy(m)
        other['samples'][0]['input']['index_path'] = '../index.json'
        with self.assertRaises(ContractError):
            validate_prepared(other)
        self.adapter.write_text(ADAPTER.replace('api_version=2', 'api_version=1'))
        self.assertEqual(self.execute()['status'], 'failed')


if __name__ == '__main__':
    unittest.main()
