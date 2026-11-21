"""Behavioral contract tests using only the standard library and synthetic inputs."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from ferrep.contracts import make_protocol, validate_manifest
from ferrep.metrics import score
from ferrep.resources import require_local
from ferrep.results import audit_result, compare
from ferrep.runner import run
from ferrep.storage import ContractError, digest, read, seal, unseal, write

PROJECT = Path(__file__).resolve().parents[2]
exec(compile((PROJECT / 'examples/synthetic/make_inputs.py').read_text(), 'make_inputs.py', 'exec'), context := {'__name__': 'fixture'})
make_dataset = context['make_dataset']

CONSTANT = '''
class Constant:
    api_version = 1
    def __init__(self, *, config, classes, seed):
        self.n = len(classes)
    def train_epoch(self, samples, *, epoch):
        assert all(set(s) == {'id', 'input', 'label'} for s in samples)
    def predict(self, samples):
        assert all(set(s) == {'id', 'input'} for s in samples)
        return [dict(id=s['id'], probabilities=[1.0] + [0.0]*(self.n-1)) for s in samples]
    def state_dict(self): return {}
    def load_state_dict(self, state): pass
'''


class CoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_local()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory(prefix='ferrep-contract-')
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)
        self.data = make_dataset()
        self.manifest = self.root / 'manifest.json'
        self.protocol = self.root / 'protocol.json'
        write(self.manifest, self.data)
        write(self.protocol, make_protocol(self.data))
        self.adapter = self.root / 'custom.py'
        self.adapter.write_text((PROJECT / 'examples/synthetic/custom_method/centroid.py').read_text())

    def execute(self, name='custom', **kwargs):
        return run(manifest_path=self.manifest, protocol_path=self.protocol,
            adapter_path=self.adapter, adapter_class='Centroid', name='external-centroid', config={},
            output=self.root / name, **kwargs)

    def test_external_method_and_saved_reference_without_its_code(self):
        baseline = self.root / 'baseline.py'
        baseline.write_text(CONSTANT)
        run(manifest_path=self.manifest, protocol_path=self.protocol, adapter_path=baseline,
            adapter_class='Constant', name='reference', config={}, output=self.root / 'reference')
        baseline.unlink()
        (self.root / 'reference/method.py').unlink()
        before = (self.root / 'reference/result.json').read_bytes()
        self.assertEqual(self.execute()['status'], 'complete')
        self.adapter.unlink()
        (self.root / 'custom/method.py').unlink()
        report = compare([self.root / 'reference/result.json', self.root / 'custom/result.json'])
        self.assertEqual(report['status'], 'compatible')
        self.assertEqual(report['uar_differences_from_first'], [0.75])
        self.assertEqual(report['compatibility'][0]['cost'], 'compatible')
        self.assertEqual(before, (self.root / 'reference/result.json').read_bytes())

    def test_resume_matches_continuous_state_and_earliest_tie(self):
        self.assertEqual(self.execute('paused', max_epochs=1)['status'], 'paused')
        self.assertFalse((self.root / 'paused/evaluation.json').exists())
        self.assertFalse((self.root / 'paused/result.json').exists())
        self.execute('paused', resume=True)
        self.execute('continuous')
        a = audit_result(self.root / 'paused/result.json')
        b = audit_result(self.root / 'continuous/result.json')
        for key in ('metrics', 'predictions', 'history', 'selected', 'method_id', 'protocol_id'):
            self.assertEqual(a[key], b[key])
        self.assertEqual(a['selected']['epoch'], 1)
        ca = unseal(read(self.root / 'paused/checkpoint.json'))
        cb = unseal(read(self.root / 'continuous/checkpoint.json'))
        self.assertEqual(ca['model'], cb['model'])
        before = (self.root / 'paused/result.json').read_bytes()
        self.assertTrue(self.execute('paused', resume=True)['reused'])
        self.assertEqual(before, (self.root / 'paused/result.json').read_bytes())
        with self.assertRaises(ContractError):
            self.execute('paused')

    def test_changed_source_refuses_resume(self):
        self.execute(max_epochs=1)
        self.adapter.write_text(self.adapter.read_text() + '\n# changed\n')
        with self.assertRaisesRegex(ContractError, 'Resume requires identical'):
            self.execute(resume=True)

    def test_group_content_and_duplicate_id_leakage(self):
        for field in ('group', 'input', 'id'):
            changed = copy.deepcopy(self.data)
            train = next(r for r in changed['samples'] if r['split'] == 'train')
            test = next(r for r in changed['samples'] if r['split'] == 'test')
            test[field] = copy.deepcopy(train[field])
            with self.assertRaises(ContractError):
                validate_manifest(changed)

    def test_changed_manifest_rejected_before_loading_adapter(self):
        changed = copy.deepcopy(self.data)
        changed['samples'][0]['input'][0] += 0.001
        write(self.manifest, changed, replace=True)
        self.adapter.write_text('raise RuntimeError("must not execute")')
        with self.assertRaisesRegex(ContractError, 'Protocol does not match'):
            self.execute()

    def test_protocol_mismatch_is_not_ranked_and_hardware_is_separate(self):
        self.execute('first')
        p = read(self.protocol)
        p['max_seconds'] += 10
        write(self.protocol, p, replace=True)
        self.execute('other')
        report = compare([self.root / 'first/result.json', self.root / 'other/result.json'])
        self.assertEqual(report['status'], 'incompatible')
        self.assertIsNone(report['uar_differences_from_first'])
        value = unseal(read(self.root / 'first/result.json'))
        value['run_id'] = 'another-hardware-run'
        value['environment']['cpu'] = 'different CPU'
        write(self.root / 'hardware.json', seal(value))
        report = compare([self.root / 'first/result.json', self.root / 'hardware.json'])
        self.assertEqual(report['status'], 'compatible')
        self.assertEqual(report['compatibility'][0]['cost'], 'incompatible')

    def test_independent_metrics_rejections_and_ties(self):
        truth = [dict(id='a', label=0), dict(id='b', label=1), dict(id='c', label=1)]
        predictions = [dict(id='c', probabilities=None), dict(id='b', probabilities=[0, 1]),
                       dict(id='a', probabilities=[0.5, 0.5])]
        result = score(truth, predictions, ['a', 'b'])
        self.assertEqual(result['confusion'], [[1, 0, 0], [0, 1, 1]])
        self.assertEqual(result['uar_fraction'], '3/4')
        self.assertEqual(result['macro_f1'], 5/6)
        for p in ([1.2, -0.2], [float('nan'), 0], [0.1, 0.1]):
            with self.assertRaises(ContractError):
                score(truth, [dict(id='a', probabilities=p)] + predictions[:2], ['a', 'b'])

    def test_corrupted_artifact_and_metrics_rejected(self):
        self.execute()
        value = read(self.root / 'custom/result.json')
        value['metrics']['uar'] = 0.42
        write(self.root / 'corrupt.json', value)
        with self.assertRaisesRegex(ContractError, 'checksum'):
            audit_result(self.root / 'corrupt.json')
        value.pop('artifact_sha256')
        write(self.root / 'resealed.json', seal(value))
        with self.assertRaisesRegex(ContractError, 'metrics differ'):
            audit_result(self.root / 'resealed.json')

    def test_worker_failure_is_not_a_completed_result(self):
        self.adapter.write_text('raise RuntimeError("deliberate adapter failure")')
        self.assertEqual(self.execute()['status'], 'failed')
        self.assertFalse((self.root / 'custom/result.json').exists())

    def test_budget_kills_slow_adapter_and_resume_cannot_reset_it(self):
        self.adapter.write_text('import time\ntime.sleep(10)\n')
        protocol = read(self.protocol)
        protocol['max_seconds'] = 2
        write(self.protocol, protocol, replace=True)
        self.assertEqual(self.execute()['status'], 'budget_exhausted')
        before = read(self.root / 'custom/ledger.json')['sessions'][0]['charged_seconds']
        self.assertEqual(self.execute(resume=True)['status'], 'budget_exhausted')
        self.assertEqual(read(self.root / 'custom/ledger.json')['sessions'][0]['charged_seconds'], before)
        self.assertFalse((self.root / 'custom/result.json').exists())

    def test_inference_only_is_separate_protocol(self):
        p = make_protocol(self.data, mode='inference_only', epochs=0)
        write(self.protocol, p, replace=True)
        self.adapter.write_text(CONSTANT.replace('class Constant:', 'class Centroid:'))
        self.execute()
        value = audit_result(self.root / 'custom/result.json')
        self.assertIsNone(value['selected'])
        self.assertEqual(value['history'], [])
        self.assertEqual(value['metrics']['uar'], 0.25)

    def test_duplicate_keys_and_nonfinite_json_refused(self):
        for raw in ('{"a":1,"a":2}', '{"a":NaN}'):
            path = self.root / 'invalid.json'
            path.write_text(raw)
            with self.assertRaises(ContractError):
                read(path)

    def test_cli_mismatch_returns_nonzero(self):
        self.execute('first')
        p = read(self.protocol)
        p['seed'] += 1
        write(self.protocol, p, replace=True)
        self.execute('second')
        result = subprocess.run([sys.executable, '-m', 'ferrep', 'compare',
            str(self.root / 'first/result.json'), str(self.root / 'second/result.json')], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertEqual(json.loads(result.stdout)['status'], 'incompatible')


if __name__ == '__main__':
    unittest.main()
