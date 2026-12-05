"""Tests of binary states and suites without a GPU."""
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ferrep.binary_state import save
from ferrep.contracts import make_protocol
from ferrep.prepared_inputs import load_metadata
from ferrep.resources import environment, require_profile
from ferrep.results import audit_result
from ferrep.runner import core_identity, run
from ferrep.storage import ContractError, file_hash, read, seal, unseal, write
from ferrep.suite import audit_suite, compare_suites, execute
from test_prepared_run import fixture

BINARY = '''import hashlib,json
from pathlib import Path
class Binary:
    api_version=3
    def __init__(self,*,config,classes,seed,assets): self.n=len(classes); self.epoch=0
    def train_epoch(self,samples,*,epoch): self.epoch=epoch
    def predict(self,samples): return [dict(id=s['id'],probabilities=[1.]+[0.]*(self.n-1)) for s in samples]
    def save_state(self,path): Path(path).write_bytes(str(self.epoch).encode())
    def load_state(self,path): self.epoch=int(Path(path).read_bytes())
    def state_fingerprint(self): return hashlib.sha256(str(self.epoch).encode()).hexdigest()
'''


class BinarySuiteTests(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name)
        self.adapter = self.root / 'adapter.py'
        self.adapter.write_text(BINARY)
        self.spec = self.root / 'suite.json'
        self.datasets = []
        for name in ('one', 'two', 'three'):
            cache = self.root / name
            fixture(cache, name=name)
            p = self.root / (name + '.json')
            write(p, make_protocol(load_metadata(cache)[0], epochs=2, max_seconds=60))
            self.datasets.append(dict(name=name, cache=str(cache), protocol=str(p)))
        write(self.spec, dict(schema='ferrep.suite-spec.v1', max_seconds=60, datasets=self.datasets))

    def single(self, **kwargs):
        opts = dict(cache_path=self.datasets[0]['cache'], protocol_path=self.datasets[0]['protocol'],
                    adapter_path=self.adapter, adapter_class='Binary', name='binary', config={}, api_version=3,
                    output=self.root / 'single')
        opts.update(kwargs)
        return run(**opts)

    def suite(self, name='a', **kwargs):
        opts = dict(spec_path=self.spec, adapter_path=self.adapter,
                    adapter_class='Binary', name=name, config={}, output=self.root / name)
        opts.update(kwargs)
        return execute(**opts)

    def test_binary_resume_and_best_immutable_checkpoint(self):
        self.assertEqual(self.single(max_epochs=1)['status'], 'paused')
        first = unseal(read(self.root / 'single/checkpoint.json'))
        best = first['best']['model']
        data = (self.root / 'single' / best['path']).read_bytes()
        self.assertEqual(self.single(resume=True)['status'], 'complete')
        last = unseal(read(self.root / 'single/checkpoint.json'))
        self.assertEqual(last['best']['model'], best)
        self.assertEqual((self.root / 'single' / best['path']).read_bytes(), data)
        self.assertNotEqual(last['model'], best)
        self.assertEqual(audit_result(self.root / 'single/result.json')['selected']['epoch'], 1)

    def test_corruption_stops_binary_load_and_no_result(self):
        self.single(max_epochs=1)
        state = unseal(read(self.root / 'single/checkpoint.json'))
        (self.root / 'single' / state['model']['path']).write_bytes(b'changed')
        self.assertEqual(self.single(resume=True)['status'], 'failed')
        self.assertFalse((self.root / 'single/result.json').exists())

    def test_failed_binary_save_cleans_temporary_file(self):
        class Bad:
            def save_state(self, path): Path(path).write_bytes(b'partial'); raise ValueError('failed write')
        with self.assertRaises(ValueError):
            save(Bad(), self.root)
        self.assertEqual(list((self.root / 'states').iterdir()), [])

    def test_assets_relocated_and_changed_assets_refused(self):
        path = self.root / 'weight.bin'
        path.write_bytes(b'known weight')
        record = {'weight': dict(path=str(path), sha256=file_hash(path))}
        self.single(max_epochs=1, asset_records=record)
        relocated = self.root / 'elsewhere.bin'
        path.rename(relocated)
        record['weight']['path'] = str(relocated)
        self.assertEqual(self.single(resume=True, asset_records=record)['status'], 'complete')
        relocated.write_bytes(b'changed')
        with self.assertRaisesRegex(ContractError, 'SHA256'):
            self.single(resume=True, asset_records=record)

    def test_suite_three_datasets_one_charge_and_resume(self):
        self.assertEqual(self.suite(max_epochs=1)['status'], 'paused')
        self.assertFalse((self.root / 'a/result.json').exists())
        self.assertEqual(self.suite(resume=True)['status'], 'complete')
        value = audit_suite(self.root / 'a/result.json')
        self.assertEqual(len(value['results']), 3)
        self.assertEqual(value['cost']['preparation_seconds'], 21.)
        self.assertEqual(value['cost']['total_seconds'], 21. + sum(s['charged_seconds']
                         for s in value['cost']['sessions']))
        before = (self.root / 'a/result.json').read_bytes()
        self.assertTrue(self.suite(resume=True)['reused'])
        self.assertEqual(before, (self.root / 'a/result.json').read_bytes())

    def test_suite_exhausted_total_blocks_all_children(self):
        value = read(self.spec)
        value['max_seconds'] = 21
        for row in value['datasets']:
            p = read(row['protocol'])
            p['max_seconds'] = 21
            write(row['protocol'], p, replace=True)
        write(self.spec, value, replace=True)
        self.assertEqual(self.suite()['status'], 'budget_exhausted')
        self.assertFalse((self.root / 'a/datasets').exists())
        self.assertEqual(self.suite(resume=True)['status'], 'budget_exhausted')

    def test_interruption_downtime_consumes_suite_budget(self):
        self.suite(max_epochs=1)
        ledger = read(self.root / 'a/ledger.json')
        ledger['sessions'][0].update(charged_seconds=None, started_unix=0)
        write(self.root / 'a/ledger.json', ledger, replace=True)
        self.assertEqual(self.suite(resume=True)['status'], 'budget_exhausted')
        self.assertFalse((self.root / 'a/result.json').exists())

    def test_aggregate_audit_and_comparison_without_cache_or_code(self):
        self.suite()
        self.suite('b')
        for d in self.datasets:
            shutil.rmtree(d['cache'])
        self.adapter.unlink()
        paths = [self.root / n / 'result.json' for n in ('a', 'b')]
        self.assertEqual(compare_suites(paths)['status'], 'compatible')
        x = unseal(read(paths[1]))
        x['cost']['preparation_seconds'] = 0.
        write(paths[1], seal(x), replace=True)
        with self.assertRaisesRegex(ContractError, 'cost'):
            compare_suites(paths)

    def test_suite_refuses_missing_dataset_and_changed_identity(self):
        self.suite(max_epochs=1)
        with self.assertRaisesRegex(ContractError, 'identity'):
            self.suite(resume=True, config={'different': True})
        self.suite(resume=True)
        value = unseal(read(self.root / 'a/result.json'))
        value['results'].pop()
        path = self.root / 'broken.json'
        write(path, seal(value))
        with self.assertRaisesRegex(ContractError, 'Incomplete'):
            audit_suite(path)

    def test_remote_profile_never_relaxes_origin_host_and_requires_caps(self):
        profile = dict(schema='ferrep.resources.v1', name='remote-gpu-96g', origin_machine_sha256='1' * 64)
        with patch('ferrep.resources.machine_id', return_value='1' * 64):
            with self.assertRaisesRegex(ContractError, 'originating'):
                require_profile(profile)
        limits = {'memory.max': str(96 * 1024 ** 3), 'memory.high': str(80 * 1024 ** 3), 'memory.swap.max': '0'}
        with (patch('ferrep.resources.machine_id', return_value='2' * 64),
              patch('ferrep.resources.snapshot', return_value=limits)):
            self.assertEqual(require_profile(profile)['memory.swap.max'], '0')
            limits.update({'memory.max': 'max', 'memory.high': 'max'})
            with self.assertRaisesRegex(ContractError, '96GiB'):
                require_profile(profile)

    def test_prior_check_charged_once_and_required_before_resume(self):
        check = dict(schema='ferrep.method-check.v1', status='PASS', method_source_sha256=file_hash(self.adapter),
                     assets={}, core=core_identity(), environment=environment(), charged_seconds=3.,
                     details={'diagnostic': True})
        path = self.root / 'check.json'
        write(path, seal(check))
        self.assertEqual(self.suite(prior_costs=[path], max_epochs=1)['status'], 'paused')
        with self.assertRaisesRegex(ContractError, 'identity'):
            self.suite(resume=True)
        self.assertEqual(self.suite(prior_costs=[path], resume=True)['status'], 'complete')
        result = audit_suite(self.root / 'a/result.json')
        self.assertEqual(result['cost']['sessions'][0]['charged_seconds'], 3.)
        self.assertEqual(len(result['checks']), 1)

    def test_startup_failure_before_success_is_retained_in_suite_cost(self):
        failed = dict(schema='ferrep.method-startup-failure.v1', status='FAIL',
                      method_source_sha256=file_hash(self.adapter),
                      assets={}, core=dict(version='old', source_sha256='1' * 64), environment=None, charged_seconds=2.,
                      details=dict(phase='environment', model_loaded=False))
        passed = dict(schema='ferrep.method-check.v1', status='PASS', method_source_sha256=file_hash(self.adapter),
                      assets={}, core=core_identity(), environment=environment(), charged_seconds=3., details={})
        historical = dict(passed, core=dict(version='old', source_sha256='1' * 64), charged_seconds=8.)
        paths = [self.root / 'failed.json', self.root / 'historical.json', self.root / 'passed.json']
        for path, value in zip(paths, [failed, historical, passed]):
            write(path, seal(value))
        self.assertEqual(self.suite(prior_costs=paths, max_epochs=1)['status'], 'paused')
        with self.assertRaisesRegex(ContractError, 'identity'):
            self.suite(prior_costs=paths[1:], resume=True)
        self.assertEqual(self.suite(prior_costs=paths, resume=True)['status'], 'complete')
        value = audit_suite(self.root / 'a/result.json')
        self.assertEqual([s['charged_seconds'] for s in value['cost']['sessions'][:3]], [2., 8., 3.])
        self.assertEqual(value['checks'][1], historical)
        self.assertIsNone(value['checks'][0]['environment'])

    def test_enclosing_budget_terminates_slow_child(self):
        self.adapter.write_text(BINARY.replace('self.epoch=epoch', '__import__("time").sleep(5); self.epoch=epoch'))
        spec = read(self.spec)
        spec['max_seconds'] = 25
        for entry in self.datasets:
            p = read(entry['protocol'])
            p['max_seconds'] = 25
            write(entry['protocol'], p, replace=True)
        write(self.spec, spec, replace=True)
        self.assertEqual(self.suite()['status'], 'budget_exhausted')
        self.assertFalse((self.root / 'a/result.json').exists())
        self.assertFalse((self.root / 'a/datasets/two').exists())


if __name__ == '__main__':
    unittest.main()
