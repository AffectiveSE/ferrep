"""Tests of the epoch allocation and the phased suite."""
import copy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ferrep.allocation import create, decide
from ferrep.calibration import execute as calibrate
from ferrep.contracts import make_protocol
from ferrep.phased_suite import execute
from ferrep.prepared_inputs import load_metadata
from ferrep.resources import environment
from ferrep.runner import core_identity, run
from ferrep.storage import ContractError, file_hash, read, seal, unseal, write
from ferrep.suite import audit_suite, compare_suites
from test_evaluation_calibration import POLICY, WORKLOAD
from test_prepared_run import fixture

MODEL = '''import hashlib
from pathlib import Path
class Model:
    api_version=3
    def __init__(self,*,config,classes,seed,assets):self.config=config;self.n=len(classes);self.epoch=0
    def train_epoch(self,samples,*,epoch):
        assert epoch==self.epoch+1
        assert all(s['id'].startswith('train-') for s in samples)
        with open(self.config['trace'],'a') as f:f.write('train '+str(epoch)+'\\n')
        self.epoch=epoch
        return WORKLOAD
    def predict(self,samples):
        assert all(set(s)=={'id','input'} for s in samples)
        if any(s['id'].startswith('test-') for s in samples):
            assert len(list(Path(self.config['suite']).glob('datasets/*/selection.json')))==3
            with open(self.config['trace'],'a') as f:f.write('test\\n')
        return [dict(id=s['id'],probabilities=[1.]+[0.]*(self.n-1)) for s in samples]
    def save_state(self,path):Path(path).write_bytes(str(self.epoch).encode())
    def load_state(self,path):self.epoch=int(Path(path).read_bytes())
    def state_fingerprint(self):return hashlib.sha256(str(self.epoch).encode()).hexdigest()
'''.replace('WORKLOAD', WORKLOAD)


class PhasedBudgetTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.adapter = self.root / 'adapter.py'
        self.adapter.write_text(MODEL)
        self.out = self.root / 'run'
        self.config = dict(suite=str(self.out), trace=str(self.root / 'trace.txt'))
        self.spec = self.root / 'suite.json'
        self.bounds = self.root / 'bounds.json'
        self.alloc = self.root / 'allocation.json'
        self.entries = []
        self.calibrations = []
        for name in ('RAVDESS', 'CREMA-D', 'DFEW'):
            cache = self.root / name
            fixture(cache, name=name)
            protocol = self.root / (name + '.json')
            write(protocol, make_protocol(load_metadata(cache)[0],
                  epochs=2, max_seconds=3600, evaluation_policy=POLICY))
            self.entries.append(dict(name=name, cache=str(cache), protocol=str(protocol)))
            status = calibrate(cache_path=cache, protocol_path=protocol, adapter_path=self.adapter,
                               adapter_class='Model', name='toy',
                               config=self.config, output=self.root / ('cal-' + name), max_seconds=20)
            self.assertEqual(status['status'], 'complete')
            self.calibrations.append(status['receipt'])
        write(self.spec, dict(schema='ferrep.suite-spec.v2', max_seconds=3600, datasets=self.entries))
        write(self.bounds, {e['name']: dict(minimum=1, ceiling=2) for e in self.entries})
        self.check = self.root / 'check.json'
        write(self.check, seal(dict(schema='ferrep.method-check.v1', status='PASS',
                                    method_source_sha256=file_hash(self.adapter),
                                    assets={}, core=core_identity(), environment=environment(), charged_seconds=1.,
                                    details={'synthetic_test_only': True})))
        result = create(spec_path=self.spec, bounds_path=self.bounds,
                        calibration_paths=self.calibrations, check_paths=[self.check], output=self.alloc)
        self.assertEqual(result['status'], 'feasible')
        (self.root / 'trace.txt').unlink()

    def execute(self, **kwargs):
        options = dict(spec_path=self.spec, allocation_path=self.alloc, adapter_path=self.adapter,
                       adapter_class='Model',
                       name='toy', config=self.config, output=self.out)
        options.update(kwargs)
        return execute(**options)

    def test_all_training_before_any_test_and_stored_reference_only(self):
        self.assertEqual(self.execute()['status'], 'complete')
        trace = (self.root / 'trace.txt').read_text().splitlines()
        self.assertEqual(trace, ['train 1', 'train 2'] * 3 + ['test'] * 3)
        result = audit_suite(self.out / 'result.json')
        self.assertEqual(result['schema'], 'ferrep.suite-result.v3')
        self.assertEqual(result['cost']['preparation_seconds'], 21.)
        self.assertEqual(result['cost']['sessions'][4]['state'], 'allocation_planning')
        before = (self.out / 'result.json').read_bytes()
        self.assertTrue(self.execute(resume=True)['reused'])
        self.assertEqual(before, (self.out / 'result.json').read_bytes())
        for e in self.entries:
            shutil.rmtree(e['cache'])
        self.adapter.unlink()
        self.assertEqual(audit_suite(self.out / 'result.json')['status'], 'complete')

    def test_pause_resume_and_failure_after_barrier_never_retrain(self):
        self.assertEqual(self.execute(max_epochs=1)['status'], 'paused')
        self.assertFalse((self.out / 'barrier.json').exists())
        self.assertNotIn('test', (self.root / 'trace.txt').read_text())
        original = run

        def fail_test(**kwargs):
            if kwargs['phase'] == 'test':
                raise ContractError('test process failed')
            return original(**kwargs)
        with patch('ferrep.phased_suite.run', side_effect=fail_test):
            self.assertEqual(self.execute(resume=True)['status'], 'failed')
        barrier = (self.out / 'barrier.json').read_bytes()
        checkpoints = {p: p.read_bytes() for p in (self.out / 'datasets').glob('*/checkpoint.json')}
        training = (self.root / 'trace.txt').read_text()
        self.assertEqual(self.execute(resume=True)['status'], 'complete')
        self.assertEqual((self.out / 'barrier.json').read_bytes(), barrier)
        for p, data in checkpoints.items():
            self.assertEqual(p.read_bytes(), data)
        self.assertEqual((self.root / 'trace.txt').read_text(), training + 'test\n' * 3)
        self.assertIn('failed', [s['state'] for s in audit_suite(self.out / 'result.json')['cost']['sessions']])

    def test_reserve_and_unclosed_attempt_stop_before_testing(self):
        self.execute(max_epochs=1)
        ledger = read(self.out / 'ledger.json')
        ledger['sessions'][-1]['charged_seconds'] = 2000.
        write(self.out / 'ledger.json', ledger, replace=True)
        self.assertEqual(self.execute(resume=True)['status'], 'budget_exhausted')
        self.assertFalse((self.out / 'barrier.json').exists())
        self.assertFalse((self.out / 'result.json').exists())
        ledger = read(self.out / 'ledger.json')
        ledger['sessions'][-1].update(charged_seconds=None, started_unix=0)
        write(self.out / 'ledger.json', ledger, replace=True)
        self.assertEqual(self.execute(resume=True)['status'], 'budget_exhausted')
        self.assertEqual(read(self.out / 'ledger.json')['sessions'][-2]['state'], 'interrupted_downtime_charged')

    def test_tampered_selection_or_early_test_event_fails_audit(self):
        self.execute()
        v = unseal(read(self.out / 'result.json'))
        for mutation in ('early', 'selected', 'allocation'):
            bad = copy.deepcopy(v)
            if mutation == 'early':
                bad['phase_events'].insert(0, dict(phase='test', dataset='RAVDESS'))
            elif mutation == 'selected':
                bad['barrier']['selections'][0]['selection']['selected']['epoch'] = 2
            else:
                bad['allocation']['decision']['epochs']['RAVDESS'] = 99
            path = self.root / ('tampered-' + mutation + '.json')
            write(path, seal(bad))
            with self.assertRaises(ContractError):
                audit_suite(path)

    def test_epoch_admission_and_test_authorization_before_model(self):
        e = self.entries[0]
        dest = self.root / 'direct'
        options = dict(cache_path=e['cache'], protocol_path=e['protocol'], adapter_path=self.adapter,
                       adapter_class='Model',
                       name='toy', config=self.config, output=dest, api_version=3)
        self.assertEqual(run(**options, phase='train', epoch_seconds=1000, wall_limit=5)['status'], 'budget_exhausted')
        self.assertFalse((self.root / 'trace.txt').exists())
        self.assertEqual(run(**options, phase='test', resume=True)['status'], 'failed')
        self.assertFalse((self.root / 'trace.txt').exists())
        with self.assertRaisesRegex(ContractError, 'bypass'):
            run(**options, resume=True)

    def test_allocation_cost_only_math_and_failure_charges(self):
        a = unseal(read(self.alloc))
        inputs = copy.deepcopy(a['inputs'])
        for c in inputs['calibrations']:
            t = c['measurement']['timings']
            t.update(training=100., validation=100.)
            c['sessions'][-1]['charged_seconds'] = sum(t.values()) + 1
            c['charged_seconds'] = sum(s['charged_seconds'] for s in c['sessions'])
        for e in inputs['datasets']:
            e.update(minimum=1, ceiling=10)
        d = decide(inputs)
        self.assertEqual(d['status'], 'feasible')
        self.assertLessEqual(d['estimated_training_seconds'], d['training_pool_seconds'])
        self.assertTrue(all(1 <= n < 10 for n in d['epochs'].values()))
        failed = copy.deepcopy(inputs['calibrations'][0])
        failed.update(status='failed', measurement=None, charged_seconds=2000.)
        failed['sessions'] = [dict(id='new-failure', state='failed', started_unix=1., charged_seconds=2000.)]
        inputs['calibrations'].append(failed)
        self.assertEqual(decide(inputs)['status'], 'infeasible')
        inputs['calibrations'].append(failed)
        with self.assertRaisesRegex(ContractError, 'Overlapping'):
            decide(inputs)

    def test_changed_bounds_allocation_or_identity_cannot_resume(self):
        self.execute(max_epochs=1)
        changed = dict(self.config, extra=True)
        with self.assertRaisesRegex(ContractError, 'identity'):
            self.execute(resume=True, config=changed)
        a = unseal(read(self.alloc))
        a['inputs']['datasets'][0]['ceiling'] = 3
        a['decision'] = decide(a['inputs'])
        other = self.root / 'other-allocation.json'
        write(other, seal(a))
        with self.assertRaisesRegex(ContractError, 'identity'):
            self.execute(resume=True, allocation_path=other)

    def test_cli_audit_and_complete_marker(self):
        for command, path in [('audit-allocation', self.alloc)]:
            p = subprocess.run([sys.executable, '-m', 'ferrep', command, str(path)], capture_output=True, text=True)
            self.assertEqual(p.returncode, 0, p.stderr)
        self.execute()
        p = subprocess.run([sys.executable, '-m', 'ferrep', 'audit-suite',
                           str(self.out / 'result.json')], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr)

    def test_different_allocated_epochs_compare_without_reference_model(self):
        self.execute()
        a = unseal(read(self.alloc))
        for e in a['inputs']['datasets']:
            e['ceiling'] = 3
        a['decision'] = decide(a['inputs'])
        other = self.root / 'allocated-three.json'
        write(other, seal(a))
        self.assertEqual(self.execute(allocation_path=other, output=self.root / 'three')['status'], 'complete')
        self.adapter.unlink()
        for e in self.entries:
            shutil.rmtree(e['cache'])
        self.assertEqual(compare_suites([self.out / 'result.json', self.root /
                         'three/result.json'])['status'], 'compatible')

    def test_changed_checkpoint_after_barrier_refuses_test(self):
        original = run

        def fail_test(**kwargs):
            if kwargs['phase'] == 'test':
                raise ContractError('test process failed')
            return original(**kwargs)
        with patch('ferrep.phased_suite.run', side_effect=fail_test):
            self.execute()
        p = self.out / 'datasets/RAVDESS/checkpoint.json'
        state = unseal(read(p))
        state['next_epoch'] = 1
        write(p, seal(state), replace=True)
        self.assertEqual(self.execute(resume=True)['status'], 'failed')
        self.assertNotIn('test', (self.root / 'trace.txt').read_text())
        self.assertFalse((self.out / 'result.json').exists())


if __name__ == '__main__':
    unittest.main()
