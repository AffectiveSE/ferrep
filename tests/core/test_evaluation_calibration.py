"""Tests of the evaluation policy and cost calibration."""
import copy
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from ferrep.calibration import audit_receipt, execute as calibrate, validate_receipts
from ferrep.contracts import evaluation_identity, make_protocol
from ferrep.prepared_inputs import load_metadata
from ferrep.results import audit_result, compare
from ferrep.storage import ContractError, digest, read, seal, unseal, write
from ferrep.suite import audit_suite, audit_suite_value, compare_suites, execute, validate_checks
from test_binary_suite import BINARY
from test_prepared_run import ADAPTER, fixture

POLICY = dict(schema='ferrep.evaluation-policy.v1', study_sha256='1' * 64, transform_policy_sha256='2' * 64,
              budget_policy_sha256='3' * 64, recipe_policy='prespecified_method_specific_training',
              rejection_policy='retain_in_denominator')
WORKLOAD = """dict(schema='ferrep.workload.v1',optimizer_updates=1,input_presentations=len(samples),
            sample_unit='clip',unique_training_clips=len(samples),dropped_presentations=0,microbatch=len(samples),
            accumulation=1,precision='FP32',sampler_complete=True)"""
TRAIN = "assert self.epoch==epoch-1; assert all(s['id'].startswith('train-') for s in samples)"
VALIDATION = "assert all(s['id'].startswith('validation-') and set(s)=={'id','input'} for s in samples)"
# This adapter fails if it receives a sample from a wrong split.
SPY = BINARY.replace('epoch): self.epoch=epoch',
                     f'epoch):\n        {TRAIN}\n        self.epoch=epoch; return {WORKLOAD}')
SPY = SPY.replace('samples): return', f'samples):\n        {VALIDATION}\n        return')


class EvaluationCalibrationTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.cache = self.root / 'cache'
        fixture(self.cache)
        self.manifest, self.proof = load_metadata(self.cache)
        self.adapter = self.root / 'method.py'
        self.adapter.write_text(SPY)
        self.protocol = self.root / 'protocol.json'
        self.set_protocol()
        self.spec = self.root / 'suite.json'
        write(self.spec, dict(schema='ferrep.suite-spec.v2', max_seconds=60,
                              datasets=[dict(name='demo', cache=str(self.cache), protocol=str(self.protocol))]))

    def set_protocol(self, epochs=2, policy=POLICY):
        write(self.protocol, make_protocol(self.manifest, epochs=epochs,
              max_seconds=60, evaluation_policy=policy), replace=True)

    def calibration(self, **kw):
        opts = dict(cache_path=self.cache, protocol_path=self.protocol, adapter_path=self.adapter,
                    adapter_class='Binary',
                    name='example', config={}, output=self.root / 'calibration', max_seconds=40)
        opts.update(kw)
        return calibrate(**opts)

    def suite(self, name, **kw):
        opts = dict(spec_path=self.spec, adapter_path=self.adapter, adapter_class='Binary',
                    name='example', config={}, output=self.root / name)
        opts.update(kw)
        return execute(**opts)

    def test_calibration_no_test_no_metrics_full_coverage_and_checkpoint(self):
        result = self.calibration()
        self.assertEqual(result['status'], 'complete')
        c = audit_receipt(unseal(read(result['receipt'])))
        self.assertFalse(c['test_data_used'])
        self.assertFalse(c['quality_metrics_computed'])
        self.assertEqual(c['measurement']['coverage']['train']['usable'], 2)
        self.assertEqual(c['measurement']['coverage']['validation']['usable'], 2)
        self.assertEqual(c['measurement']['workload']['input_presentations'], 2)
        self.assertTrue(c['measurement']['checkpoint_roundtrip'])
        self.assertNotEqual(c['measurement']['initial_state'], c['measurement']['trained_state'])
        self.assertFalse((self.root / 'calibration/evaluation.json').exists())
        self.assertTrue(self.calibration(resume=True)['reused'])
        for field in ('test_data_used', 'quality_metrics_computed'):
            bad = copy.deepcopy(c)
            bad[field] = True
            with self.assertRaises(ContractError):
                audit_receipt(bad)
        with self.assertRaises(ContractError):
            validate_checks([c], c['method'], c['core'], c['environment'])

    def test_calibration_reset_and_charge_once_without_reusing_state(self):
        # Same source supports test only for final run; no calibration warm start.
        self.adapter.write_text(SPY.replace(VALIDATION,
                                            "assert all(set(s)=={'id','input'} for s in samples)"))
        receipt = self.calibration()['receipt']
        self.assertEqual(self.suite('final', prior_calibrations=[receipt], max_epochs=1)['status'], 'paused')
        self.assertEqual(self.suite('final', prior_calibrations=[receipt], resume=True)['status'], 'complete')
        result = audit_suite(self.root / 'final/result.json')
        self.assertEqual(result['cost']['sessions'][0]['state'], 'prior_calibration')
        self.assertEqual(result['cost']['preparation_seconds'], 7.)
        self.assertEqual(result['cost']['sessions'][0]['charged_seconds'], unseal(read(receipt))['charged_seconds'])
        bad = copy.deepcopy(result)
        bad['cost']['sessions'][0]['charged_seconds'] = 0
        with self.assertRaises(ContractError):
            audit_suite_value(seal(bad))
        c = unseal(read(receipt))
        with self.assertRaisesRegex(ContractError, 'Overlapping'):
            validate_receipts([c, c], result['method'], result['core'], result['environment'], result['protocol'])
        changed = dict(result['method'], config={'changed': True})
        with self.assertRaisesRegex(ContractError, 'identity'):
            validate_receipts([c], changed, result['core'], result['environment'], result['protocol'])

    def test_failed_attempt_restarts_and_interruption_downtime_charged(self):
        marker = self.root / 'first'
        failure = (f'if not Path({str(marker)!r}).exists():\n            Path({str(marker)!r}).touch()\n'
                   "            raise ValueError('first attempt fails')\n        ")
        self.adapter.write_text(SPY.replace(TRAIN, failure + TRAIN))
        self.assertEqual(self.calibration()['status'], 'failed')
        self.assertEqual(self.calibration(resume=True)['status'], 'complete')
        c = unseal(read(self.root / 'calibration/receipt.json'))
        self.assertEqual([s['state'] for s in c['sessions']], ['failed', 'complete'])
        # Simulate a killed parent with no closed receipt; replay is never free.
        (self.root / 'calibration/receipt.json').unlink()
        ledger = read(self.root / 'calibration/ledger.json')
        ledger['sessions'][-1].update(charged_seconds=None, started_unix=0, state='running')
        write(self.root / 'calibration/ledger.json', ledger, replace=True)
        self.assertEqual(self.calibration(resume=True)['status'], 'budget_exhausted')
        c = audit_receipt(unseal(read(self.root / 'calibration/receipt.json')))
        self.assertEqual(c['sessions'][-2]['state'], 'interrupted_downtime_charged')
        self.assertIsNone(c['measurement'])

    def test_timeout_and_partial_epoch_never_publish_success(self):
        self.adapter.write_text(SPY.replace('assert self.epoch==epoch-1;',
                                "__import__('time').sleep(10); assert self.epoch==epoch-1;"))
        result = self.calibration(max_seconds=2)
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertIsNone(audit_receipt(unseal(read(result['receipt'])))['measurement'])
        self.adapter.write_text(SPY.replace('sampler_complete=True', 'sampler_complete=False'))
        result = self.calibration(output=self.root / 'partial')
        self.assertEqual(result['status'], 'failed')
        self.assertIsNone(audit_receipt(unseal(read(result['receipt'])))['measurement'])

    def test_different_epochs_new_protocol_comparable_and_legacy_strict(self):
        self.adapter.write_text(BINARY)
        self.assertEqual(self.suite('short')['status'], 'complete')
        self.set_protocol(epochs=3)
        self.assertEqual(self.suite('long')['status'], 'complete')
        paths = [self.root / n / 'result.json' for n in ('short', 'long')]
        self.assertEqual(compare_suites(paths)['status'], 'compatible')
        children = [self.root / n / 'datasets/demo/result.json' for n in ('short', 'long')]
        self.assertEqual(compare(children)['status'], 'compatible')
        a, b = [audit_result(p) for p in children]
        self.assertEqual(a['evaluation_id'], b['evaluation_id'])
        self.assertNotEqual(a['recipe_id'], b['recipe_id'])
        # Saved-reference comparison needs neither data nor adapter.
        self.adapter.unlink()
        shutil.rmtree(self.cache)
        self.assertEqual(compare_suites(paths)['status'], 'compatible')
        for child, path in zip((a, b), children):
            child['schema'] = 'ferrep.result.v2'
            child['protocol']['schema'] = 'ferrep.protocol.v2'
            del child['protocol']['evaluation_policy']
            child['protocol_id'] = digest(child['protocol'])
            for k in ('evaluation_id', 'recipe', 'recipe_id'):
                del child[k]
            write(path, seal(child), replace=True)
        self.assertEqual(compare(children)['status'], 'incompatible')

    def test_evaluation_identity_freezes_splits_preparation_classes_seed_and_scope(self):
        p = read(self.protocol)
        identity = evaluation_identity(p)
        for key, value in [('data_id', '4' * 64), ('test_set_id', '5' * 64), ('classes', ['b', 'a']),
                           ('seed', 42), ('max_seconds', 59), ('purpose', 'benchmark')]:
            changed = dict(p, **{key: value})
            self.assertNotEqual(identity, evaluation_identity(changed))
        for key in ('study_sha256', 'transform_policy_sha256', 'budget_policy_sha256'):
            changed = copy.deepcopy(p)
            changed['evaluation_policy'][key] = '6' * 64
            self.assertNotEqual(identity, evaluation_identity(changed))
        changed = copy.deepcopy(p)
        changed['preparation']['plan_id'] = '7' * 64
        self.assertNotEqual(identity, evaluation_identity(changed))
        changed = dict(p, cost_scope='free_preparation')
        with self.assertRaises(ContractError):
            evaluation_identity(changed)

    def test_recipe_tampering_and_cross_version_suite_refused(self):
        self.adapter.write_text(BINARY)
        self.suite('valid')
        path = self.root / 'valid/datasets/demo/result.json'
        v = unseal(read(path))
        v['recipe']['epochs'] = 99
        v['recipe_id'] = digest(v['recipe'])
        write(path, seal(v), replace=True)
        with self.assertRaisesRegex(ContractError, 'recipe'):
            audit_result(path)
        spec = read(self.spec)
        spec['schema'] = 'ferrep.suite-spec.v1'
        write(self.spec, spec, replace=True)
        with self.assertRaisesRegex(ContractError, 'version'):
            self.suite('wrong')

    def test_cli_calibration_and_json_audit_without_model_or_cache(self):
        command = [sys.executable, '-m', 'ferrep', 'calibrate', '--cache', str(self.cache),
                   '--protocol', str(self.protocol), '--adapter', str(self.adapter) +
                   ':Binary', '--name', 'example', '--output', str(self.root / 'cli'),
                   '--max-seconds', '40']
        p = subprocess.run(command, capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)
        self.adapter.unlink()
        shutil.rmtree(self.cache)
        p = subprocess.run([sys.executable, '-m', 'ferrep', 'audit-calibration',
                           str(self.root / 'cli/receipt.json')], capture_output=True, text=True)
        self.assertEqual(p.returncode, 0, p.stderr + p.stdout)

    def test_cache_corruption_prevents_adapter_import(self):
        marker = self.root / 'imported'
        self.adapter.write_text(f'from pathlib import Path\nPath({str(marker)!r}).touch()\n' + SPY)
        next((self.cache / 'clips').rglob('*.jpg')).write_bytes(b'changed')
        self.assertEqual(self.calibration()['status'], 'failed')
        self.assertFalse(marker.exists())
        self.assertIsNone(audit_receipt(unseal(read(self.root / 'calibration/receipt.json')))['measurement'])

    def test_api2_calibration_and_preparation_identity(self):
        self.adapter.write_text(ADAPTER.replace('self.epochs=epoch', 'self.epochs=epoch; return ' + WORKLOAD))
        cpath = self.calibration(adapter_class='Constant', api_version=2)['receipt']
        c = audit_receipt(unseal(read(cpath)))
        self.assertTrue(c['measurement']['checkpoint_roundtrip'])
        bad = dict(c, preparation_id='9' * 64)
        write(cpath, seal(bad), replace=True)
        with self.assertRaisesRegex(ContractError, 'preparation'):
            self.suite('mismatch', adapter_class='Constant', api_version=2, prior_calibrations=[cpath])


if __name__ == '__main__':
    unittest.main()
