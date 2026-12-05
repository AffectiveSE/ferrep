"""Tests of GPU startup errors and of their cost."""
import copy
import importlib.util
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ferrep.resources import environment
from ferrep.storage import ContractError, file_hash, read, write, unseal
from ferrep.suite import validate_checks


class GPUStartupTests(unittest.TestCase):
    def gpu_environment(self, completed=None, error=None):
        with (patch('ferrep.resources.require_profile'), patch.dict('os.environ', {'CUDA_VISIBLE_DEVICES': '0'}),
              patch('ferrep.resources.subprocess.run', return_value=completed, side_effect=error),
              patch('ferrep.resources.importlib.metadata.version', return_value='diagnostic')):
            return environment({'name': 'remote-gpu-96g'})

    def test_exit18_preserves_stdout_and_stderr(self):
        value = subprocess.CompletedProcess([], 18, 'Failed to initialize NVML: Driver/library version mismatch\n',
                                            'NVML library version: diagnostic\n')
        with self.assertRaises(ContractError) as caught:
            self.gpu_environment(value)
        for token in ('exit 18', 'Driver/library version mismatch', 'NVML library version: diagnostic'):
            self.assertIn(token, str(caught.exception))

    def test_missing_executable_and_timeout_fail_closed(self):
        for error in (FileNotFoundError('nvidia-smi missing'), subprocess.TimeoutExpired('nvidia-smi', 10)):
            with self.assertRaisesRegex(ContractError, 'could not complete'):
                self.gpu_environment(error=error)

    def test_successful_environment_identity_unchanged(self):
        result = self.gpu_environment(subprocess.CompletedProcess(
            [], 0, 'NVIDIA RTX 6000 Ada, GPU-example, 580.178.04, 49140\n', ''))
        self.assertEqual(result['device'], 'cuda:0')
        self.assertEqual(result['gpu'], 'NVIDIA RTX 6000 Ada, GPU-example, 580.178.04, 49140')

    def test_preflight_failure_has_receipt_and_does_not_import_model(self):
        location = Path(__file__).resolve().parents[2] / 'integrations/fan/check.py'
        spec = importlib.util.spec_from_file_location('fan_check_diagnostic_test', location)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weight = root / 'weight'
            weight.write_bytes(b'fake diagnostic weight')
            source = root / 'adapter.py'
            source.write_text('raise RuntimeError("must never import")\n')
            assets = root / 'assets.json'
            write(assets, {'ferplus': dict(path=str(weight), sha256=file_hash(weight))})
            profile = root / 'profile.json'
            write(profile, {'name': 'diagnostic'})
            argv = ['check.py', '--device', 'cuda', '--resource-profile', str(profile), '--cache', str(root / 'unused'),
                    '--assets', str(assets), '--adapter', str(source), '--output', str(root / 'attempt')]
            error = ContractError('nvidia-smi exit 18: NVML mismatch')
            with (patch.object(sys, 'argv', argv), patch.object(module, 'require_profile'),
                  patch.object(module, 'environment', side_effect=error),
                  patch.object(module, 'verify_cache') as cache,
                  patch.object(module.importlib.util, 'spec_from_file_location') as importer):
                with self.assertRaisesRegex(ContractError, 'exit 18'):
                    module.main()
                cache.assert_not_called()
                importer.assert_not_called()
            value = unseal(read(root / 'attempt/result.json'))
            self.assertEqual(value['schema'], 'ferrep.method-startup-failure.v1')
            self.assertEqual(value['status'], 'FAIL')
            self.assertIsNone(value['environment'])
            self.assertFalse(value['details']['model_loaded'])
            self.assertEqual(value['details']['phase'], 'environment')
            self.assertGreaterEqual(value['charged_seconds'], 1.)
            self.assertEqual(value['assets']['ferplus']['sha256'], file_hash(weight))

    def test_startup_cost_not_a_gpu_qualification_or_environment_substitute(self):
        method = dict(source_sha256='1' * 64, assets={})
        core = dict(version='new', source_sha256='2' * 64)
        env = {'gpu': 'ready'}
        fail = dict(schema='ferrep.method-startup-failure.v1', status='FAIL', method_source_sha256='1' * 64, assets={},
                    core=dict(version='old', source_sha256='3' * 64), environment=None, charged_seconds=2.,
                    details=dict(phase='environment', model_loaded=False))
        passed = dict(schema='ferrep.method-check.v1', status='PASS', method_source_sha256='1' * 64, assets={},
                      core=core, environment=env, charged_seconds=3., details={})
        validate_checks([fail, passed], method, core, env)
        with self.assertRaisesRegex(ContractError, 'Last method check'):
            validate_checks([fail], method, core, env)
        for key, bad in (('status', 'PASS'), ('environment', env),
                         ('details', {'phase': 'model', 'model_loaded': True})):
            invalid = copy.deepcopy(fail)
            invalid[key] = bad
            with self.assertRaises(ContractError):
                validate_checks([invalid, passed], method, core, env)
        wrong = copy.deepcopy(passed)
        wrong['environment'] = {'gpu': 'different'}
        with self.assertRaisesRegex(ContractError, 'identity'):
            validate_checks([fail, wrong], method, core, env)

    def test_historical_pass_counts_only_as_cost_before_current_pass(self):
        method = dict(source_sha256='1' * 64, assets={})
        core = dict(version='new', source_sha256='2' * 64)
        env = {'gpu': 'ready'}
        current = dict(schema='ferrep.method-check.v1', status='PASS', method_source_sha256='1' * 64, assets={},
                       core=core, environment=env, charged_seconds=3., details={})
        previous = copy.deepcopy(current)
        previous.update(core=dict(version='old', source_sha256='3' * 64), environment={'gpu': 'previous driver'})
        original = copy.deepcopy(previous)
        validate_checks([previous, current], method, core, env)
        self.assertEqual(previous, original)
        with self.assertRaisesRegex(ContractError, 'identity'):
            validate_checks([previous], method, core, env)
        with self.assertRaisesRegex(ContractError, 'identity'):
            validate_checks([current, previous], method, core, env)
        with self.assertRaisesRegex(ContractError, 'Duplicate'):
            validate_checks([previous, previous, current], method, core, env)
        for key, bad in (('method_source_sha256', '4' * 64), ('assets', {'different': {}}), ('environment', None),
                         ('charged_seconds', -1), ('core', {'version': 'old', 'source_sha256': 'invalid'})):
            invalid = copy.deepcopy(previous)
            invalid[key] = bad
            with self.assertRaises(ContractError):
                validate_checks([invalid, current], method, core, env)
