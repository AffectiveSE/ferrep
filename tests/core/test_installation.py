"""Tests of the resource profiles, doctor and bounded."""
import importlib.metadata
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch
from ferrep import installation, resources
from ferrep.storage import ContractError, write


def profile(scope='execution', device='cpu'):
    return dict(schema='ferrep.resources.v2', name='user-policy', scope=scope, device=device,
                memory_max_bytes=4 * 1024**3, memory_high_bytes=3 * 1024**3, memory_swap_max_bytes=0)


class InstallationTests(unittest.TestCase):
    def test_strict_profile_and_scope(self):
        resources.validate_profile(profile())
        for field, value in [('memory_max_bytes', 0), ('memory_high_bytes', 5 * 1024**3),
                             ('memory_high_bytes', True), ('memory_swap_max_bytes', 1), ('device', 'guess'),
                             ('scope', 'preparation')]:
            bad = profile()
            bad[field] = value
            with self.assertRaises(ContractError):
                resources.validate_profile(bad)
        with self.assertRaises(ContractError):
            resources.validate_profile(profile('preparation', 'cuda'), 'preparation')

    def test_public_limits_have_no_machine_binding_and_default_stays_local(self):
        limits = {'memory.max': str(4 * 1024**3), 'memory.high': str(3 * 1024**3), 'memory.swap.max': '0'}
        with (patch.object(resources, 'snapshot', return_value=limits),
              patch.object(resources, 'machine_id', side_effect=AssertionError('No machine binding'))):
            self.assertEqual(resources.require_profile(profile()), limits)
            with self.assertRaises(ContractError):
                resources.require_local()
            with self.assertRaises(ContractError):
                resources.require_profile(None)
        for key, value in [('memory.max', 'max'), ('memory.max', str(5 * 1024**3)), ('memory.high', 'max'),
                           ('memory.swap.max', '1')]:
            bad = dict(limits)
            bad[key] = value
            with patch.object(resources, 'snapshot', return_value=bad), self.assertRaises(ContractError):
                resources.require_profile(profile())

    def test_cpu_profile_does_not_probe_nvidia_or_import_models(self):
        with (patch.object(resources, 'require_profile'),
              patch.object(resources.subprocess, 'run', side_effect=AssertionError('No GPU query'))):
            result = resources.environment(profile())
        self.assertEqual(result['device'], 'cpu')
        self.assertNotIn('gpu', result)

    def test_preparation_profile_has_explicit_separate_scope(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'profile.json'
            write(path, profile('preparation'))
            limits = {'memory.max': str(4 * 1024**3), 'memory.high': str(3 * 1024**3), 'memory.swap.max': '0'}
            with (patch.dict(os.environ, FERREP_PREPARATION_PROFILE=str(path)),
                  patch.object(resources, 'snapshot', return_value=limits)):
                self.assertEqual(resources.require_preparation(), limits)
                with self.assertRaises(ContractError):
                    resources.require_profile(profile('preparation'))
                with self.assertRaises(ContractError):
                    resources.require_local()

    def test_doctor_core_needs_no_optional_packages(self):
        with patch.object(installation.importlib.metadata, 'version', side_effect=AssertionError('No package lookups')):
            result = installation.doctor('core')
        self.assertEqual(result['status'], 'PASS')
        self.assertEqual(result['packages'], {})
        self.assertFalse(result['model_imported'])
        self.assertFalse(result['cuda_runtime_tested'])

    def test_doctor_reports_missing_packages_without_importing_them(self):
        with (patch.object(installation.importlib.metadata, 'version',
                           side_effect=importlib.metadata.PackageNotFoundError),
              patch.object(installation.shutil, 'which', return_value=None)):
            result = installation.doctor('svfap')
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['packages']['torch']['status'], 'missing')
        self.assertEqual(result['tools']['nvidia-smi']['status'], 'missing')
        self.assertTrue(any('torch:' in issue for issue in result['issues']))

    def test_doctor_reports_tool_and_version_failures(self):
        failure = subprocess.CompletedProcess([], 18, '', 'NVML mismatch')
        with (patch.object(installation.importlib.metadata, 'version', return_value='wrong'),
              patch.object(installation.shutil, 'which', return_value='/tool'),
              patch.object(installation.subprocess, 'run', return_value=failure)):
            result = installation.doctor('fan')
        self.assertEqual(result['status'], 'FAIL')
        self.assertEqual(result['packages']['torch']['status'], 'mismatch')
        self.assertIn('NVML', result['tools']['nvidia-smi']['stderr'])

    def test_launcher_preserves_arguments_and_applies_configured_caps(self):
        with tempfile.TemporaryDirectory(prefix='profile with spaces ') as tmp:
            path = Path(tmp) / 'resources.json'
            write(path, profile('preparation'))
            python = Path(tmp) / 'python'
            python.symlink_to(sys.executable)
            def which(name): return '/usr/bin/systemd-run' if name == 'systemd-run' else str(python)
            with patch.object(installation.shutil, 'which', side_effect=which):
                args = installation.launch_arguments(path, ['python', '-c', 'literal $(not_a_shell)'])
            self.assertIn('--property=MemoryMax=' + str(4 * 1024**3), args)
            self.assertIn('--property=MemoryHigh=' + str(3 * 1024**3), args)
            self.assertIn('--property=MemorySwapMax=0', args)
            self.assertIn('--property=KillMode=control-group', args)
            self.assertIn('FERREP_PREPARATION_PROFILE=' + str(path.resolve()), args)
            # Resolving a venv's Python symlink would silently bypass its packages.
            self.assertEqual(args[-3], str(python))
            self.assertEqual(args[-1], 'literal $(not_a_shell)')
            self.assertIn('--wait', args)
            with patch.object(installation.shutil, 'which', side_effect=which):
                background = installation.launch_arguments(path, ['python', '-V'], unit='ferrep-prepare')
            self.assertIn('--unit=ferrep-prepare', background)
            self.assertIn('--collect', background)
            self.assertFalse({'--wait', '--pipe'} & set(background))
            self.assertIn('--property=MemoryMax=' + str(4 * 1024**3), background)
            with self.assertRaisesRegex(ContractError, 'must start with ferrep-'):
                installation.launch_arguments(path, ['python', '-V'], unit='prepare')

    def test_background_job_needs_linger_and_no_other_job(self):
        def systemd(linger, units):
            def run(argv, **kwargs):
                output = linger if argv[0] == 'loginctl' else units
                return subprocess.CompletedProcess(argv, 0, stdout=output, stderr='')
            return patch.object(installation.subprocess, 'run', side_effect=run)

        with systemd('no\n', ''), self.assertRaisesRegex(ContractError, 'Linger=yes required'):
            installation.check_background()
        units = 'ferrep-fan.service loaded active running /usr/bin/env ...\n'
        with systemd('yes\n', units), self.assertRaisesRegex(ContractError, 'Wait for existing job: ferrep-fan'):
            installation.check_background()
        with systemd('yes\n', ''):
            installation.check_background()

    def test_optional_requirements_match_doctor_recipes(self):
        root = Path(__file__).resolve().parents[2]

        def requirements(path):
            result = {}
            for line in path.read_text().splitlines():
                line = line.strip()
                if not line or line.startswith('#') or line.startswith('--'):
                    continue
                if line.startswith('-r '):
                    result.update(requirements(path.parent / line[3:]))
                else:
                    name, version = line.split('==')
                    result[name.lower()] = version
            return result
        for name, recipe in installation.recipes()['components'].items():
            if name == 'core':
                continue
            self.assertEqual(requirements(root / 'requirements' / (name + '.txt')),
                             {n.lower(): v for n, v in recipe['packages'].items()})


if __name__ == '__main__':
    unittest.main()
