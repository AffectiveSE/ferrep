"""Tests of the preparation memory profile and of plans from versions 0.8.0 and 0.8.1."""
import copy
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from ferrep import __version__, resources
from ferrep.preparation_compat import LEGACY_CORE, LEGACY_CORES, assert_pixel_compatibility, check_execution_plan
from ferrep.storage import ContractError, file_hash, read, write
import test_prepared_cache as cache_fixtures

PROFILE = dict(schema='ferrep.resources.v1', name='remote-preparation-32g', origin_machine_sha256='1' * 64)


class PreparationResourceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.path = Path(temp.name) / 'profile.json'
        write(self.path, PROFILE)
        self.env = patch.dict(os.environ, FERREP_PREPARATION_PROFILE=str(self.path))
        self.env.start()
        self.addCleanup(self.env.stop)

    def test_explicit_remote_profile_does_not_relax_local_or_model_guard(self):
        limits = {'memory.max': str(32 * 1024**3), 'memory.high': str(24 * 1024**3), 'memory.swap.max': '0'}
        with (patch.object(resources, 'machine_id', return_value='2' * 64),
              patch.object(resources, 'snapshot', return_value=limits)):
            self.assertEqual(resources.require_preparation(), limits)
            with self.assertRaises(ContractError):
                resources.require_local()
            with self.assertRaises(ContractError):
                resources.require_profile(None)

    def test_original_host_rejected_and_bad_limits_rejected(self):
        with patch.object(resources, 'machine_id', return_value='1' * 64):
            with self.assertRaisesRegex(ContractError, 'originating'):
                resources.require_preparation()
        for key, value in [('memory.max', 'max'), ('memory.max', str(33 * 1024**3)), ('memory.high', str(25 * 1024**3)),
                           ('memory.swap.max', '1')]:
            limits = {'memory.max': str(32 * 1024**3), 'memory.high': str(24 * 1024**3), 'memory.swap.max': '0'}
            limits[key] = value
            with (patch.object(resources, 'machine_id', return_value='2' * 64),
                  patch.object(resources, 'snapshot', return_value=limits)):
                with self.assertRaises(ContractError):
                    resources.require_preparation()

    def test_default_preparation_is_still_one_gib(self):
        with (patch.dict(os.environ, FERREP_PREPARATION_PROFILE=''),
              patch.object(resources, 'require_local', return_value={'local': True}) as check):
            self.assertEqual(resources.require_preparation(), {'local': True})
            check.assert_called_once()
        wrong = dict(PROFILE, name='remote-gpu-96g')
        write(self.path, wrong, replace=True)
        with self.assertRaises(ContractError):
            resources.preparation_profile()

    def test_video_validation_cli_subprocess_inherits_preparation_profile(self):
        root = self.path.parent
        rows = []
        for split in ('train', 'validation', 'test'):
            for label in range(2):
                ident = f'{split}-{label}'
                path = root / (ident + '.mp4')
                path.write_bytes(ident.encode())
                rows.append(dict(id=ident, split=split, label=label, group=split, input=dict(
                    path=path.name, sha256=file_hash(path), bytes=path.stat().st_size, media_type='video/mp4')))
        manifest = root / 'manifest.json'
        write(manifest, dict(schema='ferrep.dataset.v2', name='resource-guard-regression',
              input_kind='video-file-v1', classes=['a', 'b'], samples=rows))
        # Only the reported limits and host are simulated.
        code = """import sys
from ferrep import resources
resources.snapshot=lambda: {'memory.max':str(32*1024**3),'memory.high':str(24*1024**3),'memory.swap.max':'0'}
resources.machine_id=lambda: '2'*64
from ferrep.cli import main
main(['validate-dataset',sys.argv[1],'--root',sys.argv[2]])
"""
        result = subprocess.run([sys.executable, '-c', code, str(manifest), str(root)],
                                capture_output=True, text=True, timeout=15)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertTrue(json.loads(result.stdout)['files_verified'])

    def test_only_registered_unchanged_pixel_path_can_reuse_old_plan(self):
        assert_pixel_compatibility()
        current = {'pipeline': [{'implementation_sha256': '2' * 64,
                                 'parameters': {'x': 1}, 'artifacts': {'tool': '3' * 64}}]}
        old = copy.deepcopy(current)
        for core in LEGACY_CORES:
            old['pipeline'][0]['implementation_sha256'] = core
            self.assertEqual(check_execution_plan(old, current)['kind'], 'registered_resource_only_compatibility')
        for key in ('parameters', 'artifacts'):
            changed = copy.deepcopy(old)
            changed['pipeline'][0][key] = {}
            with self.assertRaises(ContractError):
                check_execution_plan(changed, current)
        changed = copy.deepcopy(old)
        changed['pipeline'][0]['implementation_sha256'] = '4' * 64
        with self.assertRaises(ContractError):
            check_execution_plan(changed, current)
        with patch('ferrep.preparation_compat.PIXEL_SOURCE_HASHES', {'native_face.py': '0' * 64}):
            with self.assertRaisesRegex(ContractError, 'pixel code changed'):
                check_execution_plan(old, current)

    def test_plan_mismatch_names_the_difference(self):
        current = {'pipeline': [{'implementation_sha256': '2' * 64, 'parameters': {'dependencies': {'dlib': '19.24.6'}},
                                 'artifacts': {'ffmpeg': '3' * 64, 'ffprobe': '5' * 64}}]}
        tools = copy.deepcopy(current)
        tools['pipeline'][0]['artifacts']['ffmpeg'] = '6' * 64
        packages = copy.deepcopy(current)
        packages['pipeline'][0]['parameters']['dependencies'] = {'dlib': '20.0'}
        version = copy.deepcopy(tools)
        version['pipeline'][0]['implementation_sha256'] = '4' * 64
        for plan, reason in [(tools, 'does not match the files ffmpeg;'),
                             (packages, 'does not match the installed packages;'),
                             (version, 'does not match this version of FERrep and the files ffmpeg;')]:
            with self.assertRaisesRegex(ContractError, reason):
                check_execution_plan(plan, current)


class LegacyPreparationResumeTests(unittest.TestCase):
    def test_legacy_partial_cache_is_reused_and_actual_execution_recorded(self):
        case = cache_fixtures.CacheTests('test_complete_real_cache_structure_and_read_only_verification')
        case.setUp()
        try:
            case.plan['pipeline'][0]['implementation_sha256'] = LEGACY_CORE
            write(case.pp, case.plan, replace=True)
            self.assertEqual(case.execute(max_clips=2)['status'], 'paused')
            job = (case.out / 'job.json').read_bytes()
            frames = {p: p.read_bytes() for p in (case.out / 'clips').rglob('*') if p.is_file()}
            ledger = read(case.out / 'ledger.json')
            ledger['sessions'][0].pop('execution')
            write(case.out / 'ledger.json', ledger, replace=True)
            self.assertEqual(case.execute(resume=True)['status'], 'complete')
            self.assertEqual((case.out / 'job.json').read_bytes(), job)
            for path, data in frames.items():
                self.assertEqual(path.read_bytes(), data)
            receipt = read(case.out / 'receipt.json')
            recorded = receipt['environment']['preparation_execution_sessions']
            self.assertIn('legacy', recorded[0]['execution']['scope'])
            self.assertEqual(recorded[1]['execution']['core']['version'], __version__)
            self.assertEqual(recorded[1]['execution']['plan_compatibility']['reference_core_sha256'], LEGACY_CORE)
            self.assertEqual(receipt['charged_seconds'], sum(a['elapsed_seconds'] for a in receipt['attempts']))
        finally:
            case.doCleanups()
