"""Preparation and cache tests with a fake image backend."""
import copy
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import patch
from ferrep.cli import main
from ferrep.contracts import dataset_id
from ferrep.frame_backend import clip_key, make_plan, source_id
from ferrep.media import fingerprint
from ferrep.prepare_executor import prepare, run_clip
from ferrep.prepared_cache import verify_cache
from ferrep.resources import require_local
from ferrep.storage import ContractError, digest, read, seal, unseal, write


def fake_image(path):
    return dict(width=224, height=224, color_space='RGB', **fingerprint(path))


class CacheTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): require_local()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.folder = Path(self.tmp.name)
        self.data = self.folder / 'data'
        self.data.mkdir()
        self.out = self.folder / 'cache'
        self.deps = patch('ferrep.frame_backend.dependencies', return_value={'pillow': 'test-fake'})
        self.deps.start()
        self.addCleanup(self.deps.stop)
        self.images = patch('ferrep.prepared_cache.image_info', side_effect=fake_image)
        self.images.start()
        self.addCleanup(self.images.stop)
        self.manifest = dict(schema='ferrep.dataset.v3', name='mock-executor-diagnostic',
                             input_kind='aligned-jpeg-zip-v1', classes=['a', 'b'],
                             group_semantics='actor_movie_unknown',
                             archives={'a': dict(path='a.zip', sha256='1' * 64, bytes=1)},
                             samples=[dict(id=f'{part}-{label}', split=part, label=label, group=None,
                                           input=dict(archive='a', directory=f'part/{p}{label}', frames=1,
                                                      index_sha256='2' * 64, content_sha256=None))
                                      for p, part in enumerate(('train', 'validation', 'test')) for label in range(2)])
        self.manifest['samples'].sort(key=lambda r: r['id'])
        self.plan = make_plan(self.manifest)
        self.mp = self.folder / 'manifest.json'
        self.pp = self.folder / 'plan.json'
        self.rp = self.folder / 'import.json'
        write(self.mp, self.manifest)
        write(self.pp, self.plan)
        write(self.rp, seal(dict(status='imported', data_id=dataset_id(self.manifest),
                                 manifest_sha256=digest(self.manifest), elapsed_seconds=2.)))
        self.worker = patch('ferrep.prepare_executor.run_clip', side_effect=self.fake_worker)
        self.worker.start()
        self.addCleanup(self.worker.stop)

    def fake_worker(self, command, **kwargs):
        if 'validate-dataset' in command:
            return

        def arg(name):
            return command[command.index('--' + name) + 1]

        output = Path(arg('output'))
        row = next(r for r in self.manifest['samples'] if r['id'] == arg('clip'))
        key = clip_key(row)
        dest = output / 'clips' / key
        dest.mkdir(parents=True)
        image = dest / '0000001.jpg'
        image.write_bytes(('fake pixels ' + row['id']).encode())
        info = fake_image(image)
        record = dict(source_ordinal=1, timestamp=None, source_sha256=info['sha256'], status='ok', reason=None,
                      detector='provided_alignment', output=dict(path=f'clips/{key}/0000001.jpg', **info))
        write(dest / 'index.json', seal(dict(schema='ferrep.frame-index.v1', id=row['id'], source_id=source_id(row),
                                             plan_id=digest(self.plan), frames=[record])))

    def execute(self, **kwargs):
        opts = dict(manifest_path=self.mp, plan_path=self.pp, root=self.data, output=self.out,
                    import_receipt=self.rp, max_seconds=60, password=b'never-stored-secret')
        opts.update(kwargs)
        return prepare(**opts)

    def test_complete_real_cache_structure_and_read_only_verification(self):
        result = self.execute()
        self.assertEqual(result['status'], 'complete')
        verified = verify_cache(self.out)
        self.assertEqual(verified['usable_frames'], 6)
        self.assertEqual(verified['rejected_clips'], 0)
        self.assertTrue(verified['all_prepared_files_verified'])
        for path in self.out.rglob('*.json'):
            self.assertNotIn('never-stored-secret', path.read_text())
        with self.assertRaises(ContractError):
            self.execute()

    def cache_cli(self, *options):
        stdout, stderr = io.StringIO(), io.StringIO()
        with redirect_stdout(stdout), redirect_stderr(stderr), self.assertRaises(SystemExit) as exited:
            main(['verify-cache', '--output', str(self.out), *map(str, options)])
        return exited.exception.code, stdout.getvalue(), stderr.getvalue()

    def resource_profiles(self):
        profile = dict(schema='ferrep.resources.v2', name='cache-check', scope='execution', device='cuda',
                       memory_max_bytes=96 * 1024**3, memory_high_bytes=80 * 1024**3, memory_swap_max_bytes=0)
        execution = self.folder / 'execution.json'
        preparation = self.folder / 'preparation.json'
        write(execution, profile)
        write(preparation, dict(profile, scope='preparation', device='cpu'))
        return execution, preparation

    def test_cli_explicit_resource_scopes_and_read_only_cache(self):
        self.execute()
        execution, preparation = self.resource_profiles()
        before = {p: p.read_bytes() for p in self.out.rglob('*') if p.is_file()}
        self.assertEqual(self.cache_cli()[0], 0)
        # Only metadata is simulated; the real test retains its 1 GiB cgroup.
        remote = {'memory.max': str(96 * 1024**3), 'memory.high': str(80 * 1024**3), 'memory.swap.max': '0'}
        with (patch('ferrep.resources.snapshot', return_value=remote),
              patch.dict(os.environ, FERREP_PREPARATION_PROFILE=str(preparation))):
            code, _, err = self.cache_cli()
            self.assertEqual(code, 2)
            self.assertIn('MVP requires', err)
            for args in [('--preparation-mode',), ('--resource-profile', execution)]:
                code, out, err = self.cache_cli(*args)
                self.assertEqual(code, 0, err)
                self.assertEqual(json.loads(out)['status'], 'cache_verified')
                self.assertTrue(json.loads(out)['images_decoded_this_check'])
        self.assertEqual(before, {p: p.read_bytes() for p in self.out.rglob('*') if p.is_file()})

    def test_cli_profiles_do_not_relax_enforced_limits(self):
        self.execute()
        execution, preparation = self.resource_profiles()
        remote = {'memory.max': str(128 * 1024**3), 'memory.high': str(80 * 1024**3), 'memory.swap.max': '0'}
        with (patch('ferrep.resources.snapshot', return_value=remote),
              patch.dict(os.environ, FERREP_PREPARATION_PROFILE=str(preparation))):
            for args in [('--preparation-mode',), ('--resource-profile', execution)]:
                code, _, err = self.cache_cli(*args)
                self.assertEqual(code, 2)
                self.assertIn('Enforced cgroup exceeds', err)
            code, _, err = self.cache_cli('--resource-profile', preparation)
            self.assertEqual(code, 2)
            self.assertIn('scope differs', err)
            with patch.dict(os.environ, FERREP_PREPARATION_PROFILE=''):
                code, _, err = self.cache_cli('--preparation-mode')
                self.assertEqual(code, 2)
                self.assertIn('MVP requires', err)

    def test_cli_conflicting_modes_and_corrupted_cache_fail(self):
        self.execute()
        execution, preparation = self.resource_profiles()
        code, _, err = self.cache_cli('--resource-profile', execution, '--preparation-mode')
        self.assertEqual(code, 2)
        self.assertIn('not allowed with argument', err)
        next((self.out / 'clips').rglob('*.jpg')).write_bytes(b'corrupted')
        with patch.dict(os.environ, FERREP_PREPARATION_PROFILE=str(preparation)):
            for args in [('--preparation-mode',), ('--resource-profile', execution)]:
                code, _, err = self.cache_cli(*args)
                self.assertEqual(code, 2)
                self.assertIn('changed', err)

    def test_pause_resume_equals_continuous_cache_and_reuse_keeps_charge(self):
        self.assertEqual(self.execute(max_clips=2)['status'], 'paused')
        self.assertFalse((self.out / 'cache.json').exists())
        saved = {p: p.read_bytes() for p in (self.out / 'clips').rglob('*') if p.is_file()}
        self.assertEqual(self.execute(resume=True)['status'], 'complete')
        for path, data in saved.items():
            self.assertEqual(path.read_bytes(), data)
        resumed = verify_cache(self.out)
        other = self.folder / 'continuous'
        self.execute(output=other)
        self.assertEqual(resumed['cache_id'], verify_cache(other)['cache_id'])
        before = (self.out / 'receipt.json').read_bytes()
        result = self.execute(resume=True)
        self.assertEqual(result['status'], 'reused_verified_cache')
        self.assertEqual(result['charged_preparation_seconds'], resumed['charged_preparation_seconds'])
        self.assertEqual(before, (self.out / 'receipt.json').read_bytes())

    def test_selected_training_probe_retains_full_manifest_and_commits(self):
        selected = ['train-1', 'train-0']
        result = self.execute(selected_ids=selected, max_clips=1)
        self.assertEqual(result['status'], 'paused')
        self.assertFalse(result['selected_complete'])
        self.assertFalse((self.out / 'cache.json').exists())
        self.assertEqual(unseal(read(self.out / 'job.json'))['manifest'], self.manifest)
        result = self.execute(selected_ids=selected, resume=True)
        probe = unseal(read(result['probe']))
        self.assertTrue(probe['selected_complete'])
        self.assertFalse(probe['complete_cache'])
        self.assertEqual(probe['source_frames'], 2)
        self.assertEqual(probe['detector_frame_counts'], {'provided_alignment': 2})
        saved = {p: p.read_bytes() for p in (self.out / 'clips').rglob('*') if p.is_file()}
        self.assertEqual(self.execute(resume=True)['status'], 'complete')
        for path, data in saved.items():
            self.assertEqual(path.read_bytes(), data)
        self.assertEqual(len(read(self.out / 'receipt.json')['attempts']), 4)  # import + two probes + completion
        other = self.folder / 'continuous'
        self.execute(output=other)
        self.assertEqual(verify_cache(self.out)['cache_id'], verify_cache(other)['cache_id'])

    def test_probe_rejects_test_unknown_duplicate_and_empty_ids_before_work(self):
        for ids in ([], ['test-0'], ['validation-0'], ['missing'], ['train-0', 'train-0']):
            with self.assertRaisesRegex(ContractError, 'training clips'):
                self.execute(selected_ids=ids)
        self.assertFalse(self.out.exists())

    def test_probe_failure_retains_charge_and_resumes_same_selection(self):
        with patch('ferrep.prepare_executor.run_clip', side_effect=ContractError('failed decoder')):
            result = self.execute(selected_ids=['train-0'])
        self.assertEqual(result['status'], 'failed')
        self.assertFalse(result['selected_complete'])
        result = self.execute(selected_ids=['train-0'], resume=True)
        self.assertTrue(result['selected_complete'])
        self.execute(resume=True)
        self.assertEqual(read(self.out / 'receipt.json')['attempts'][1]['status'], 'failed')

    def test_corruption_and_symlink_are_not_reused(self):
        self.execute()
        path = next((self.out / 'clips').rglob('*.jpg'))
        before = path.read_bytes()
        path.write_bytes(b'changed' + before)
        with self.assertRaisesRegex(ContractError, 'changed'):
            verify_cache(self.out)
        path.unlink()
        outside = self.folder / 'outside.jpg'
        outside.write_bytes(before)
        path.symlink_to(outside)
        with self.assertRaisesRegex(ContractError, 'symlink'):
            verify_cache(self.out)

    def test_changed_budget_or_plan_refuses_resume(self):
        self.execute(max_clips=1)
        with self.assertRaisesRegex(ContractError, 'identical'):
            self.execute(resume=True, max_seconds=61)
        plan = copy.deepcopy(self.plan)
        plan['pipeline'][0]['parameters']['resize'] = 'changed'
        write(self.pp, plan, replace=True)
        with self.assertRaisesRegex(ContractError, 'exact current'):
            self.execute(resume=True)

    def test_worker_failure_is_retained_and_can_resume(self):
        original = self.fake_worker

        def fail(command, **kwargs):
            if '_prepare-worker' in command:
                raise ContractError('diagnostic worker failure')
            return original(command, **kwargs)
        with patch('ferrep.prepare_executor.run_clip', side_effect=fail):
            result = self.execute()
        self.assertEqual(result['status'], 'failed')
        self.assertFalse((self.out / 'cache.json').exists())
        self.assertEqual(self.execute(resume=True)['status'], 'complete')
        receipt = read(self.out / 'receipt.json')
        self.assertIn('failed', [a['status'] for a in receipt['attempts']])
        self.assertEqual(receipt['charged_seconds'], sum(a['elapsed_seconds'] for a in receipt['attempts']))

    def test_open_session_charges_downtime_and_cannot_reset_budget(self):
        self.execute(max_clips=1)
        ledger = read(self.out / 'ledger.json')
        ledger['sessions'][-1].update(elapsed_seconds=None, started_unix=time.time() - 70)
        write(self.out / 'ledger.json', ledger, replace=True)
        result = self.execute(resume=True)
        self.assertEqual(result['status'], 'budget_exhausted')
        self.assertFalse((self.out / 'cache.json').exists())
        self.assertGreater(result['charged_seconds'], 70)
        self.assertEqual(read(self.out / 'ledger.json')['sessions'][0]['state'], 'interrupted_downtime_charged')

    def test_cross_split_duplicate_prepared_pixels_fail_completion(self):
        def duplicate(command, **kwargs):
            self.fake_worker(command, **kwargs)
            if '_prepare-worker' not in command:
                return
            ident = command[command.index('--clip') + 1]
            key = digest(ident)
            dest = self.out / 'clips' / key
            image = dest / '0000001.jpg'
            image.write_bytes(b'same for every split')
            index = unseal(read(dest / 'index.json'))
            info = fake_image(image)
            index['frames'][0].update(source_sha256=info['sha256'], output=dict(
                path=f'clips/{key}/0000001.jpg', **info))
            write(dest / 'index.json', seal(index), replace=True)
        with patch('ferrep.prepare_executor.run_clip', side_effect=duplicate):
            result = self.execute()
        self.assertEqual(result['status'], 'failed')
        self.assertIn('crosses', result['error'])
        self.assertFalse((self.out / 'cache.json').exists())

    def test_prior_import_failure_is_charged(self):
        path = self.folder / 'failed-import.json'
        write(path, dict(status='failed', elapsed_seconds=7.))
        self.execute(previous_imports=[path])
        attempts = read(self.out / 'receipt.json')['attempts']
        self.assertEqual(attempts[0]['elapsed_seconds'], 7.)
        self.assertEqual(attempts[0]['status'], 'failed')

    def test_timeout_terminates_worker_process_group(self):
        pidfile = self.folder / 'child.pid'
        program = ('import subprocess,sys,time; '
                   'p=subprocess.Popen([sys.executable,"-c","import time; time.sleep(20)"]); '
                   'open(sys.argv[1],"w").write(str(p.pid)); time.sleep(20)')
        with (self.folder / 'timeout.log').open('wb') as log:
            with self.assertRaises(subprocess.TimeoutExpired):
                run_clip([sys.executable, '-c', program, str(pidfile)], timeout=.3, log=log)
        if pidfile.exists():
            stat = Path('/proc') / pidfile.read_text() / 'stat'
            # The process may disappear at any moment or remain as a zombie.
            deadline = time.monotonic() + 1.
            while True:
                try:
                    state = stat.read_text().split()[2]
                except (FileNotFoundError, ProcessLookupError):
                    break
                if state == 'Z':
                    break
                if time.monotonic() >= deadline:
                    self.fail('Worker descendant still running: ' + state)
                time.sleep(.01)


if __name__ == '__main__':
    unittest.main()
