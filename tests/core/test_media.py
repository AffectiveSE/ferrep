"""Importer and media contract tests; tiny byte fixtures are NOT real MP4 videos."""
import copy
import json
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ferrep.contracts import bind, dataset_id, evaluation_rows, make_protocol, validate_manifest
from ferrep.media import media_path, probe_video, verify_files
from ferrep.ravdess import builtin_profile, expected_samples, import_ravdess, parse_filename, validate_profile
from ferrep.resources import require_local
from ferrep.storage import ContractError, digest, read, unseal


def small_profile():
    p = builtin_profile()
    p.update(id='test-three-actors-two-classes', classes=['neutral', 'happy'],
             emotion_to_label={'01': 0, '03': 1}, actors={'train': [1], 'validation': [2], 'test': [3]})
    return p


class MediaTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        require_local()

    def setUp(self):
        self.temporary = tempfile.TemporaryDirectory(prefix='ferrep-media-')
        self.addCleanup(self.temporary.cleanup)
        self.root = Path(self.temporary.name)
        self.data = self.root / 'videos'
        self.data.mkdir()
        self.profile = small_profile()
        self.expected = expected_samples(self.profile)
        for name in self.expected:
            (self.data / name).write_bytes(('byte fixture for ' + name).encode())
        self.out = self.root / 'imported'

    def imported(self, **kwargs):
        receipt = import_ravdess(self.data, self.out, profile=self.profile, **kwargs)
        return read(self.out / 'manifest.json'), receipt

    def test_reference_profile_and_filename_semantics(self):
        p = builtin_profile()
        rows = expected_samples(p)
        self.assertEqual(len(rows), 1056)
        self.assertEqual({s: sum(r['split'] == s for r in rows.values()) for s in p['actors']},
                         {'train': 704, 'validation': 176, 'test': 176})
        for actor in range(1, 25):
            group = [r for r in rows.values() if r['group'] == f'RAVDESS:{actor:02d}']
            self.assertEqual(len(group), 44)
            self.assertEqual(sum(r['label'] == 0 for r in group), 4)
        self.assertEqual(parse_filename('02-01-06-01-02-01-12.mp4')['actor'], 12)
        for name in ('01-01-01-02-01-01-01.mp4', '01-01-09-01-01-01-01.mp4',
                     '03-01-03-01-01-01-01.mp4', '01-01-03-01-01-01-25.mp4', 'bad.mp4'):
            with self.assertRaises(ContractError):
                parse_filename(name)

    def test_import_has_receipt_and_does_not_modify_source(self):
        before = {p.name: p.read_bytes() for p in self.data.iterdir()}
        manifest, receipt = self.imported()
        self.assertEqual(receipt['summary']['clips'], 36)
        self.assertEqual(receipt['data_id'], dataset_id(manifest))
        self.assertEqual(receipt['manifest_sha256'], digest(manifest))
        self.assertEqual(unseal(read(self.out / 'receipt.json')), receipt)
        self.assertFalse(receipt['video_metadata_checked'])
        self.assertFalse(receipt['training_ready'])
        self.assertEqual(before, {p.name: p.read_bytes() for p in self.data.iterdir()})
        with self.assertRaises(FileExistsError):
            import_ravdess(self.data, self.out, profile=self.profile)

    def test_relocation_and_directory_layout_do_not_change_data_identity(self):
        a, _ = self.imported()
        relocated = self.root / 'relocated'
        relocated.mkdir()
        for name in self.expected:
            actor = parse_filename(name)['actor']
            target = relocated / f'Actor_{actor:02d}' / name
            target.parent.mkdir(exist_ok=True)
            shutil.copyfile(self.data / name, target)
        second = self.root / 'second'
        import_ravdess(relocated, second, profile=self.profile)
        b = read(second / 'manifest.json')
        self.assertEqual(dataset_id(a), dataset_id(b))
        self.assertNotEqual(digest(a), digest(b))
        self.assertEqual(evaluation_rows(a), evaluation_rows(b))
        self.assertEqual(verify_files(b, relocated)['clips'], 36)

    def test_mutation_and_missing_file_detected_by_streaming_verification(self):
        manifest, _ = self.imported()
        filename = next(iter(self.expected))
        path = self.data / filename
        before = path.read_bytes()
        path.write_bytes(b'X' + before[1:])  # Same length, different bytes.
        with self.assertRaisesRegex(ContractError, 'size/hash mismatch'):
            verify_files(manifest, self.data)
        path.unlink()
        with self.assertRaises(FileNotFoundError):
            verify_files(manifest, self.data)

    def test_missing_and_duplicate_recordings_fail_without_manifest(self):
        first = next(iter(self.expected))
        content = (self.data / first).read_bytes()
        (self.data / first).unlink()
        with self.assertRaisesRegex(ContractError, 'Missing 1'):
            self.imported()
        self.assertEqual(read(self.out / 'status.json')['status'], 'failed')
        self.assertFalse((self.out / 'manifest.json').exists())
        (self.data / first).write_bytes(content)
        duplicate = self.data / 'duplicate'
        duplicate.mkdir()
        (duplicate / first).write_bytes(content)
        with self.assertRaisesRegex(ContractError, 'Duplicate RAVDESS'):
            import_ravdess(self.data, self.root / 'dupe-import', profile=self.profile)

    def test_empty_files_and_actor_folder_disagreement_fail(self):
        first = next(iter(self.expected))
        (self.data / first).write_bytes(b'')
        with self.assertRaisesRegex(ContractError, 'Empty media'):
            self.imported()
        (self.data / first).write_bytes(b'not-empty')
        actor = self.data / 'Actor_24'
        actor.mkdir()
        (self.data / first).rename(actor / first)
        with self.assertRaisesRegex(ContractError, 'Actor directory'):
            import_ravdess(self.data, self.root / 'folder-import', profile=self.profile)

    def test_exclusions_are_explicit_and_never_used_as_samples(self):
        extras = {'01-01-02-01-01-01-01.mp4': 'emotion_not_selected',
                  '02-01-03-01-01-01-01.mp4': 'other_modality',
                  '01-02-03-01-01-01-01.mp4': 'song_not_selected',
                  '01-01-03-01-01-01-24.mp4': 'actor_not_selected', 'README.txt': 'not_mp4'}
        for name in extras:
            (self.data / name).write_bytes(b'unselected')
        _, receipt = self.imported()
        self.assertEqual({r['path']: r['reason'] for r in receipt['excluded']}, extras)
        self.assertEqual(receipt['summary']['clips'], 36)

    def test_subject_and_content_cross_partition_leaks_fail(self):
        bad = copy.deepcopy(self.profile)
        bad['actors']['validation'] = [1]
        with self.assertRaisesRegex(ContractError, 'overlapping actor'):
            validate_profile(bad)
        names = list(self.expected)
        train = next(n for n in names if self.expected[n]['split'] == 'train')
        test = next(n for n in names if self.expected[n]['split'] == 'test')
        shutil.copyfile(self.data / train, self.data / test)
        with self.assertRaisesRegex(ContractError, 'content crosses splits'):
            self.imported()

    def test_paths_symlinks_and_output_in_dataset_are_refused(self):
        manifest, _ = self.imported()
        for dangerous in ('../outside.mp4', '/absolute.mp4', 'C:\\video.mp4', 'a//b.mp4', './a.mp4'):
            changed = copy.deepcopy(manifest)
            changed['samples'][0]['input']['path'] = dangerous
            with self.assertRaises(ContractError):
                validate_manifest(changed)
        link = self.data / 'link.mp4'
        link.symlink_to(next(self.data.glob('*.mp4')))
        with self.assertRaisesRegex(ContractError, 'symlink'):
            media_path(self.data, 'link.mp4')
        with self.assertRaisesRegex(ContractError, 'Symlink'):
            import_ravdess(self.data, self.root / 'symlink-import', profile=self.profile)
        with self.assertRaisesRegex(ContractError, 'separate output'):
            import_ravdess(self.data, self.data / 'output', profile=self.profile)

    def test_unknown_profile_and_fake_raw_video_training_are_refused(self):
        bad = builtin_profile()
        bad['modality'] = '02'
        with self.assertRaisesRegex(ContractError, 'new name'):
            validate_profile(bad)
        manifest, _ = self.imported()
        with self.assertRaisesRegex(ContractError, 'preparation/execution'):
            make_protocol(manifest)
        with self.assertRaisesRegex(ContractError, 'verified prepared cache'):
            bind(manifest, {})

    def test_probe_errors_fail_not_silent_skip(self):
        path = next(self.data.glob('*.mp4'))
        empty = subprocess.CompletedProcess([], 0, '{"streams":[]}', '')
        with patch('ferrep.media.subprocess.run', return_value=empty):
            with self.assertRaisesRegex(ContractError, 'video stream'):
                probe_video(path, 'ffprobe')
        with patch('ferrep.media.subprocess.run', side_effect=subprocess.TimeoutExpired('ffprobe', 15)):
            with self.assertRaisesRegex(ContractError, 'probe failed'):
                probe_video(path, 'ffprobe')

    def test_cli_distinguishes_schema_validation_from_file_integrity(self):
        self.imported()
        path = self.out / 'manifest.json'
        proc = subprocess.run([sys.executable, '-m', 'ferrep', 'validate-dataset',
                              str(path)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertFalse(json.loads(proc.stdout)['files_verified'])
        proc = subprocess.run([sys.executable, '-m', 'ferrep', 'validate-dataset', str(path),
                              '--root', str(self.data)], capture_output=True, text=True)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertTrue(json.loads(proc.stdout)['files_verified'])


if __name__ == '__main__':
    unittest.main()
