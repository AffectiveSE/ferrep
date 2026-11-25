"""CREMA-D, DFEW and preparation contract tests; tiny byte fixtures are not real FLV/JPEG files."""
import copy
import hashlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from zipfile import ZipFile, ZipInfo

from ferrep.contracts import bind, dataset_id, validate_manifest
from ferrep.cremad import builtin_profile, expected_samples, import_cremad, parse_filename
from ferrep.dfew import builtin_profile as dfew_profile, frame_groups, import_dfew, split_rows, verify_archives
from ferrep.media import fingerprint, verify_files
from ferrep.preparation import validate_plan, validate_receipt
from ferrep.resources import require_local
from ferrep.storage import ContractError, digest, read, unseal


def preparation_plan(manifest):
    step = dict(name='test_decoder', version='test', implementation_sha256='1' * 64,
                parameters={'ordering': 'native'}, artifacts={})
    return dict(schema='ferrep.preparation-plan.v1', source_data_id=dataset_id(manifest),
                source_kind=manifest['input_kind'], pipeline=[step],
                output_kind='ordered-rgb-frames-v1', audio_used=False,
                sample_policy='preserve_all_ids_labels_splits_groups', failure_policy='record_rejection_no_silent_drop',
                cost_scope='local_sources_to_prepared_inputs', shared_cost_policy='charge_full_to_each_method')


class IngestionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls): require_local()

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.data = self.root / 'data'
        self.data.mkdir()
        self.out = self.root / 'out'

    def crema(self):
        p = builtin_profile()
        p.update(id='tiny-crema', classes=['neutral', 'happy'], emotion_to_label={'NEU': 0, 'HAP': 1},
                 actors={'train': [1001], 'validation': [1002], 'test': [1003]}, sentences=['DFA'])
        for name in expected_samples(p):
            (self.data / name).write_bytes(('fake FLV ' + name).encode())
        return p

    def dfew(self):
        p = dfew_profile()
        p.update(id='tiny-dfew', classes=['neutral', 'happy'], label_map={'1': 0, '2': 1},
                 validation_fraction=.25, expected_clips=44, duplicate_exclusions=[])
        (self.data / 'EmoLabel_DataSplit').mkdir()
        (self.data / 'Clip').mkdir()
        for split, ids in [('train', range(1, 37)), ('test', range(37, 45))]:
            name = f'{split}(single-labeled)'
            with ZipFile(self.data / 'EmoLabel_DataSplit' / f'{name}.zip', 'w') as archive:
                archive.writestr(f'{name}/set_1.csv', 'video_name,label\n' + ''.join(f'{i},{1 + i % 2}\n' for i in ids))
        rows = split_rows(self.data, b'test', p)
        duplicate = min(i for i, r in rows.items() if r['split'] == 'train')
        ref = 37
        data = b'duplicate fake JPEG'
        sequence_hash = hashlib.sha256(hashlib.sha256(data).digest()).hexdigest()
        p['duplicate_exclusions'] = [dict(id=duplicate, reference_id=ref, original_partition='train',
                                          reference_partition='test', frames=1, content_sha256=sequence_hash,
                                          reason='test exclusion')]
        for number in range(1, 12):
            top = f'clip_224x224_part_{number}'
            with ZipFile(self.data / 'Clip' / f'{top}.zip', 'w') as archive:
                for ident in range((number - 1) * 4 + 1, number * 4 + 1):
                    archive.writestr(f'{top}/{ident:05d}/{ident:05d}_1.jpg',
                                     data if ident in (duplicate, ref) else f'fake JPEG {ident}'.encode())
        p['archive_sha256'] = {r: fingerprint(self.data / r)['sha256'] for r in p['archive_sha256']}
        return p

    def test_crema_profile_and_semantics(self):
        rows = expected_samples(builtin_profile())
        self.assertEqual(len(rows), 2184)
        self.assertEqual([sum(r['split'] == s for r in rows.values())
                         for s in ('train', 'validation', 'test')], [1296, 432, 456])
        self.assertEqual(parse_filename('1001_DFA_ANG_XX.flv')['emotion'], 'ANG')
        for name in ('1000_DFA_ANG_XX.flv', '1092_DFA_ANG_XX.flv', '1001_BAD_ANG_XX.flv', '1001_DFA_BAD_XX.flv'):
            with self.assertRaises(ContractError):
                parse_filename(name)

    def test_crema_import_and_independent_verification(self):
        p = self.crema()
        before = {x.name: x.read_bytes() for x in self.data.iterdir()}
        receipt = import_cremad(self.data, self.out, profile=p)
        manifest = read(self.out / 'manifest.json')
        self.assertEqual(unseal(read(self.out / 'receipt.json')), receipt)
        self.assertEqual(verify_files(manifest, self.data)['clips'], 6)
        self.assertEqual(before, {x.name: x.read_bytes() for x in self.data.iterdir()})
        self.assertFalse(receipt['training_ready'])
        with self.assertRaises(FileExistsError):
            import_cremad(self.data, self.out, profile=p)

    def test_crema_pointer_missing_duplicate_and_exclusions(self):
        p = self.crema()
        selected = next(iter(expected_samples(p)))
        path = self.data / selected
        path.write_text('version https://git-lfs.github.com/spec/v1\noid sha256:test\n')
        with self.assertRaisesRegex(ContractError, 'LFS pointer'):
            import_cremad(self.data, self.out, profile=p)
        self.assertEqual(read(self.out / 'status.json')['status'], 'failed')
        path.unlink()
        with self.assertRaisesRegex(ContractError, 'Missing'):
            import_cremad(self.data, self.root / 'missing', profile=p)
        path.write_bytes(b'actual fixture')
        (self.data / '1001_DFA_ANG_XX.flv').write_bytes(b'excluded emotion')
        receipt = import_cremad(self.data, self.root / 'selected', profile=p)
        self.assertEqual(receipt['excluded_counts'], {'emotion_not_selected': 1})
        (self.data / 'nested').mkdir()
        (self.data / 'nested' / selected).write_bytes(b'duplicate')
        with self.assertRaisesRegex(ContractError, 'Duplicate'):
            import_cremad(self.data, self.root / 'duplicate', profile=p)

    def test_dfew_import_hashes_exclusion_unknown_groups_and_relocation(self):
        p = self.dfew()
        with patch('ferrep.dfew.builtin_profile', return_value=p):
            result = import_dfew(self.data, self.out, password=b'test')
        m = read(self.out / 'manifest.json')
        self.assertEqual(result['summary']['clips'], 43)
        self.assertEqual(result['duplicate_candidate_frames_hashed'], 2)
        self.assertEqual(len(result['excluded']), 1)
        self.assertTrue(all(r['group'] is None for r in m['samples']))
        self.assertFalse(result['actor_movie_disjointness_verified'])
        self.assertFalse(result['full_decode_checked'])
        moved = copy.deepcopy(m)
        for a in moved['archives'].values():
            a['path'] = 'new/' + a['path']
        self.assertEqual(dataset_id(m), dataset_id(moved))
        self.assertTrue(verify_archives(m, self.data)['archive_files_verified'])
        first = next(iter(m['archives'].values()))
        with (self.data / first['path']).open('ab') as stream:
            stream.write(b'changed')
        with self.assertRaisesRegex(ContractError, 'Archive bytes changed'):
            verify_archives(m, self.data)
        with self.assertRaises(ContractError):
            bind(m, {})

    def test_dfew_changed_archive_or_unresolved_leak_fails(self):
        p = self.dfew()
        bad = copy.deepcopy(p)
        bad['archive_sha256'][next(iter(bad['archive_sha256']))] = '0' * 64
        with patch('ferrep.dfew.builtin_profile', return_value=bad):
            with self.assertRaisesRegex(ContractError, 'hash mismatch'):
                import_dfew(self.data, self.out, password=b'test')
        p['duplicate_exclusions'] = []
        with patch('ferrep.dfew.builtin_profile', return_value=p):
            with self.assertRaisesRegex(ContractError, 'crosses splits'):
                import_dfew(self.data, self.root / 'leak', password=b'test')

    def test_dfew_index_safety_and_numeric_frame_order(self):
        path = self.root / 'frames.zip'
        top = 'clip_224x224_part_1'
        with ZipFile(path, 'w') as archive:
            for n in (10, 9, 11):
                archive.writestr(f'{top}/00001/00001_{n}.jpg', str(n).encode())
        with ZipFile(path) as archive:
            self.assertEqual([r[0] for r in frame_groups(archive, top)[1]], [9, 10, 11])
        with ZipFile(path, 'w') as archive:
            for n in (1, 4, 10):
                archive.writestr(f'{top}/00001/00001_{n}.jpg', str(n).encode())
        with ZipFile(path) as archive:
            self.assertEqual([r[0] for r in frame_groups(archive, top)[1]], [1, 4, 10])
        for name in ('../escape.jpg', f'{top}/00001/00002_1.jpg', f'{top}/00001/00001_01.jpg'):
            with ZipFile(path, 'w') as archive:
                archive.writestr(f'{top}/00001/00001_1.jpg', b'one')
                archive.writestr(name, b'two')
            with ZipFile(path) as archive:
                with self.assertRaises(ContractError):
                    frame_groups(archive, top)
        with ZipFile(path, 'w') as archive:
            info = ZipInfo(f'{top}/00001/00001_1.jpg')
            info.external_attr = (0o120777 << 16)
            archive.writestr(info, b'target')
        with ZipFile(path) as archive:
            with self.assertRaises(ContractError):
                frame_groups(archive, top)

    def test_sequence_group_semantics_cannot_invent_actor_ids(self):
        p = self.dfew()
        with patch('ferrep.dfew.builtin_profile', return_value=p):
            import_dfew(self.data, self.out, password=b'test')
        m = read(self.out / 'manifest.json')
        m['samples'][0]['group'] = 'invented'
        with self.assertRaisesRegex(ContractError, 'must be null'):
            validate_manifest(m)

    def test_preparation_preserves_task_and_charges_failed_attempts(self):
        p = self.crema()
        import_cremad(self.data, self.out, profile=p)
        m = read(self.out / 'manifest.json')
        plan = preparation_plan(m)
        validate_plan(plan, m)
        rows = [dict({k: r[k] for k in ('id', 'split', 'label', 'group')}, status='prepared', reason=None,
                     output=dict(index_path=f'frames/{n}.jsonl', index_sha256='2' * 64, frames=2,
                                 color_space='RGB', source_order_preserved=True))
                for n, r in enumerate(m['samples'])]
        receipt = dict(schema='ferrep.preparation-receipt.v1', source_data_id=dataset_id(m), plan_id=digest(plan),
                       samples=rows, attempts=[dict(id='first', status='failed', elapsed_seconds=3),
                                               dict(id='second', status='complete', elapsed_seconds=7)],
                       charged_seconds=10, actual_reuse_seconds=.1, environment={'python': 'test'})
        validate_receipt(receipt, plan, m)
        for field, value in [('charged_seconds', 7), ('samples', rows[:-1])]:
            changed = copy.deepcopy(receipt)
            changed[field] = value
            with self.assertRaises(ContractError):
                validate_receipt(changed, plan, m)
        changed = copy.deepcopy(receipt)
        changed['samples'][0]['label'] = 1 - changed['samples'][0]['label']
        with self.assertRaises(ContractError):
            validate_receipt(changed, plan, m)
        changed = copy.deepcopy(plan)
        changed['audio_used'] = True
        with self.assertRaises(ContractError):
            validate_plan(changed, m)
        changed = copy.deepcopy(plan)
        changed['source_data_id'] = '0' * 64
        with self.assertRaises(ContractError):
            validate_plan(changed, m)
        rejected = copy.deepcopy(receipt)
        rejected['samples'][0].update(status='rejected', output=None, reason='no face')
        validate_receipt(rejected, plan, m)


if __name__ == '__main__':
    unittest.main()
