"""CREMA-D importer tests; tiny byte fixtures are not real FLV videos."""
import tempfile
import unittest
from pathlib import Path

from ferrep.cremad import builtin_profile, expected_samples, import_cremad, parse_filename
from ferrep.media import verify_files
from ferrep.resources import require_local
from ferrep.storage import ContractError, read, unseal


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


if __name__ == '__main__':
    unittest.main()
