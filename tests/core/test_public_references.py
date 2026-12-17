"""Tests of the saved FAN and SVFAP reports."""
import unittest
from pathlib import Path
from ferrep.final_report import audit, compare
from ferrep.storage import file_hash, read

REFERENCES = Path(__file__).resolve().parents[2] / 'references/full-cohort-v1'


class ReferenceTests(unittest.TestCase):
    def test_original_reports_and_metrics(self):
        for record in read(REFERENCES / 'provenance.json')['files']:
            path = REFERENCES / record['path']
            self.assertEqual(file_hash(path), record['source_sha256'])
            self.assertEqual(record['source_sha256'], record['export_sha256'])
            value = audit(path)
            self.assertEqual(value['job']['plan']['inputs']['core'], record['original_core'])
            self.assertEqual(len(value['results']), 3)
        for line in (REFERENCES / 'SHA256SUMS').read_text().splitlines():
            expected, name = line.split('  ')
            self.assertEqual(file_hash(REFERENCES / name), expected)

    def test_comparison_recomputes_without_reference_implementation(self):
        value = compare([REFERENCES / 'fan.json', REFERENCES / 'svfap.json'])
        self.assertEqual(value, read(REFERENCES / 'comparison.json'))
        self.assertEqual(value['status'], 'compatible')
        self.assertTrue(all(c['cost'] == 'compatible' for c in value['compatibility']))


if __name__ == '__main__':
    unittest.main()
