"""Tests of the SVFAP adapter with a synthetic implementation."""
import hashlib
import importlib.util
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

from ferrep.adapter import predict
from ferrep.binary_state import save, load, assets

ROOT = Path(__file__).resolve().parents[2]
BRIDGE = ROOT / 'integrations/svfap/adapter.py'
STUB = '''import hashlib,json
from pathlib import Path
class SVFAPAdapter:
    api_version=3
    def __init__(self,*,config,classes,seed,assets):
        assert set(assets)=={'svfap_source','svfap_encoder'}
        self.value=seed; self.config=config; self.classes=classes
        self.packages={'diagnostic':'1'}; self.loading={'fixture':True}
    def train_epoch(self,samples,*,epoch):
        self.value+=sum(s['label']+epoch for s in samples)
        return {'diagnostic':self.value}
    def predict(self,samples):
        assert all(set(s)=={'id','input'} for s in samples)
        return [{'id':s['id'],'probabilities':[.25,.75]} for s in samples]
    def state_fingerprint(self):return hashlib.sha256(str(self.value).encode()).hexdigest()
    def encoder_fingerprint(self):return self.state_fingerprint()
    def save_state(self,path):Path(path).write_text(json.dumps(self.value))
    def load_state(self,path):self.value=json.loads(Path(path).read_text())
    def synchronize(self):return None
'''


def module():
    spec = importlib.util.spec_from_file_location('external_svfap_bridge_test', BRIDGE)
    value = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(value)
    return value


def fixture(root):
    paths = {}
    for key, body in [('svfap_adapter', STUB.encode()), ('svfap_source', b'synthetic source asset'),
                      ('svfap_encoder', b'synthetic weight asset')]:
        path = root / key
        path.write_bytes(body)
        paths[key] = str(path)
    return paths, {k: hashlib.sha256(Path(p).read_bytes()).hexdigest() for k, p in paths.items()}


class ExternalSVFAPTests(unittest.TestCase):
    def test_import_needs_no_torch_or_numpy(self):
        command = ('import runpy,sys;runpy.run_path(sys.argv[1]);'
                   'assert "torch" not in sys.modules and "numpy" not in sys.modules')
        subprocess.run([sys.executable, '-I', '-B', '-c', command, str(BRIDGE)], check=True)

    def test_all_assets_checked_before_implementation_exec(self):
        bridge = module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths, hashes = fixture(root)
            marker = root / 'executed'
            Path(paths['svfap_adapter']).write_text(f'from pathlib import Path\nPath({str(marker)!r}).touch()\n' + STUB)
            hashes['svfap_adapter'] = hashlib.sha256(Path(paths['svfap_adapter']).read_bytes()).hexdigest()
            Path(paths['svfap_encoder']).write_bytes(b'wrong')
            with patch.object(bridge, 'EXPECTED_ASSETS', hashes):
                with self.assertRaisesRegex(ValueError, 'svfap_encoder'):
                    bridge.SVFAPAdapter(config={}, classes=['a', 'b'], seed=4, assets=paths)
            self.assertFalse(marker.exists())
            with self.assertRaisesRegex(ValueError, 'Supply'):
                bridge.verify_assets({k: v for k, v in paths.items() if k != 'svfap_adapter'})

    def test_state_delegation_and_epoch_resume(self):
        bridge = module()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths, hashes = fixture(root)
            records = {k: dict(path=p, sha256=hashes[k]) for k, p in paths.items()}
            identity, runtime = assets(records)
            self.assertEqual(set(identity), set(paths))
            with patch.object(bridge, 'EXPECTED_ASSETS', hashes):
                def create(): return bridge.SVFAPAdapter(
                    config={'recipe': 'fixture'}, classes=['a', 'b'], seed=4, assets=runtime)
                first = create()
                rows = [dict(id='training', input=[], label=1)]
                first.train_epoch(rows, epoch=1)
                checkpoint = save(first, root)
                first.train_epoch(rows, epoch=2)
                expected = first.state_fingerprint()
                expected_predictions = predict(first, rows)
                restored = create()
                load(restored, root, checkpoint)
                restored.train_epoch(rows, epoch=2)
                self.assertEqual(restored.state_fingerprint(), expected)
                self.assertEqual(predict(restored, rows), expected_predictions)
                self.assertEqual(restored.encoder_fingerprint(), expected)
                self.assertEqual(restored.packages, {'diagnostic': '1'})
                self.assertEqual(restored.loading, {'fixture': True})
                self.assertIsNone(restored.synchronize())

    def test_asset_cli_refuses_incorrect_inputs_without_output(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / 'fake'
            path.write_bytes(b'wrong')
            output = root / 'assets.json'
            p = subprocess.run([sys.executable, str(ROOT / 'integrations/svfap/prepare_assets.py'),
                                '--implementation', str(path), '--source', str(path), '--encoder', str(path),
                                '--output', str(output)],
                               capture_output=True, text=True)
            self.assertNotEqual(p.returncode, 0)
            self.assertIn('Unexpected external asset bytes', p.stderr)
            self.assertFalse(output.exists())

    def test_distribution_guard_rejects_renamed_external_bytes(self):
        spec = importlib.util.spec_from_file_location('distribution_guard_test', ROOT / 'scripts/verify_tree.py')
        verify_tree = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(verify_tree)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            body = b'fixture external-only source'
            digest = hashlib.sha256(body).hexdigest()
            (root / 'renamed.py').write_bytes(body)
            (root / 'PUBLICATION_MANIFEST.json').write_text(json.dumps(dict(
                schema='ferrep.publication-inventory.v1', external_only_sha256=[digest],
                files=[dict(path='renamed.py', bytes=len(body), sha256=digest)])))
            with self.assertRaisesRegex(ValueError, 'External-only asset'):
                verify_tree.verify(root)


if __name__ == '__main__':
    unittest.main()
