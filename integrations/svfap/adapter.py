"""API 3 adapter which runs a separately supplied implementation of SVFAP."""
import hashlib
import types
from pathlib import Path

EXPECTED_ASSETS = {
    'svfap_adapter': '2e7cf8f9a3b292408c785a4ad736df38f3464c78e35997cda23f65e99c74226a',
    'svfap_source': '565cfd27de087763c789353d90db632c75ee1ae4bd8742342f1b69ee223a2349',
    'svfap_encoder': 'a4189b90c99f216844d26ebbf98d5eb33646f675f283e665550d5bce044df622',
}


def verify_assets(paths):
    if set(paths) != set(EXPECTED_ASSETS):
        raise ValueError('Supply svfap_adapter, svfap_source and svfap_encoder assets')
    resolved = {}
    for key, expected in EXPECTED_ASSETS.items():
        path = Path(paths[key]).resolve(strict=True)
        if not path.is_file():
            raise ValueError('Asset must be a regular file: ' + key)
        with path.open('rb') as stream:
            actual = hashlib.file_digest(stream, 'sha256').hexdigest()
        if actual != expected:
            raise ValueError('Unexpected external asset bytes: ' + key)
        resolved[key] = str(path)
    return resolved


class SVFAPAdapter:
    api_version = 3

    def __init__(self, *, config, classes, seed, assets):
        paths = verify_assets(assets)
        path = Path(paths['svfap_adapter'])
        if path.stat().st_size > 1024 ** 2:
            raise ValueError('External adapter exceeds size limit')
        source = path.read_bytes()
        if hashlib.sha256(source).hexdigest() != EXPECTED_ASSETS['svfap_adapter']:
            raise ValueError('External adapter changed before loading')
        module = types.ModuleType('ferrep_user_supplied_svfap')
        module.__file__ = str(path)
        exec(compile(source, str(path), 'exec'), module.__dict__)
        implementation = module.SVFAPAdapter
        if implementation.api_version != 3:
            raise ValueError('External implementation must provide API 3')
        self._model = implementation(config=config, classes=list(classes), seed=seed,
                                     assets={k: paths[k] for k in ('svfap_source', 'svfap_encoder')})

    def train_epoch(self, samples, *, epoch):
        return self._model.train_epoch(samples, epoch=epoch)

    def predict(self, samples):
        return self._model.predict(samples)

    def save_state(self, path):
        return self._model.save_state(path)

    def load_state(self, path):
        return self._model.load_state(path)

    def state_fingerprint(self):
        return self._model.state_fingerprint()

    def synchronize(self):
        return self._model.synchronize()

    def encoder_fingerprint(self):
        return self._model.encoder_fingerprint()

    @property
    def packages(self):
        return self._model.packages

    @property
    def loading(self):
        return self._model.loading
