"""Binary model states and assets (e.g. pretrained weights) identified by SHA256."""
import os
import uuid
from pathlib import Path
from .media import fingerprint, media_path, sha256_string
from .storage import ContractError, keys


def save(model, root):
    root = Path(root)
    folder = root / 'states'
    folder.mkdir(exist_ok=True)
    temp = folder / (uuid.uuid4().hex + '.tmp')
    try:
        model.save_state(str(temp))
        if temp.is_symlink() or not temp.is_file():
            raise ContractError('Adapter did not write a regular checkpoint')
        info = fingerprint(temp)
        with temp.open('rb') as stream:
            os.fsync(stream.fileno())
        dest = folder / (info['sha256'] + '.bin')
        try:
            os.link(temp, dest)
        except FileExistsError:
            if fingerprint(dest) != info:
                raise ContractError('Existing checkpoint content changed')
        return dict(path=dest.relative_to(root).as_posix(), **info)
    finally:
        temp.unlink(missing_ok=True)


def load(model, root, descriptor):
    keys(descriptor, ['path', 'bytes', 'sha256'], 'binary checkpoint')
    sha256_string(descriptor['sha256'])
    if descriptor['path'] != 'states/' + descriptor['sha256'] + '.bin':
        raise ContractError('Invalid checkpoint path')
    path = media_path(root, descriptor['path'])
    if fingerprint(path) != {k: descriptor[k] for k in ('bytes', 'sha256')}:
        raise ContractError('Binary checkpoint changed')
    model.load_state(str(path))


def prune(root, references):
    # Call only after the new checkpoint.json is saved.
    keep = {r['path'] for r in references if r is not None}
    folder = Path(root) / 'states'
    for path in folder.glob('*.bin'):
        if path.relative_to(root).as_posix() not in keep:
            path.unlink()


def assets(records):
    if not isinstance(records, dict):
        raise ContractError('Assets must be an object')
    identity = {}
    runtime = {}
    for name, value in sorted(records.items()):
        if not isinstance(name, str) or not name:
            raise ContractError('Asset name required')
        keys(value, ['path', 'sha256'], 'asset')
        sha256_string(value['sha256'])
        path = Path(value['path']).resolve(strict=True)
        info = fingerprint(path)
        if info['sha256'] != value['sha256']:
            raise ContractError('Asset SHA256 mismatch: ' + name)
        identity[name] = info
        runtime[name] = str(path)
    return identity, runtime
