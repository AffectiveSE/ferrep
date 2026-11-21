"""Strict JSON, canonical identities, atomic files."""
import hashlib
import json
import os
import uuid
from pathlib import Path


class ContractError(ValueError):
    pass


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(',', ':'), allow_nan=False).encode('utf-8')


def digest(value):
    return hashlib.sha256(canonical(value)).hexdigest()


def file_hash(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(65536), b''):
            h.update(block)
    return h.hexdigest()


def _pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ContractError('Duplicate JSON key: ' + key)
        result[key] = value
    return result


def read(path):
    path = Path(path)
    if path.stat().st_size > 16 * 1024 ** 2:
        raise ContractError('MVP JSON limit is 16 MiB per file')

    def reject(value):
        raise ContractError('Nonfinite JSON number: ' + value)

    return json.loads(path.read_text(encoding='utf-8'), object_pairs_hook=_pairs,
                      parse_constant=reject)


def write(path, value, *, replace=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    body = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2,
                      allow_nan=False) + '\n'
    temp = path.with_name('.' + path.name + '.' + uuid.uuid4().hex)
    try:
        with temp.open('x', encoding='utf-8') as stream:
            stream.write(body)
            stream.flush()
            os.fsync(stream.fileno())
        if replace:
            os.replace(temp, path)
        else:
            os.link(temp, path)  # Atomic, fails if target exists.
    finally:
        temp.unlink(missing_ok=True)


def keys(value, expected, where):
    if not isinstance(value, dict) or set(value) != set(expected):
        raise ContractError(f'{where}: expected keys {sorted(expected)}')


def integer(value, minimum, where):
    if type(value) is not int or value < minimum:
        raise ContractError(f'{where}: expected integer >= {minimum}')


def seal(value):
    if 'artifact_sha256' in value:
        raise ContractError('Already sealed')
    return dict(value, artifact_sha256=digest(value))


def unseal(value):
    body = {k: v for k, v in value.items() if k != 'artifact_sha256'}
    if value.get('artifact_sha256') != digest(body):
        raise ContractError('Artifact checksum mismatch')
    return body
