"""Check all files against PUBLICATION_MANIFEST.json."""
import argparse
import hashlib
import json
import stat
import zipfile
from pathlib import Path, PurePosixPath

SDIST_METADATA = {'PKG-INFO', 'setup.cfg'} | {'src/ferrep.egg-info/' + name for name in (
    'PKG-INFO', 'SOURCES.txt', 'dependency_links.txt', 'entry_points.txt', 'top_level.txt')}


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or str(path) != name or '\\' in name:
        raise ValueError('Unsafe inventory path')
    return path


def list_files(root):
    files = set()
    for path in root.rglob('*'):
        if path.is_symlink():
            raise ValueError('Symlink in publication tree')
        if path.is_file():
            files.add(path.relative_to(root).as_posix())
        elif not path.is_dir():
            raise ValueError('Special file in publication tree')
    return files


def verify_zip(path, members):
    wanted = {item['path']: item for item in members}
    with zipfile.ZipFile(path) as archive:
        if len(archive.infolist()) != len(wanted) or set(archive.namelist()) != set(wanted):
            raise ValueError('Unexpected archive members')
        for info in archive.infolist():
            relative(info.filename)
            if info.is_dir() or stat.S_ISLNK(info.external_attr >> 16):
                raise ValueError('Unsafe archive member')
            item = wanted[info.filename]
            if info.file_size != item['bytes'] or info.file_size > 2**20:
                raise ValueError('Unexpected archive size')
            if hashlib.sha256(archive.read(info)).hexdigest() != item['sha256']:
                raise ValueError('Changed archive member')


def verify(root, allow_sdist_metadata=False):
    manifest_path = root / 'PUBLICATION_MANIFEST.json'
    if manifest_path.is_symlink():
        raise ValueError('Symlink manifest')
    manifest = json.loads(manifest_path.read_text())
    if manifest['schema'] != 'ferrep.publication-inventory.v1':
        raise ValueError('Unknown inventory')
    files = manifest['files']
    external_only = set(manifest.get('external_only_sha256', []))
    expected = {entry['path'] for entry in files}
    if len(expected) != len(files) or 'PUBLICATION_MANIFEST.json' in expected:
        raise ValueError('Duplicate or self-referential inventory')
    actual = list_files(root)
    metadata = actual & SDIST_METADATA if allow_sdist_metadata else set()
    if actual - metadata != expected | {'PUBLICATION_MANIFEST.json'}:
        raise ValueError('Missing or unlisted publication files')
    for entry in files:
        path = root / relative(entry['path'])
        if path.stat().st_size != entry['bytes'] or sha(path) != entry['sha256']:
            raise ValueError('Changed publication file: ' + entry['path'])
        if entry['sha256'] in external_only:
            raise ValueError('External-only asset in publication: ' + entry['path'])
        if entry['path'].endswith('.zip'):
            verify_zip(path, entry['archive_members'])
    return dict(status='PASS', files=len(actual), payload_files=len(files),
                bytes=sum(entry['bytes'] for entry in files), generated_sdist_metadata=sorted(metadata),
                manifest_sha256=sha(manifest_path), public_release_ready=False)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--sdist', action='store_true', help='Allow files added by setuptools to a source archive')
    print(json.dumps(verify(Path(__file__).resolve().parents[1], parser.parse_args().sdist), indent=2))
