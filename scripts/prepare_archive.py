"""Collect the files of a checked build in a local directory. Nothing is uploaded."""
import argparse
import hashlib
import json
import shutil
import tempfile
import tomllib
from pathlib import Path

from verify_tree import verify

ROOT = Path(__file__).resolve().parents[1]

README = '''LOCAL UNPUBLISHED FILES

Nothing has been uploaded and no DOI or tag has been created. Before publishing, read metadata-draft.json
and docs/releasing.md in the source archive.

Check the files with: sha256sum -c SHA256SUMS
The checksums do not confirm the licenses or that the program works on a GPU.
'''


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def read(path):
    if path.is_symlink() or not path.is_file() or path.stat().st_size > 16 * 1024**2:
        raise ValueError('Expected a bounded regular metadata file')
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False) + '\n')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--build', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    verify(ROOT)
    build = args.build.resolve(strict=True)
    output = args.output.absolute()
    if output.exists() or output.is_symlink():
        raise ValueError('New output directory required')
    output = output.resolve()
    if output.is_relative_to(ROOT) or output.is_relative_to(build):
        raise ValueError('Keep the handoff outside both source and build directories')
    report = read(build / 'verification.json')
    metadata = read(ROOT / 'release/metadata-draft.json')
    inventory = read(ROOT / 'PUBLICATION_MANIFEST.json')
    version = tomllib.loads((ROOT / 'pyproject.toml').read_text())['project']['version']
    if (report.get('status') != 'PASS' or report.get('version') != version
            or report.get('publication_manifest_sha256') != sha(ROOT / 'PUBLICATION_MANIFEST.json')
            or metadata.get('software_version') != version
            or metadata.get('publication_revision') != inventory.get('publication_revision')
            or metadata.get('public_upload_ready') is not False):
        raise ValueError('Build/source/draft identities differ or draft is not explicitly unpublished')
    if not all(report.get(k) is True for k in (
            'clean_pip_install_offline', 'tested_outside_source',
            'reference_code_removed', 'external_adapter_pause_resume_complete')):
        raise ValueError('Required manual build qualification missing')
    names = {f'ferrep-{version}.tar.gz', f'ferrep-{version}-py3-none-any.whl'}
    if set(report['artifacts']) != names:
        raise ValueError('Unexpected artifact inventory')
    sources = {name: (build / 'dist' / name, digest)
               for name, digest in report['artifacts'].items()}
    for name in ('CITATION.cff', 'CHANGELOG.md', 'THIRD_PARTY.md', 'PUBLICATION_MANIFEST.json'):
        sources[name] = (ROOT / name, sha(ROOT / name))
    draft = ROOT / 'release/metadata-draft.json'
    sources['metadata-draft.json'] = (draft, sha(draft))
    sources['build-verification.json'] = (build / 'verification.json', sha(build / 'verification.json'))
    for name, (path, expected) in sources.items():
        if path.is_symlink() or not path.is_file() or sha(path) != expected:
            raise ValueError('Changed or unsafe handoff source: ' + name)
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix='.ferrep-handoff-', dir=output.parent) as temp:
        staging = Path(temp) / 'payload'
        staging.mkdir()
        for name, (source, expected) in sources.items():
            shutil.copyfile(source, staging / name)
            if sha(staging / name) != expected:
                raise ValueError('Copy differs from qualified source: ' + name)
        (staging / 'README.txt').write_text(README)
        payload = {p.name: sha(p) for p in sorted(staging.iterdir())}
        result = dict(schema='ferrep.archive-handoff.v1', status='prepared_locally',
                      software_version=version, publication_revision=metadata['publication_revision'],
                      artifacts=payload, public_upload_ready=False,
                      unresolved=metadata['unresolved'], network_actions_performed=False)
        write(staging / 'handoff.json', result)
        (staging / 'SHA256SUMS').write_text(''.join(
            f'{sha(p)}  {p.name}\n' for p in sorted(staging.iterdir())))
        staging.rename(output)
    print(json.dumps(dict(status='prepared_locally', output=str(output),
                          public_upload_ready=False, files=len(list(output.iterdir()))), indent=2))


if __name__ == '__main__':
    main()
