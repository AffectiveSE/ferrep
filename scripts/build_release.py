"""Build the source archive and the wheel, and test them in a new environment without network access.

The tools from requirements/build.txt must be installed. Run with the limits of run_bounded.sh.
"""
import argparse
import email.parser
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import time
import tomllib
import zipfile
from pathlib import Path, PurePosixPath

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = 'PUBLICATION_MANIFEST.json'

CONSTANT_METHOD = '''class Constant:
    api_version = 1

    def __init__(self, *, config, classes, seed): self.n = len(classes)
    def train_epoch(self, samples, *, epoch): pass
    def predict(self, samples):
        return [dict(id=s['id'], probabilities=[1.] + [0.] * (self.n - 1)) for s in samples]
    def state_dict(self): return {}
    def load_state_dict(self, state): pass
'''


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def resources():
    group = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]
    folder = Path('/sys/fs/cgroup') / group.lstrip('/')
    names = ('memory.max', 'memory.high', 'memory.swap.max', 'memory.peak', 'memory.events')
    value = {name: (folder / name).read_text().strip() for name in names}
    if (value['memory.max'] == 'max' or int(value['memory.max']) > 1024**3
            or value['memory.high'] == 'max' or int(value['memory.high']) > 896 * 1024**2
            or value['memory.swap.max'] != '0'):
        raise RuntimeError('Release verification requires at most 1 GiB / 896 MiB / zero swap')
    return value


def relative(name):
    path = PurePosixPath(name)
    if not name or path.is_absolute() or '..' in path.parts or '\\' in name or str(path) != name:
        raise RuntimeError('Unsafe publication path')
    return path


def load_verifier(source):
    spec = importlib.util.spec_from_file_location('publication_verify', source / 'scripts/verify_tree.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def copy_source(inventory, target):
    """Copy only the files listed in the manifest."""
    target.mkdir()
    for record in inventory['files']:
        path = relative(record['path'])
        source = ROOT / path
        if source.is_symlink() or not source.resolve().is_relative_to(ROOT) or sha(source) != record['sha256']:
            raise RuntimeError('Changed or unsafe source: ' + record['path'])
        (target / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target / path)
    shutil.copyfile(ROOT / MANIFEST, target / MANIFEST)


def unpack_sdist(sdist, payload, target):
    """Check that the source archive has exactly the files from the manifest and unpack it."""
    target.mkdir()
    with tarfile.open(sdist) as archive:
        names, size, found = set(), 0, {}
        for item in archive.getmembers():
            relative(item.name)
            if item.name in names or not (item.isfile() or item.isdir()):
                raise RuntimeError('Unsafe sdist member')
            names.add(item.name)
            size += item.size
            if size > 32 * 1024**2:
                raise RuntimeError('Unexpected sdist size')
            if not item.isfile():
                continue
            name = item.name.split('/', 1)[1] if '/' in item.name else ''
            if name in payload:
                with archive.extractfile(item) as stream:
                    found[name] = hashlib.sha256(stream.read()).hexdigest()
            elif name not in ('PKG-INFO', 'setup.cfg') and not name.startswith('src/ferrep.egg-info/'):
                raise RuntimeError('Unlisted source-distribution file: ' + name)
        if found != payload:
            raise RuntimeError('Source distribution omitted or changed selected files')
        archive.extractall(target, filter='data')
    folder, = target.iterdir()
    return folder


def check_wheel(wheel, version, payload, source):
    """Check the files, metadata and licenses in the wheel. Return the hashes of the licenses."""
    info = f'ferrep-{version}.dist-info/'
    with zipfile.ZipFile(wheel) as archive:
        members = archive.infolist()
        if len({m.filename for m in members}) != len(members):
            raise RuntimeError('Duplicate wheel members')
        for item in members:
            relative(item.filename)
            if stat.S_ISLNK(item.external_attr >> 16) or not item.filename.startswith(('ferrep/', info)):
                raise RuntimeError('Unexpected wheel layout')
        metadata = email.parser.Parser().parsestr(archive.read(info + 'METADATA').decode())
        if metadata.get_all('Requires-Dist'):
            raise RuntimeError('Core unexpectedly has runtime dependencies')
        licenses = {'LICENSE': source / 'LICENSE', 'Emotion-FAN.txt': source / 'LICENSES/Emotion-FAN.txt'}
        if {Path(name).name for name in metadata.get_all('License-File', [])} != set(licenses):
            raise RuntimeError('Missing project/upstream license metadata')
        if ('License :: OSI Approved :: MIT License' not in metadata.get_all('Classifier', [])
                or metadata.get('Author') != 'Michał Wróbel'
                or 'Copyright (c) 2026 Michał Wróbel' not in metadata.get('License', '')):
            raise RuntimeError('Project license/author metadata differs')
        license_files = {}
        for name, path in licenses.items():
            matches = [m.filename for m in members if m.filename.startswith(info) and Path(m.filename).name == name]
            if len(matches) != 1 or archive.read(matches[0]) != path.read_bytes():
                raise RuntimeError('Missing or changed packaged license: ' + name)
            license_files[matches[0]] = sha(path)
        expected = {name.removeprefix('src/'): value for name, value in payload.items()
                    if name.startswith('src/ferrep/')}
        present = {m.filename: hashlib.sha256(archive.read(m)).hexdigest() for m in members
                   if m.filename.startswith('ferrep/')}
        if expected != present:
            raise RuntimeError('Wheel core/data differs from selected source')
    return license_files


def check_external_method(command, cli, python, source, out, outside):
    """Run two methods from outside the package and compare them after removing the code of the first one."""
    inputs = out / 'example-inputs'
    command([python, source / 'examples/synthetic/make_inputs.py', inputs], outside, 'example-inputs.log')
    external = out / 'external-model'
    external.mkdir()
    centroid = external / 'model.py'
    shutil.copyfile(source / 'examples/synthetic/custom_method/centroid.py', centroid)
    constant = external / 'reference.py'
    constant.write_text(CONSTANT_METHOD)

    def run(adapter, name, target):
        return [cli, 'run', '--manifest', inputs / 'manifest.json', '--protocol', inputs / 'protocol.json',
                '--adapter', adapter, '--name', name, '--output', target]

    reference = out / 'reference-run'
    command(run(f'{constant}:Constant', 'constant', reference), outside, 'reference.log')
    stored = out / 'reference.json'
    shutil.copyfile(reference / 'result.json', stored)
    stored_hash = sha(stored)
    constant.unlink()
    (reference / 'method.py').unlink()
    new = out / 'new-method-run'
    method = run(f'{centroid}:Centroid', 'external-centroid', new)
    command(method + ['--max-epochs', '1'], outside, 'paused.log')
    if (new / 'result.json').exists():
        raise RuntimeError('Incomplete run published a result')
    command(method + ['--resume'], outside, 'resumed.log')
    comparison = json.loads(command([cli, 'compare', stored, new / 'result.json'], outside, 'comparison.json'))
    if comparison['status'] != 'compatible' or sha(stored) != stored_hash:
        raise RuntimeError('Reference comparison failed')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True, help='New directory outside the source tree')
    args = parser.parse_args()
    resources()
    started = time.monotonic()
    out = args.output.resolve()
    if out == ROOT or out.is_relative_to(ROOT):
        raise RuntimeError('Write build evidence outside the source tree')
    if sys.version_info[:2] < (3, 12):
        raise RuntimeError('Python >=3.12 required')
    build_versions = {name: importlib.metadata.version(name) for name in ('setuptools', 'wheel')}
    out.mkdir(parents=True, exist_ok=False)

    inventory = json.loads((ROOT / MANIFEST).read_text())
    selected = out / 'selected-source'
    copy_source(inventory, selected)
    verifier = load_verifier(selected)
    verifier.verify(selected)
    version = tomllib.loads((selected / 'pyproject.toml').read_text())['project']['version']
    payload = {record['path']: record['sha256'] for record in inventory['files']}
    payload[MANIFEST] = sha(selected / MANIFEST)

    env = dict(os.environ, PYTHONNOUSERSITE='1', PYTHONDONTWRITEBYTECODE='1', PIP_NO_INDEX='1',
               PIP_CONFIG_FILE=os.devnull, PIP_DISABLE_PIP_VERSION_CHECK='1')
    env.pop('PYTHONPATH', None)
    env.pop('PYTHONHOME', None)

    def command(argv, cwd, log, timeout=240):
        process = subprocess.run([str(x) for x in argv], cwd=cwd, env=env, capture_output=True, text=True,
                                 timeout=timeout)
        (out / log).write_text(process.stdout + process.stderr)
        if process.returncode:
            raise RuntimeError(f'{log}: command exited {process.returncode}')
        return process.stdout

    def build(kind, source):
        code = f'import sys; from setuptools.build_meta import build_{kind} as build; build(sys.argv[1])'
        command([sys.executable, '-c', code, dist], source, f'build-{kind}.log')

    dist = out / 'dist'
    dist.mkdir()
    build('sdist', selected)
    sdist, = dist.glob('*.tar.gz')
    source = unpack_sdist(sdist, payload, out / 'unpacked')
    verifier.verify(source, allow_sdist_metadata=True)
    build('wheel', source)
    wheel, = dist.glob('*.whl')
    license_files = check_wheel(wheel, version, payload, selected)

    venv = out / 'venv'
    command([sys.executable, '-m', 'venv', venv], out, 'venv.log')
    python, cli = venv / 'bin/python', venv / 'bin/ferrep'
    outside = out / 'outside-source'
    outside.mkdir()
    command([python, '-m', 'pip', 'install', '--no-index', '--no-deps', wheel], outside, 'install.log')
    command([python, '-c', 'import ferrep, sys; from pathlib import Path; '
                           'assert Path(ferrep.__file__).is_relative_to(Path(sys.prefix)); '
                           'assert "torch" not in sys.modules; print(ferrep.__version__)'],
            outside, 'installed-import.log')
    command([cli, 'doctor', '--component', 'core', '--check-resources'], outside, 'doctor-core.json')
    command([python, '-m', 'unittest', 'discover', '-s', source / 'tests/core', '-v'], outside, 'tests-installed.log')
    test_log = (out / 'tests-installed.log').read_text()
    test_count = int(re.search(r'Ran (\d+) tests?', test_log)[1])
    if 'skipped=' in test_log:
        raise RuntimeError('Unexpected skipped tests')
    check_external_method(command, cli, python, source, out, outside)
    command([cli, '--help'], outside, 'cli-help.log')

    artifacts = {path.name: sha(path) for path in (sdist, wheel)}
    (dist / 'SHA256SUMS').write_text(''.join(f'{value}  {name}\n' for name, value in sorted(artifacts.items())))
    report = dict(status='PASS', version=version, build_tools=build_versions, tests=test_count,
                  runtime_dependencies=[], built_wheel_from_complete_sdist=True, clean_pip_install_offline=True,
                  uv_required=False, root_required=False, tested_outside_source=True, reference_code_removed=True,
                  external_adapter_pause_resume_complete=True, reference_unchanged=True,
                  optional_integration_sources_in_sdist=True, optional_models_executed=False, project_license='MIT',
                  copyright_holder='Michał Wróbel', packaged_license_files=license_files,
                  publication_manifest_sha256=payload[MANIFEST], artifacts=artifacts,
                  elapsed_seconds=time.monotonic() - started, resources=resources(), public_release_ready=False)
    (out / 'verification.json').write_text(json.dumps(report, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
