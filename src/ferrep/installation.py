"""Checking the environment and running commands with memory limits."""
import importlib.metadata
import os
import platform
import shutil
import subprocess
import sys
from pathlib import Path
from .resources import enforce, require_profile, validate_profile
from .storage import ContractError, read


def recipes():
    return read(Path(__file__).with_name('environments') / 'qualified.json')


def check_package(name, expected, issues):
    try:
        installed = importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        installed = None
    if installed == expected:
        status = 'ok'
    else:
        status = 'missing' if installed is None else 'mismatch'
        issues.append(f'{name}: expected {expected}, found {installed or "not installed"}')
    return dict(expected=expected, installed=installed, status=status)


def check_tool(name, path, issues):
    command = path or shutil.which(name)
    if not command:
        issues.append(f'{name}: executable not found')
        return dict(status='missing')
    arguments = ['-version']
    if name == 'nvidia-smi':
        arguments = ['--query-gpu=name,driver_version,memory.total', '--format=csv,noheader']
    try:
        process = subprocess.run([command, *arguments], capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as exc:
        issues.append(f'{name}: could not run')
        return dict(status='failed', error=str(exc))
    if process.returncode:
        issues.append(f'{name}: exit {process.returncode}; inspect diagnostics '
                      '(NVML/driver mismatch may require administrator repair)')
    return dict(status='failed' if process.returncode else 'ok', returncode=process.returncode,
                stdout=process.stdout[:4096], stderr=process.stderr[:4096])


def doctor(component='core', *, resource_profile=None, check_resources=False, tool_paths=None):
    settings = recipes()
    if component not in settings['components']:
        raise ContractError('Unknown environment component')
    target = settings['components'][component]
    tool_paths = tool_paths or {}
    issues = []
    if platform.system() != 'Linux':
        issues.append('Execution is qualified on Linux only')
    if sys.version_info[:2] < (3, 12):
        issues.append('Core requires Python >=3.12')
    if component != 'core' and list(sys.version_info[:2]) != settings['python_for_optional_components']:
        issues.append('The pinned optional environment requires Python 3.12; other versions are not qualified')
    packages = {name: check_package(name, version, issues) for name, version in target['packages'].items()}
    names = target['tools'] + (['nvidia-smi'] if target['gpu'] else [])
    tools = {name: check_tool(name, tool_paths.get(name), issues) for name in names}
    limits = None
    if resource_profile is not None or check_resources:
        try:
            if resource_profile is not None and resource_profile.get('schema') == 'ferrep.resources.v2':
                limits = enforce(validate_profile(resource_profile, resource_profile.get('scope')))
            else:
                limits = require_profile(resource_profile)
        except ContractError as exc:
            issues.append(str(exc))
    return dict(status='FAIL' if issues else 'PASS', component=component, python=platform.python_version(),
                system=platform.system(), qualified_python=sys.version_info[:2] == (3, 12), packages=packages,
                tools=tools, resources=limits, issues=issues, model_imported=False, cuda_runtime_tested=False,
                note='Metadata/tool checks only. Run the model qualification separately; '
                     'this is not a GPU training PASS.')


def launch_arguments(profile_path, command):
    if not command:
        raise ContractError('A command is required after --')
    path = Path(profile_path).resolve(strict=True)
    profile = read(path)
    validate_profile(profile, profile.get('scope'))
    executable = shutil.which(command[0])
    if executable is None:
        raise ContractError('Command executable not found: ' + command[0])
    systemd = shutil.which('systemd-run')
    if systemd is None:
        raise ContractError('systemd-run is required; user services must be available')
    env = ['/usr/bin/env', '-u', 'FERREP_PREPARATION_PROFILE', f'PATH={os.environ.get("PATH", "")}',
           'OPENBLAS_NUM_THREADS=1', 'OMP_NUM_THREADS=1', 'MKL_NUM_THREADS=1', 'NUMEXPR_NUM_THREADS=1',
           'PYTHONDONTWRITEBYTECODE=1']
    if profile['scope'] == 'preparation':
        env.append(f'FERREP_PREPARATION_PROFILE={path}')
    for name in ('CUDA_VISIBLE_DEVICES', 'CUBLAS_WORKSPACE_CONFIG'):
        if name in os.environ:
            env.append(f'{name}={os.environ[name]}')
    properties = [f'WorkingDirectory={Path.cwd()}', f'MemoryMax={profile["memory_max_bytes"]}',
                  f'MemoryHigh={profile["memory_high_bytes"]}', 'MemorySwapMax=0', 'OOMPolicy=stop',
                  'KillMode=control-group', 'TimeoutStopSec=15', 'TasksMax=256']
    # The executable is not resolved, because the link to Python selects the virtual environment.
    return [systemd, '--user', '--wait', '--pipe', '--collect', *('--property=' + p for p in properties), *env,
            os.path.abspath(executable), *command[1:]]


def bounded(profile_path, command):
    return subprocess.run(launch_arguments(profile_path, command)).returncode
