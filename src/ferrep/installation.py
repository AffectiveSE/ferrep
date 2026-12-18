"""Checking the environment and running commands with memory limits."""
import importlib.metadata
import os
import platform
import pwd
import re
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


def launch_arguments(profile_path, command, unit=None):
    if not command:
        raise ContractError('A command is required after --')
    if unit is not None and not re.fullmatch(r'ferrep-[A-Za-z0-9_.-]+', unit):
        raise ContractError('The unit name must start with ferrep-, e.g. ferrep-prepare')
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
    # A named unit runs in the background and writes to the journal.
    mode = ['--unit=' + unit, '--collect'] if unit else ['--wait', '--pipe', '--collect']
    if unit:
        env.append('PYTHONUNBUFFERED=1')
    # The executable is not resolved, because the link to Python selects the virtual environment.
    return [systemd, '--user', *mode, *('--property=' + p for p in properties), *env,
            os.path.abspath(executable), *command[1:]]


def check_background():
    """Refuse a job that would stop at logout or run next to another FERrep job."""
    user = pwd.getpwuid(os.getuid()).pw_name
    linger = subprocess.run(['loginctl', 'show-user', user, '-p', 'Linger', '--value'],
                            capture_output=True, text=True)
    if linger.stdout.strip() != 'yes':
        raise ContractError('Linger=yes required for a job that continues after logout; run: loginctl enable-linger')
    units = subprocess.run(['systemctl', '--user', 'list-units', '--plain', '--no-legend',
                            '--state=active,activating,deactivating', 'ferrep-*'],
                           capture_output=True, text=True, check=True)
    active = [line.split()[0].removesuffix('.service') for line in units.stdout.splitlines() if line.strip()]
    if active:
        raise ContractError('Wait for existing job: ' + ', '.join(active))


def bounded(profile_path, command, unit=None):
    arguments = launch_arguments(profile_path, command, unit)
    if unit:
        check_background()
    return subprocess.run(arguments).returncode
