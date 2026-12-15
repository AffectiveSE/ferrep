"""Linux/cgroup v2 memory limits. Validate enforced limits; never relax them."""
import hashlib
import importlib.metadata
import os
import platform
import subprocess
from pathlib import Path
from .storage import ContractError, keys, read


def validate_profile(profile, scope='execution'):
    keys(profile, ['schema', 'name', 'scope', 'device', 'memory_max_bytes', 'memory_high_bytes',
                   'memory_swap_max_bytes'], 'resource profile v2')
    if (profile['schema'] != 'ferrep.resources.v2' or profile['scope'] != scope
            or scope not in ('execution', 'preparation')):
        raise ContractError('Resource profile scope differs')
    if (not isinstance(profile['name'], str) or not profile['name'] or profile['device'] not in ('cpu', 'cuda')
            or (scope == 'preparation' and profile['device'] != 'cpu')):
        raise ContractError('Invalid resource name/device')
    high, maximum, swap = (profile[k] for k in ('memory_high_bytes', 'memory_max_bytes', 'memory_swap_max_bytes'))
    if any(type(n) is not int for n in (high, maximum, swap)) or not 0 < high <= maximum or swap != 0:
        raise ContractError('Require positive high<=max byte limits and zero swap')
    return profile


def enforce(profile):
    """Check that the current limits are not higher than in a v2 profile."""
    result = snapshot()
    try:
        maximum, high, swap = (int(result[k]) for k in ('memory.max', 'memory.high', 'memory.swap.max'))
    except (ValueError, TypeError) as error:
        raise ContractError('Explicit finite cgroup limits required') from error
    if not (0 < high <= maximum <= profile['memory_max_bytes'] and high <= profile['memory_high_bytes']
            and swap == 0):
        raise ContractError('Enforced cgroup exceeds configured limits or permits swap')
    return result


def snapshot():
    try:
        group = Path('/proc/self/cgroup').read_text().strip().split('::', 1)[1]
        folder = Path('/sys/fs/cgroup') / group.lstrip('/')
        names = ('memory.max', 'memory.high', 'memory.swap.max', 'memory.current', 'memory.peak', 'memory.events')
        return {name: (folder / name).read_text().strip() for name in names}
    except (OSError, IndexError) as error:
        raise ContractError('MVP run requires Linux cgroup v2 with explicit memory limits') from error


def require_local():
    result = snapshot()
    if (result['memory.max'] == 'max' or int(result['memory.max']) > 1024 ** 3
            or result['memory.high'] == 'max' or int(result['memory.high']) > 896 * 1024 ** 2
            or result['memory.swap.max'] != '0'):
        raise ContractError('MVP requires MemoryMax<=1GiB, MemoryHigh<=896MiB, swap=0')
    return result


def machine_id():
    return hashlib.sha256(Path('/etc/machine-id').read_bytes()).hexdigest()


def require_profile(profile=None):
    if profile is None:
        return require_local()
    if profile.get('schema') == 'ferrep.resources.v2':
        return enforce(validate_profile(profile))
    from .media import sha256_string
    keys(profile, ['schema', 'name', 'origin_machine_sha256'], 'resource profile')
    sha256_string(profile['origin_machine_sha256'])
    if profile['schema'] != 'ferrep.resources.v1' or profile['name'] != 'remote-gpu-96g':
        raise ContractError('Unsupported explicit resource profile')
    if machine_id() == profile['origin_machine_sha256']:
        raise ContractError('Remote profile forbidden on the originating local host')
    result = snapshot()
    if (result['memory.max'] == 'max' or int(result['memory.max']) > 96 * 1024 ** 3
            or result['memory.high'] == 'max' or int(result['memory.high']) > 80 * 1024 ** 3
            or result['memory.swap.max'] != '0'):
        raise ContractError('Remote profile requires MemoryMax<=96GiB, MemoryHigh<=80GiB, swap=0')
    return result


def preparation_profile():
    """Separate memory limits of data preparation, also used by its subprocesses."""
    path = os.environ.get('FERREP_PREPARATION_PROFILE')
    if not path:
        return None
    from .media import sha256_string
    profile = read(path)
    if profile.get('schema') == 'ferrep.resources.v2':
        return validate_profile(profile, 'preparation')
    keys(profile, ['schema', 'name', 'origin_machine_sha256'], 'preparation resource profile')
    sha256_string(profile['origin_machine_sha256'])
    if profile['schema'] != 'ferrep.resources.v1' or profile['name'] != 'remote-preparation-32g':
        raise ContractError('Unsupported preparation resource profile')
    if machine_id() == profile['origin_machine_sha256']:
        raise ContractError('Remote preparation forbidden on the originating local host')
    return profile


def require_preparation():
    profile = preparation_profile()
    if profile is None:
        return require_local()
    if profile['schema'] == 'ferrep.resources.v2':
        return enforce(profile)
    result = snapshot()
    if (result['memory.max'] == 'max' or int(result['memory.max']) > 32 * 1024 ** 3
            or result['memory.high'] == 'max' or int(result['memory.high']) > 24 * 1024 ** 3
            or result['memory.swap.max'] != '0'):
        raise ContractError('Remote preparation requires MemoryMax<=32GiB, MemoryHigh<=24GiB, swap=0')
    return result


def gpu_environment(profile):
    device = os.environ.get('CUDA_VISIBLE_DEVICES')
    if device is None or not device.isdigit():
        raise ContractError('Select one GPU by numeric CUDA_VISIBLE_DEVICES')
    command = ['nvidia-smi', '-i', device, '--query-gpu=name,uuid,driver_version,memory.total',
               '--format=csv,noheader,nounits']
    try:
        process = subprocess.run(command, capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.TimeoutExpired) as error:
        raise ContractError(f'nvidia-smi could not complete: {error}') from error
    if process.returncode:
        details = '; '.join(f'{name}: {text.strip()[:4096]}' for name, text in
                            (('stdout', process.stdout), ('stderr', process.stderr)) if text.strip())
        hint = ''
        if process.returncode == 18:
            hint = (' Possible NVIDIA driver/NVML library version mismatch; '
                    'verify the server driver installation.')
        raise ContractError(f'nvidia-smi failed (exit {process.returncode}). '
                            f'{details or "No diagnostic output."}{hint}')
    if len(process.stdout.strip().splitlines()) != 1:
        raise ContractError('Expected exactly one GPU')
    return dict(device='cuda:0', gpu=process.stdout.strip(), profile=profile['name'],
                packages={name: importlib.metadata.version(name) for name in ('torch', 'numpy', 'Pillow')},
                cublas_workspace_config=os.environ.get('CUBLAS_WORKSPACE_CONFIG'))


def environment(profile=None):
    cpu = 'unknown'
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('model name'):
            cpu = line.split(':', 1)[1].strip()
            break
    result = dict(python=platform.python_version(), machine=platform.machine(),
                  system=platform.system(), cpu=cpu, device='cpu',
                  cpu_affinity=sorted(os.sched_getaffinity(0)),
                  thread_environment={k: os.environ.get(k) for k in
                                      ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
    if profile is not None:
        require_profile(profile)
        if profile.get('schema') != 'ferrep.resources.v2' or profile['device'] == 'cuda':
            result.update(gpu_environment(profile))
    return result
