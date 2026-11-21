"""Linux/cgroup v2 memory limits. Validate enforced limits; never relax them."""
import os
import platform
from pathlib import Path
from .storage import ContractError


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


def environment():
    cpu = 'unknown'
    for line in Path('/proc/cpuinfo').read_text().splitlines():
        if line.startswith('model name'):
            cpu = line.split(':', 1)[1].strip()
            break
    return dict(python=platform.python_version(), machine=platform.machine(),
                system=platform.system(), cpu=cpu, device='cpu',
                cpu_affinity=sorted(os.sched_getaffinity(0)),
                thread_environment={k: os.environ.get(k) for k in
                                    ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS')})
