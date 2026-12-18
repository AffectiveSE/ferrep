#!/usr/bin/env bash
# Run a command in a user systemd cgroup with the local memory limits.
set -euo pipefail
TASK_ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
exec systemd-run --user --wait --pipe --collect \
  --property="WorkingDirectory=$TASK_ROOT" \
  --property=MemoryMax=1G --property=MemoryHigh=896M --property=MemorySwapMax=0 \
  --property=OOMPolicy=stop --property=KillMode=control-group \
  --property=TimeoutStopSec=15 --property=TasksMax=64 \
  env PATH="$PATH" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 "$@"
