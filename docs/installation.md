# Installation

FERrep needs Linux with cgroup v2 and user services of systemd. The core works with Python 3.12 or newer
and has no dependencies:

```bash
python3.12 -m venv ~/.venvs/ferrep
source ~/.venvs/ferrep/bin/activate
pip install .
ferrep doctor
```

Auditing and comparing saved results does not need systemd or memory limits.

## Optional packages

Install only what you need. These versions were tested with Python 3.12:

| Component | Command | Also needed |
|---|---|---|
| `images`: preparing DFEW | `pip install -r requirements/images.txt` | |
| `video`: preparing RAVDESS and CREMA-D | `pip install -r requirements/video.txt` | ffmpeg, ffprobe, [detector files](preparation.md) |
| `fan`: [FAN](../integrations/fan/README.md) | `pip install -r requirements/fan.txt` | GPU, weights |
| `svfap`: [SVFAP](../integrations/svfap/README.md) | `pip install -r requirements/svfap.txt` | GPU, weights, implementation |

`fan` and `svfap` install PyTorch with CUDA 12.6 from the PyTorch package index. To install only PyTorch, use
`pip install -r requirements/cuda-cu126.txt`.

ffmpeg and ffprobe are not Python packages. Install them with the system package manager, e.g.
`sudo apt install ffmpeg`, or without root access unpack a static build and pass the full paths of both programs.

Then check the component:

```bash
ferrep doctor --component video --ffmpeg /usr/bin/ffmpeg --ffprobe /usr/bin/ffprobe
ferrep doctor --component fan
```

`doctor` checks the versions of the packages and starts the tools. If something is missing or has another
version, it is listed in `issues` and the exit code is 2. It does not load a model or use the GPU for
calculations. Use the check supplied with the method for that.

## Memory limits

FERrep refuses to run without enforced memory limits. `ferrep bounded` runs a command with the limits from
a profile:

```bash
ferrep bounded --profile config/resources/local.json -- ferrep run ...
```

| Profile | Use | Memory | Soft limit |
|---|---|---|---|
| `local.json` | default, CPU | 1 GiB | 896 MiB |
| `preparation-32g.json` | [data preparation](preparation.md#more-memory) | 32 GiB | 24 GiB |
| `gpu-96g.json` | [methods using a GPU](gpu_suite.md#gpu) | 96 GiB | 80 GiB |

Swap is always disabled. These are limits of RAM, not of GPU memory. You can write your own profile:

```json
{
  "schema": "ferrep.resources.v2",
  "name": "my-server",
  "scope": "execution",
  "device": "cuda",
  "memory_max_bytes": 68719476736,
  "memory_high_bytes": 60129542144,
  "memory_swap_max_bytes": 0
}
```

`scope` is `execution` or `preparation`. `device` is `cpu` or `cuda`.

`scripts/run_bounded.sh` has the same limits as `local.json` and cannot be changed. For more memory use
`ferrep bounded` with another profile. With both, all subprocesses are stopped when the command ends.

## Long commands

Commands which run for many hours must survive logging out. Check that your user services keep running after
logout:

```bash
loginctl show-user "$USER" -p Linger    # Linger=yes is needed
loginctl enable-linger                  # may require the administrator
```

`--unit NAME` starts the command in the background as a user service and returns immediately. The output goes
to the journal. The name must start with `ferrep-`. The command is refused without `Linger=yes` and while
another `ferrep-*` service is running, so that two jobs do not share the memory and the GPU:

```bash
ferrep bounded --profile config/resources/preparation-32g.json --unit ferrep-prepare -- ferrep prepare ...
systemctl --user is-active ferrep-prepare    # active while running
journalctl --user -u ferrep-prepare -f
systemctl --user stop ferrep-prepare         # stops the command and all its subprocesses
systemctl --user list-units 'ferrep-*'       # all running FERrep jobs
```

After the end, also after a failure, the service is removed and `is-active` shows `inactive`. Check the result
at the end of the journal: the JSON printed by the command and `Failed with result` after a failure. The name can
then be used again. For the default limits use `--profile config/resources/local.json`. An interrupted
preparation or run can be continued with `--resume`.
