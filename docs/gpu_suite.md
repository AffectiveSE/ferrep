# GPU and suites

## GPU

The default limits are too low for most neural networks. The profile `config/resources/gpu-96g.json` allows
96 GiB of memory (80 GiB soft limit, no swap) and one GPU. You can also write
[your own profile](installation.md#memory-limits).

Select one GPU and pass the profile twice: to `bounded`, which sets the limits, and to the command, which
checks them. PyTorch, NumPy and Pillow must be installed.

```bash
CUDA_VISIBLE_DEVICES=0 ferrep bounded --profile config/resources/gpu-96g.json -- \
  ferrep run --resource-profile config/resources/gpu-96g.json \
  --cache output/ravdess-cache --protocol output/protocol.json \
  --adapter method.py:Method --api-version 3 --assets assets.json \
  --name method --output output/method
```

The GPU model, the driver and the package versions are saved in the result. A run can be resumed
only in the same environment.

If `nvidia-smi` fails, its message is shown and the method is not started. Exit code 18 usually means that
the NVIDIA driver and library have different versions.

[FAN](../integrations/fan/README.md) is an example of a complete GPU method.

## Suites

A suite runs one method on several datasets within one time limit. Describe it in a JSON file.
Paths are relative to this file:

```json
{
  "schema": "ferrep.suite-spec.v1",
  "max_seconds": 86400,
  "datasets": [
    {"name": "ravdess", "cache": "ravdess-cache", "protocol": "ravdess-protocol.json"},
    {"name": "cremad", "cache": "cremad-cache", "protocol": "cremad-protocol.json"}
  ]
}
```

Each protocol must have the same `max_seconds` as the suite, at most 86400.

```bash
bash scripts/run_bounded.sh ferrep run-suite --spec output/suite.json \
  --adapter method.py:Method --name method --output output/method-suite
ferrep audit-suite output/method-suite/result.json
ferrep compare-suites output/other-suite/result.json output/method-suite/result.json
```

`run-suite` uses API 3 by default and accepts the same `--config`, `--assets`,
`--resource-profile`, `--max-epochs` and `--resume` options as `run`. With `--max-epochs N` it pauses
after N epochs on the first unfinished dataset.

The cost includes the preparation of every dataset and all launches of the method. If the method
was checked before the run, add the receipts of all checks with `--prior-cost`. The last check must have
passed on the same version of FERrep and in the same environment. Earlier ones only add their cost.

The result contains separate metrics for each dataset. They are not averaged.
