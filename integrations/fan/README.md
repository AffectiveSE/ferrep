# FAN adapter

An API 3 adapter of FAN, based on [Emotion-FAN](https://github.com/Open-Debin/Emotion-FAN)
(MIT, see [license](LICENSE-Emotion-FAN.txt)). It needs Linux with an NVIDIA GPU, PyTorch 2.6.0,
NumPy 1.26.4 and Pillow 11.1.0.

The method starts from the ResNet-18 weights trained on FER+, which are not included. Describe the
file in `assets.json`. The adapter accepts only the file with this hash:

```json
{
  "ferplus": {
    "path": "/data/ferplus.pth.tar",
    "sha256": "4c00659f8c23057b44b8f54b0e7e914af11e79230ee5a7e250c696efe714bb8c"
  }
}
```

## Check

Before a long run, [install](../../docs/installation.md) the `fan` component and check the method on the GPU
server:

```bash
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
ferrep bounded --profile config/resources/gpu-96g.json -- \
  python integrations/fan/check.py --resource-profile config/resources/gpu-96g.json \
  --cache output/ravdess-cache --assets assets.json --output output/fan-check --full-shape
```

It trains on three frames from two training clips and checks that resuming gives the same result.
It does not measure the quality. `--full-shape` uses the full batch to check the GPU memory. With
`--device cpu`, without a profile and `--full-shape`, the check runs on the CPU.

`output/fan-check/result.json` is the receipt of the check, for `--check` of `plan-final`. It is also
written when the check fails, because the time of failed checks is a part of the cost.

## Run

Training uses the configuration below, saved as `fan.json`. Other batch sizes are only for checks.

```json
{"device": "cuda", "batch_size": 48, "diagnostic_updates": null}
```

To compare with the [saved results](../../references/full-cohort-v1/README.md), run the
[final benchmark](../../docs/final_benchmark.md). Its cost includes the check and the calibrations, so
run them with `measure-cost`. `output/cost-shared/cost.json` is the measured cost of the preparation; if it
was imported with `import-preparation-cost`, use the file written by that command.

1. The check, as above, but measured:

   ```bash
   CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
   ferrep bounded --profile config/resources/gpu-96g.json -- \
   ferrep measure-cost --resource-profile config/resources/gpu-96g.json --output output/cost-fan \
     --group FAN --purpose method_measurement --prior-cost output/cost-shared/cost.json \
     --evidence check=output/fan-check/result.json -- \
     python integrations/fan/check.py --resource-profile config/resources/gpu-96g.json \
     --cache output/ravdess-cache --assets assets.json --output output/fan-check --full-shape
   ```

2. The [calibration](../../docs/evaluation_calibration.md) of each dataset, with `--resume` for
   `measure-cost`:

   ```bash
   CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
   ferrep bounded --profile config/resources/gpu-96g.json -- \
   ferrep measure-cost --resource-profile config/resources/gpu-96g.json --output output/cost-fan --resume \
     --group FAN --purpose method_measurement --prior-cost output/cost-shared/cost.json \
     --evidence calibration=output/fan-ravdess-calibration/receipt.json -- \
     ferrep calibrate --resource-profile config/resources/gpu-96g.json \
     --cache output/ravdess-cache --protocol output/ravdess-protocol.json \
     --adapter integrations/fan/adapter.py:FANAdapter --name FAN --config fan.json --assets assets.json \
     --output output/fan-ravdess-calibration
   ```

3. The [plan](../../docs/final_benchmark.md#plan), with all checks and calibrations, also failed ones:

   ```bash
   CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
   ferrep bounded --profile config/resources/gpu-96g.json -- \
   ferrep plan-final --resource-profile config/resources/gpu-96g.json --spec output/suite.json \
     --bounds bounds.json --check output/fan-check/result.json \
     --calibration output/fan-ravdess-calibration/receipt.json \
     --calibration output/fan-cremad-calibration/receipt.json \
     --calibration output/fan-dfew-calibration/receipt.json \
     --shared-cost output/cost-shared/cost.json --method-cost output/cost-fan/cost.json \
     --output output/fan-final-plan.json
   ```

4. The run:

   ```bash
   CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
   ferrep bounded --profile config/resources/gpu-96g.json -- \
   ferrep run-final --resource-profile config/resources/gpu-96g.json --spec output/suite.json \
     --plan output/fan-final-plan.json --adapter integrations/fan/adapter.py:FANAdapter \
     --assets assets.json --output output/fan-final
   ```

The name and the configuration come from the plan. Use the same memory limits and environment variables
in all commands. Check the result with `ferrep audit-final output/fan-final/report.json`.

`ferrep run-suite` with the same adapter runs a [suite](../../docs/gpu_suite.md) without the measured cost.
Its results cannot be compared with final reports.
