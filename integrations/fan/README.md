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

`output/fan-check/result.json` is the receipt for `--prior-cost`. It is also written when the check
fails, because the time of failed checks is a part of the cost.

## Run

Training uses the configuration below. Other batch sizes are only for checks.

```json
{"device": "cuda", "batch_size": 48, "diagnostic_updates": null}
```

```bash
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
ferrep bounded --profile config/resources/gpu-96g.json -- \
  ferrep run-suite --resource-profile config/resources/gpu-96g.json --spec output/suite.json \
  --adapter integrations/fan/adapter.py:FANAdapter --name FAN --config fan.json --assets assets.json \
  --prior-cost output/fan-check/result.json --output output/fan
```

Use the same memory limits and environment variables as for the check.
