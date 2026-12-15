# SVFAP adapter

An API 3 adapter for [SVFAP](https://github.com/sunlicai/SVFAP). It only runs a separate implementation, which
is **not included** here because the license of a part of its source code is unclear.

## Files

Three files are needed:

| File | SHA256 |
|---|---|
| implementation of the API 3 adapter | `2e7cf8f9a3b292408c785a4ad736df38f3464c78e35997cda23f65e99c74226a` |
| ZIP with the SVFAP source | `565cfd27de087763c789353d90db632c75ee1ae4bd8742342f1b69ee223a2349` |
| encoder weights | `a4189b90c99f216844d26ebbf98d5eb33646f675f283e665550d5bce044df622` |

The first two were created for our research and are not available in the SVFAP repository. The ZIP
contains revision `8e386b93af801da0113f54b4f8a30f2608f1d4e0` with changed imports. Files with other hashes
are refused. Without them you can write your own [adapter](../../docs/prepared_models.md#adapter), but it
will be a different method.

Keep the files outside the repository and create `assets.json`:

```bash
python integrations/svfap/prepare_assets.py --implementation /data/svfap-implementation.py \
  --source /data/svfap-source.zip --encoder /data/svfap-encoder.pth --output assets.json
```

## Check

[Install](../../docs/installation.md) the `svfap` component. Then check the method on the GPU server:

```bash
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
ferrep bounded --profile config/resources/gpu-96g.json -- \
  python integrations/svfap/check.py --resource-profile config/resources/gpu-96g.json \
  --cache output/ravdess-cache --assets assets.json --output output/svfap-check --full-shape
```

It trains on two training clips and checks that resuming gives the same result. It does not measure the
quality. `output/svfap-check/result.json` is the receipt of the check, also if it fails.

## Run

Use the adapter `integrations/svfap/adapter.py:SVFAPAdapter` with this configuration:

```json
{"device": "cuda", "microbatch": 16, "accumulation": 6, "diagnostic_updates": null, "schedule_epochs": 100}
```

The numbers of epochs for a time limit can be chosen with the [final benchmark](../../docs/final_benchmark.md).

The hash of this adapter is a part of the method identity. Checks, calibrations and unfinished runs of the
implementation used directly cannot be continued with it.
