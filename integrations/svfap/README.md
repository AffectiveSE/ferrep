# SVFAP

[SVFAP](https://github.com/sunlicai/SVFAP) is the second method of the
[saved results](../../references/full-cohort-v1/README.md). **It cannot be run from this repository alone.**
Our implementation and the SVFAP source used in the research are not included and cannot be downloaded,
because the license of a part of the source code is unclear (see [license review](../../docs/licensing.md)).

- The saved report `svfap.json` can still be audited and compared without these files.
- To run SVFAP, [write your own adapter](#writing-your-own-adapter). It will be a different method from the
  one in `svfap.json`, but it can be compared with FAN and with the saved reports on the same data.
- If you have the original files, see [running the original implementation](#running-the-original-implementation).

## Writing your own adapter

Write an [API 3 adapter](../../docs/adapter_api.md) in one file, outside this repository if it contains code
from SVFAP. The data and the cost are handled by FERrep as for any other method; only the model is yours.

### Source and weights

1. Take the SVFAP source from GitHub. Our ZIP contained revision `8e386b93af801da0113f54b4f8a30f2608f1d4e0`
   with changed imports in `video_transforms.py`. Check the licenses of its files, some come from VideoMAE
   and timm.
2. Take the pretrained encoder weights, linked in the
   [pre-training section](https://github.com/sunlicai/SVFAP#-pre-training-svfap) of the SVFAP README. Our file
   had SHA256 `a4189b90c99f216844d26ebbf98d5eb33646f675f283e665550d5bce044df622` and 310649066 bytes; with the
   same hash you have the same encoder.
3. List the files in `assets.json`, e.g. the source packed in a ZIP and the weights. Assets must be single
   files. A ZIP with Python files can be imported after adding it to `sys.path`; relative imports may need
   changes. FERrep hashes the adapter file and the assets, but not the installed packages.

### What our implementation did

The saved report records these properties. Following them brings your method close to ours:

| Property | Value |
|---|---|
| sample | a clip of 16 frames, sampled as in `VideoClsDatasetFrame.load_video` in SVFAP `kinetics.py` |
| encoder | all 381 tensors of the encoder loaded; `head` and `fc_norm` new, `norm` not used |
| batch | `microbatch` 16, `accumulation` 6, incomplete last batch dropped |
| precision | FP32 |
| schedule | learning rate schedule for `schedule_epochs` 100, independent of the number of epochs actually run |
| augmentation | the SVFAP fine-tuning augmentation, including mixup and cutmix |
| packages | the `svfap` component, see [requirements/svfap.txt](../../requirements/svfap.txt) |

`train_epoch` returned `sample_unit: "sixteen-frame-clip"`. The number of epochs and the selection of the
best epoch on the validation set are chosen by FERrep, not by the adapter.

### Interface

Besides the [API 3 members](../../docs/adapter_api.md), the adapter needs:

- `synchronize()`, which waits for the GPU (required with `"device": "cuda"`),
- for `check.py`: the class name `SVFAPAdapter`, `encoder_fingerprint()` (SHA256 of the encoder weights only),
  and the properties `packages` (versions of the packages) and `loading` (a description of the loaded weights),
- the configuration keys `device`, `microbatch`, `accumulation`, `schedule_epochs` and `diagnostic_updates`.
  With `diagnostic_updates` 1, an epoch ends after one update; in a run it is `null`.

Read the frames of a clip from the cache one by one and skip those with a status other than `ok`
(see [prepared images](../../docs/prepared_models.md#adapter)).

### Check and run

`check.py` accepts any adapter with the interface above:

```bash
CUDA_VISIBLE_DEVICES=0 CUBLAS_WORKSPACE_CONFIG=:4096:8 \
ferrep bounded --profile config/resources/gpu-96g.json -- \
  python integrations/svfap/check.py --adapter /data/my-svfap/adapter.py \
  --resource-profile config/resources/gpu-96g.json \
  --cache output/ravdess-cache --assets assets.json --output output/svfap-check --full-shape
```

It trains on two training clips, checks that the encoder changes and that resuming gives the same result.
It does not measure the quality. `output/svfap-check/result.json` is the receipt of the check, also if it
fails.

Then follow [the final benchmark of FAN](../fan/README.md#run) with `--adapter
/data/my-svfap/adapter.py:SVFAPAdapter`, `--name`, `--config` and `--assets` of your method. Run the check
above with `measure-cost` too.

## Running the original implementation

`adapter.py` here is a small wrapper. It checks three files, loads our implementation and passes the API 3
calls to it. It contains no part of SVFAP.

| Asset | File | SHA256 |
|---|---|---|
| `svfap_adapter` | our implementation of the API 3 adapter | `2e7cf8f9a3b292408c785a4ad736df38f3464c78e35997cda23f65e99c74226a` |
| `svfap_source` | ZIP with the SVFAP source, 42242 bytes | `565cfd27de087763c789353d90db632c75ee1ae4bd8742342f1b69ee223a2349` |
| `svfap_encoder` | encoder weights, 310649066 bytes | `a4189b90c99f216844d26ebbf98d5eb33646f675f283e665550d5bce044df622` |

Files with other hashes are refused. Keep them outside the repository and create `assets.json`:

```bash
python integrations/svfap/prepare_assets.py --implementation /data/svfap-implementation.py \
  --source /data/svfap-source.zip --encoder /data/svfap-encoder.pth --output assets.json
```

Check it with the command [above](#check-and-run) without `--adapter`. For the run use
`integrations/svfap/adapter.py:SVFAPAdapter`, the name `SVFAP` and this configuration, saved as `svfap.json`:

```json
{"device": "cuda", "microbatch": 16, "accumulation": 6, "diagnostic_updates": null, "schedule_epochs": 100}
```

The commands are the same as in [the final benchmark of FAN](../fan/README.md#run).

The hash of the wrapper is a part of the method identity. `svfap.json` was created with our implementation
used directly, so a new run with the wrapper is not the same method, even with the same files. Checks,
calibrations and unfinished runs of the implementation used directly cannot be continued with it.
