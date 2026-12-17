# Adding a method

A method is a Python class in a separate file. It does not have to be registered in FERrep. Use API 3,
described below; APIs 1 and 2 are described in [running a method](prepared_models.md#adapter).
[`linear_rgb.py`](../examples/api3/README.md) is a complete small example.

| Member | Description |
|---|---|
| `api_version = 3` | also pass `--api-version 3` to `run` and `calibrate` |
| `__init__(*, config, classes, seed, assets)` | configuration, names of the classes in order, seed and paths of the assets |
| `train_epoch(samples, *, epoch)` | one training epoch; returns the description of the work |
| `predict(samples)` | `{"id": ..., "probabilities": [...]}` for each sample; must not change the state |
| `save_state(path)` | saves the state to one file |
| `load_state(path)` | loads the state |
| `state_fingerprint()` | SHA256 of the whole state |

Training samples have labels. Samples for prediction have only `id` and `input`. `input` describes the
prepared images, see [prepared images](prepared_models.md#adapter). Read the images from the disk one by
one; do not load the whole dataset into memory.

## State

The state must contain everything needed to continue the training: the model, the optimizer, the scheduler,
the scaler, the position of the sampler and all random generators. `state_fingerprint` covers all of them.
`predict` runs the model in inference mode and must not change, e.g., the BatchNorm statistics.

Check that training with saving and loading after each epoch gives the same result as training without a
break.

## Assets

FERrep hashes the adapter file. Other files, such as weights and additional source code, must be listed in
`assets.json`:

```json
{"encoder": {"path": "/data/encoder.pth", "sha256": "..."}}
```

The constructor receives `assets['encoder']` as an absolute path. Relative paths are resolved from the
current directory. Imported Python packages are not hashed; give their versions.

## Description of an epoch

`train_epoch` returns `ferrep.workload.v1`:

| Field | Meaning |
|---|---|
| `optimizer_updates` | number of updates of the weights |
| `input_presentations` | number of samples presented, with repetitions |
| `sample_unit` | what a sample is, e.g. `clip` |
| `unique_training_clips` | number of different clips used |
| `dropped_presentations` | samples omitted, e.g. in an incomplete batch |
| `microbatch`, `accumulation` | batch size and gradient accumulation |
| `precision` | `FP32`, `FP16`, `BF16`, `AMP-FP16` or `AMP-BF16` |
| `sampler_complete` | `true` if the whole epoch was executed |

[Calibration](evaluation_calibration.md) requires a full epoch with at least one update of the weights.

## Check

Before a final benchmark the method needs a check: a program that trains it briefly on training data only
and writes a `ferrep.method-check.v1` receipt. It should check that the weights change, the gradients are
finite and resuming gives the same result. Use `integrations/fan/check.py` as an example. The receipt of the
API 3 example cannot be used for this.

A check on the CPU does not show that the method works on a GPU.
