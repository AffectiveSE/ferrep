# Evaluation policy and calibration

## Evaluation policy

Results with v2 protocols can be compared only if the number of epochs is the same. This is a
problem when methods need different training. An evaluation policy fixes the common rules and
leaves the number of epochs to the method.

```json
{
  "schema": "ferrep.evaluation-policy.v1",
  "study_sha256": "...",
  "transform_policy_sha256": "...",
  "budget_policy_sha256": "...",
  "recipe_policy": "prespecified_method_specific_training",
  "rejection_policy": "retain_in_denominator"
}
```

The three hashes identify documents that describe the study, the allowed image transformations and
the time budget. Write these documents before the first run. FERrep compares the hashes, but does
not check the content of the documents.

```bash
ferrep plan-prepared-run --cache output/ravdess-cache --output output/protocol.json \
  --epochs 20 --evaluation-policy policy.json
```

This creates a v3 protocol. Results can be compared if everything except the number of epochs is the
same: data, splits, classes, preparation, seed, time limit and policy.

A suite of v3 protocols needs the schema `ferrep.suite-spec.v2`, with the same fields as v1. All
its protocols must have the same policy.

## Calibration

Calibration measures the time of one full training epoch and validation. It helps to choose the
number of epochs that fits in the time limit.

```bash
bash scripts/run_bounded.sh ferrep calibrate --cache output/ravdess-cache \
  --protocol output/protocol.json --adapter method.py:Method --name method \
  --max-seconds 3600 --output output/calibration
ferrep audit-calibration output/calibration/receipt.json
```

The options `--config`, `--assets`, `--resource-profile` and `--api-version` are the same as in
[`run`](gpu_suite.md). The protocol must be v3.

The method does not receive the test split, and no quality metrics are calculated. The trained
model is not used later. The receipt contains the times of loading, training, validation, saving the
state and checking the files.

`--resume` repeats a failed calibration from the beginning. The time of every attempt is counted.

`train_epoch` must return a description of the epoch:

```python
return dict(schema='ferrep.workload.v1', optimizer_updates=10, input_presentations=160,
            sample_unit='clip', unique_training_clips=160, dropped_presentations=5,
            microbatch=16, accumulation=1, precision='FP32', sampler_complete=True)
```

`sampler_complete` is true if the whole epoch was executed. `dropped_presentations` is the number of
samples omitted in an incomplete last batch. An adapter with `"device": "cuda"` in its
configuration must also have a `synchronize()` method that waits for the GPU.

## Cost

The calibration is a part of the cost of the method. Add the receipts of all calibrations, including
failed ones, to the suite:

```bash
ferrep run-suite ... --prior-calibration output/ravdess-calibration/receipt.json \
  --prior-calibration output/cremad-calibration/receipt.json
```

The method, its configuration, the version of FERrep and the environment must be the same as during the
calibration.

FERrep can also [choose the numbers of epochs](phased_benchmark.md) from the calibrations.
