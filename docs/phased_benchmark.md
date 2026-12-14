# Phased benchmark

A phased benchmark runs one method on several datasets within one time limit:

1. [Prepare](preparation.md) the datasets.
2. Check the method, e.g. with [`check.py` for FAN](../integrations/fan/README.md).
3. [Calibrate](evaluation_calibration.md) the method on each dataset.
4. Choose the numbers of epochs.
5. Train on all datasets, then test.

Unlike in [`run-suite`](gpu_suite.md), no test starts until the training on all datasets is finished.

## Numbers of epochs

Set the minimum and maximum number of epochs for each dataset before the calibration:

```json
{
  "ravdess": {"minimum": 1, "ceiling": 20},
  "cremad": {"minimum": 1, "ceiling": 20}
}
```

```bash
bash scripts/run_bounded.sh ferrep allocate-budget --spec output/suite.json --bounds bounds.json \
  --check output/fan-check/result.json \
  --calibration output/ravdess-calibration/receipt.json \
  --calibration output/cremad-calibration/receipt.json \
  --output output/allocation.json
ferrep audit-allocation output/allocation.json
```

The suite must use the schema `ferrep.suite-spec.v2`. Repeat `--check` and `--calibration` for all
receipts, including failed ones. Each dataset needs exactly one successful calibration. The last
check must have passed.

The calculation uses only the measured times, not the quality:

- The planned limit is 84600 s, or 1 s less than the limit of the suite if that is lower.
- An epoch is assumed to take 1.25 times the measured training and validation.
- The test time is estimated from the validation time and the number of clips and frames. The reserve for
  the tests is 1.5 times this estimate plus the loading time and 300 s, at least 1800 s.
- The training gets the time left after the preparation, checks, calibrations, loading and the test
  reserve, at most 64800 s.
- If the maximum numbers of epochs do not fit, they are all reduced proportionally and rounded down,
  but not below the minimum. If this is still too much, epochs are removed one at a time from the
  dataset with the longest training.

If even the minimum does not fit, the status is `infeasible`, the exit code is 2 and the benchmark
cannot be started.

## Run

```bash
bash scripts/run_bounded.sh ferrep run-phased-suite --spec output/suite.json \
  --allocation output/allocation.json --adapter method.py:Method --name method \
  --output output/method-phased
ferrep audit-suite output/method-phased/result.json
ferrep compare-suites output/other-phased/result.json output/method-phased/result.json
```

The number of epochs in the protocols is replaced with the allocated one. The remaining options are the
same as in `run-suite`. The method, its configuration, the version of FERrep and the environment must
be the same as during the calibration.

After the training, the best epoch of each dataset is saved in `selection.json`. When all datasets are
ready, `barrier.json` is created and the tests start. From this moment the training cannot be continued.
If a test fails, `--resume` repeats only the test.

An epoch does not start if the remaining epochs would not fit in the time of the dataset. The time for
the other datasets and for the tests stays reserved. If the time runs out, there is no `result.json`.

The cost includes the preparation, checks, calibrations, choosing the numbers of epochs and all
launches. It is the sum of the times from the receipts. The [final benchmark](final_benchmark.md) also
counts the time outside the receipts, e.g. loading Python or a command that failed early.
