# Final benchmark

The final benchmark runs one method on all datasets, like the [phased benchmark](phased_benchmark.md), but
charges the full time of all commands executed before it, including the failed ones. The result is a
single report.

1. Measure the preparation of the datasets.
2. Measure the checks and calibrations of the method.
3. Create a plan with the numbers of epochs.
4. Run the method.
5. Compare the reports.

## Measuring the preparation

`measure-cost` runs the command given after `--` and saves its time:

```bash
bash scripts/run_bounded.sh ferrep measure-cost --output output/cost-shared \
  --group shared --purpose shared_preparation -- \
  ferrep import-ravdess --root /data/RAVDESS --output output/ravdess

bash scripts/run_bounded.sh ferrep measure-cost --output output/cost-shared --resume \
  --group shared --purpose shared_preparation --evidence preparation=output/ravdess-cache -- \
  ferrep prepare --manifest output/ravdess/manifest.json --plan output/ravdess-plan.json \
  --import-receipt output/ravdess/receipt.json --root /data/RAVDESS --output output/ravdess-cache ...
```

Use the same `--output` for the import, planning and preparation of all datasets, with `--resume` from the
second command on. `--evidence` connects the measured time with the created cache.

- The output of the command is saved in a log in the cost directory. Check it before publishing.
- A failed command is charged too. Repeat it with `--resume`.
- `--max-seconds` limits the total time, 84600 s by default. When it runs out, the command and all its
  subprocesses are stopped.
- If `measure-cost` itself was killed, the time until the resume is also charged.

If the datasets were already prepared for another method, take the cost from its report. The same
caches must be used:

```bash
bash scripts/run_bounded.sh ferrep import-preparation-cost --reference output/other-final/report.json \
  --output output/cost-shared.json
```

## Measuring the method

Measure all checks and [calibrations](evaluation_calibration.md) of the method in a separate directory.
`--group` is the name of the method. Finish the preparation first, because `--prior-cost` contains
its final cost:

```bash
bash scripts/run_bounded.sh ferrep measure-cost --output output/cost-method --group method \
  --purpose method_measurement --prior-cost output/cost-shared/cost.json \
  --evidence check=output/check/result.json -- python3 check.py ...

bash scripts/run_bounded.sh ferrep measure-cost --output output/cost-method --group method --resume \
  --purpose method_measurement --prior-cost output/cost-shared/cost.json \
  --evidence calibration=output/ravdess-calibration/receipt.json -- \
  ferrep calibrate --cache output/ravdess-cache --protocol output/ravdess-protocol.json \
  --adapter method.py:Method --name method --output output/ravdess-calibration
```

For a GPU method use `ferrep bounded` with the [GPU profile](gpu_suite.md#gpu) instead of `run_bounded.sh` and
add `--resource-profile` to both commands.

A check is a program supplied with the method, e.g. [`check.py` for FAN](../integrations/fan/README.md).
It writes a `ferrep.method-check.v1` receipt.

## Plan

`suite.json` and `bounds.json` are the same as in the [phased benchmark](phased_benchmark.md#numbers-of-epochs).
Choose the bounds before looking at any test results.

```bash
bash scripts/run_bounded.sh ferrep plan-final --spec output/suite.json --bounds bounds.json \
  --check output/check/result.json \
  --calibration output/ravdess-calibration/receipt.json \
  --calibration output/cremad-calibration/receipt.json \
  --shared-cost output/cost-shared/cost.json --method-cost output/cost-method/cost.json \
  --output output/final-plan.json
ferrep audit-final-plan output/final-plan.json
```

Repeat `--check` and `--calibration` for all receipts, including failed ones. All of them must be connected
with the measured costs by `--evidence`.

The numbers of epochs are calculated as in the phased benchmark, but from the measured time of whole
commands, with additional 300 s reserved for the benchmark itself. If the minimum does not fit, the
status is `infeasible` and the exit code is 2.

## Run

```bash
bash scripts/run_bounded.sh ferrep run-final --spec output/suite.json --plan output/final-plan.json \
  --adapter method.py:Method --output output/method-final
```

Add `--assets` and `--resource-profile` if the method needs them. The name, configuration and API version
come from the plan. The method, the data, the version of FERrep and the environment must be the same as
during the measurements. The caches may be moved to another directory.

Tests start after the training on all datasets. `--max-epochs N` pauses the run and `--resume`
continues it. `report.json` is created only if everything was finished within the time limit.

## Comparison

```bash
ferrep audit output/method-final/report.json
ferrep compare output/other-final/report.json output/method-final/report.json
```

The total cost is the sum of:

- the preparation of all datasets,
- the checks and calibrations of the method,
- the planning,
- all launches of `run-final`.

The times saved in the individual receipts are only checked against the measured ones and are not added
again. Copying the data, installing the packages and earlier training of the model are not included.

The quality can be compared if the data, protocols and evaluation policy are the same. The numbers of epochs
may differ. The cost also requires the same environment, memory limits and allocation rules. The metrics
of the datasets are not averaged.

Older reports `ferrep.final-benchmark.v1` can be audited and compared, but their plans cannot be run.
