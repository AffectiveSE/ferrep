# User guide

This guide shows how to run a new method and compare it with saved results. FAN and SVFAP are only
examples; any method with an [adapter](adapter_api.md) can be used.

## 1. Install

[Install](installation.md) FERrep and the packages needed for your data and method. Then check them:

```bash
ferrep doctor
ferrep bounded --profile config/resources/local.json -- ferrep doctor --check-resources
```

Try the [synthetic example](../examples/synthetic/README.md) and the [API 3 example](../examples/api3/README.md).
They need no data.

## 2. Import the data

FERrep does not download datasets. Obtain them from their authors and [import](datasets.md) the local files.
The bundled profiles define the classes and splits used in our study.

A different dataset needs its own importer that creates a manifest with classes, splits and persons.
FERrep does not create splits automatically. See [contracts](contracts.md).

Before the first run, decide which datasets, classes, splits, seed, evaluation policy and time limit you
use. Changing any of them later creates a different benchmark.

## 3. Prepare the data

Create a plan and [prepare](preparation.md) each dataset, then check the cache with `verify-cache`. In a final
benchmark, run these commands with [`measure-cost`](final_benchmark.md#measuring-the-preparation), so that
their time, including failed attempts, is charged. If the caches were prepared before, import their cost
with `import-preparation-cost`.

To compare with the [saved results](../references/full-cohort-v1/README.md), the same caches are needed.

## 4. Add the method

Write an [API 3 adapter](adapter_api.md) and list its weights in `assets.json`. Prepare a check that trains
the method on a few training clips and confirms that resuming gives the same result, like `check.py` for
[FAN](../integrations/fan/README.md). Then [calibrate](evaluation_calibration.md) the method on each dataset.

## 5. Run

Create a [final plan](final_benchmark.md#plan) and run it. The run is finished when `report.json` exists and
`audit-final` accepts it:

```bash
ferrep audit-final output/method-final/report.json
```

A paused run is continued with `--resume` and the same inputs. Do not change the method, the data, the
environment or FERrep in the meantime.

## 6. Compare

```bash
ferrep compare-finals references/full-cohort-v1/fan.json output/method-final/report.json
```

The comparison uses only the reports. Results of single datasets (`run`) and final reports (`run-final`)
cannot be compared with each other. Report UAR, accuracy, macro-F1, coverage and the cost for each dataset.
A single seed and split do not show the variance of the results.
