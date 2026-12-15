# Contracts

All files are JSON with a `schema` field. Unknown or missing fields, repeated keys and NaN are
rejected. Files that record results also contain their own SHA256 (`artifact_sha256`).

## Schemas

| Schema | Content |
|---|---|
| `ferrep.dataset.v1` | synthetic numeric vectors |
| `ferrep.dataset.v2` | video files (RAVDESS, CREMA-D) |
| `ferrep.dataset.v3` | aligned images in ZIP archives (DFEW) |
| `ferrep.dataset.v4` | prepared images, created from a cache |
| `ferrep.preparation-plan.v1`, `ferrep.preparation-receipt.v1` | data preparation and its cost |
| `ferrep.protocol.v1`, `ferrep.result.v1` | run on synthetic data |
| `ferrep.protocol.v2`, `ferrep.result.v2` | run on prepared data |
| `ferrep.protocol.v3`, `ferrep.result.v3` | as above, with a common [evaluation policy](evaluation_calibration.md) |
| `ferrep.suite-spec.v1`, `ferrep.suite-result.v1` | run on several datasets |
| `ferrep.suite-spec.v2`, `ferrep.suite-result.v2` | as above, for v3 protocols |
| `ferrep.calibration.v1` | measured time of one epoch |
| `ferrep.allocation.v1` | [numbers of epochs](phased_benchmark.md) that fit in the time limit |
| `ferrep.suite-result.v3` | suite trained on all datasets before the first test |
| `ferrep.preparation-probe.v1` | preparation of selected clips |
| `ferrep.prior-cost.v1` | [measured time](final_benchmark.md) of the commands executed before a benchmark |
| `ferrep.final-plan.v2`, `ferrep.final-benchmark.v2` | plan and report of the final benchmark |
| `ferrep.resources.v2` | [memory limits](installation.md#memory-limits) |
| `ferrep.resources.v1` | older limits for one server, still accepted |
| `ferrep.method-check.v1`, `ferrep.method-startup-failure.v1` | check of a method before a run |

## Datasets

A sample has an `id`, `split` (`train`, `validation`, `test`), `label` (class number), `group`
(person) and `input`. Every split must contain every class. The same person or identical content
cannot occur in two splits. If the persons are unknown, `group` is `null`.

## Identifiers

| Identifier | Depends on |
|---|---|
| `data_id` | samples, labels and splits, but not file paths |
| `protocol_id` | data and evaluation rules |
| `evaluation_id` | as `protocol_id`, without the number of epochs (v3 protocols) |
| `recipe_id` | number of epochs and `method_id` (v3 protocols) |
| `method_id` | name, class, source, configuration, API version and assets of the method |
| `run_id` | random, different for each run |
| `core` | version and source of FERrep |

## Adapters

| API | Input | State |
|---|---|---|
| 1 | synthetic vectors | JSON |
| 2 | prepared images | JSON |
| 3 | prepared images | binary file |

The methods of an adapter are described in [running a method](prepared_models.md#adapter).
`predict` returns one record for each sample, in any order. The probabilities are in the order of
the classes in the protocol and must sum to 1. `null` instead of the probabilities means a
rejected sample.

## Evaluation

Training uses only the train split. The epoch with the highest validation UAR is selected, the
earliest one in case of a tie. The test starts after all epochs.

UAR is the mean recall of all classes. Accuracy, macro-F1, coverage and the confusion matrix are
also saved. A rejected sample counts as an error. If several classes have the same probability,
the first one is used.

## Runs

- The state is saved after each epoch. An interrupted epoch is repeated.
- A run can be resumed only with the same data, protocol, method, version of FERrep and environment.
- All launches count towards the time limit. If the process was killed, the time until the resume is also
  counted.
- `result.json` is created only after a complete run and is never overwritten.

## Results

`audit` recalculates the metrics from the saved predictions and checks the identifiers, the epoch
selection and the cost. It does not run the method.

`compare` compares the quality only if the protocols are the same. Only v3 protocols may have
different numbers of epochs. The cost also requires the same
environment and memory limits. For incompatible results the exit code is 2.

The hashes detect changed files. They do not prove who created a result or that an adapter did not
read the test labels from the disk.
