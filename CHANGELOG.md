# Changelog

Versions before 1.0.0 were development versions and release candidates and were not released. The saved FAN
and SVFAP results were made with earlier research code, which had some of the same version numbers, not with
the code of this repository, see [release status](docs/release_status.md).

## 1.0.0

- Repository URL, security contact and affiliation of the author.
- `ferrep bounded --unit NAME` runs a command in the background as a user service; it requires
  `Linger=yes` and refuses to start while another FERrep job is running.
- `run_bounded.sh` finds commands of the active virtual environment.
- The `fan` and `svfap` requirements install PyTorch with CUDA from the PyTorch index.
- Clear errors for a missing ffmpeg or ffprobe and for a preparation plan that does not match.
- Documentation: where to obtain the datasets, the dlib detector files and long-running jobs; the preparation
  of all three datasets; the final benchmark of FAN step by step; how to write an own SVFAP adapter.
- The `svfap` requirements include opencv-python-headless.
- No changes in data preparation, training or metrics.

## 1.0.0rc1

- Saved FAN and SVFAP reports from the full study, with instructions for auditing and comparing them.
- Documentation for users and for adding a method, license review, citation file.
- Scripts for building and checking a release and the list of published files.
- No changes in data preparation, training or metrics.

## 0.10.1.dev1

- `verify-cache --preparation-mode` and `--resource-profile`.

## 0.10.0.dev1

- `doctor`, `bounded` and resource profiles v2 for the CPU, the GPU and data preparation.
- Package installation with `pip`, optional dependency lists.
- SVFAP adapter, which runs an implementation supplied by the user.

## 0.9.0.dev1

- Final benchmark: `measure-cost`, `plan-final`, `run-final`, `audit-final` and `compare-finals`.
  The cost includes the time of all commands executed before the run.

## 0.8.2.dev1

- `validate-dataset` uses the preparation profile too. Plans of 0.8.1 can be continued.

## 0.8.1.dev1

- Separate memory profile for data preparation. Plans of 0.8.0 can be continued.

## 0.8.0.dev1

- Numbers of epochs chosen from calibrations, training on all datasets before the first test.

## 0.7.0.dev1

- Evaluation policy and v3 protocols, calibration of the epoch time.

## 0.6.1.dev1

- FAN adapter, diagnostics of failed GPU starts.

## 0.6.0.dev1

- API 3 with a binary model state, GPU profile, suites of several datasets.

## 0.5.0.dev1

- Running methods on prepared images (API 2).

## 0.4.0.dev1

- Data preparation with a verified cache.

## 0.3.0.dev1

- DFEW import, preparation plan and receipt.

## 0.2.0.dev1

- RAVDESS and CREMA-D import.

## 0.1.0.dev1

- Core with synthetic data: runs with pausing and resuming, audit and comparison of results.
