# Release status

Version 1.0.0. The [repository](https://github.com/AffectiveSE/ferrep) is public, but the release has not
been published yet.

## Tested

- All tests in `tests/core` pass on Linux with Python 3.12 and a limit of 1 GiB.
- `scripts/build_release.py` builds the source archive and the wheel, installs the wheel in a new environment
  without network access and runs the tests and an external method there.
- The saved FAN and SVFAP reports are audited by the tests, and their comparison gives the saved
  `comparison.json`.
- On a GPU server: the import and preparation of RAVDESS, CREMA-D and DFEW, and the final benchmark of FAN on
  them: check, calibrations, plan, run and `audit-final`.

## Tested with earlier research code

The saved reports were made with research code that preceded this repository and has a different source hash.

- The FAN and SVFAP reports in [references](../references/full-cohort-v1/README.md) were created with version
  0.8.2.dev1 of that code.
- Version 0.10.0.dev1 of that code ran the final benchmark with FAN and the SVFAP adapter on synthetic tasks
  with 6 and 7 classes, on an RTX 6000 Ada, in 258.34 s: calibration, pausing and resuming, testing after all
  training, audit and comparison. Earlier, the checks of FAN and SVFAP passed on RAVDESS, CREMA-D and DFEW.
  These runs do not measure the quality.

## Not done

- Running SVFAP with this version, because its files are not included, see [SVFAP](../integrations/svfap/README.md).
- GitHub release with the built packages.
- Checking the license of the SVFAP files supplied by users, see [licensing](licensing.md).

There is no CI. The checks in [releasing](releasing.md) are run manually.
