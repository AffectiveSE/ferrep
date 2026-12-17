# Release status

Version 1.0.0rc1 is a release candidate. It has not been published.

## Tested

- All tests in `tests/core` pass on Linux with Python 3.12 and a limit of 1 GiB.
- `scripts/build_release.py` builds the source archive and the wheel, installs the wheel in a new environment
  without network access and runs the tests and an external method there.
- The saved FAN and SVFAP reports are audited by the tests, and their comparison gives the saved
  `comparison.json`.

## Tested with earlier research code

The GPU tests were made with research code that preceded this repository. They do not apply to
1.0.0rc1, which has a different source hash.

- The FAN and SVFAP reports in [references](../references/full-cohort-v1/README.md) were created with version
  0.8.2.dev1 of that code.
- Version 0.10.0.dev1 of that code ran the final benchmark with FAN and the SVFAP adapter on synthetic tasks
  with 6 and 7 classes, on an RTX 6000 Ada, in 258.34 s: calibration, pausing and resuming, testing after all
  training, audit and comparison. Earlier, the checks of FAN and SVFAP passed on RAVDESS, CREMA-D and DFEW.
  These runs do not measure the quality.

## Not done

- Running 1.0.0rc1 on a GPU. Checks and calibrations must be repeated with this version anyway, because
  they depend on the version of FERrep.
- Repository URL, contact for security issues, affiliation and DOI.
- Review of the Git history before publishing.
- Checking the license of the SVFAP files supplied by users, see [licensing](licensing.md).

There is no CI. The checks in [releasing](releasing.md) are run manually.
