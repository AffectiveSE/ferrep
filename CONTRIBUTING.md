# Contributing

A new method does not need changes in FERrep. Write it as an external [adapter](docs/adapter_api.md).
Do not add datasets, weights, passwords, logs or code that may not be redistributed.

Changes in the core should come with tests. Changes in evaluation, cost, checkpoints or data selection
change the identity of results; describe what happens with older results. Do not edit saved results.
Keep the license notices of adapted code.

There is no CI. Run the tests and the [release checks](docs/releasing.md) manually:

```bash
bash scripts/run_bounded.sh python3 -m unittest discover -s tests/core -v
```

Report bugs in the [issues](https://github.com/AffectiveSE/ferrep/issues). When reporting a bug, give the version, the command, the environment, the expected result and, if possible,
a small example with synthetic data. Remove passwords, personal paths and dataset content.
For security issues see [SECURITY.md](SECURITY.md).
