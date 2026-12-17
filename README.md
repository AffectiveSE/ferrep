# FERrep

Benchmark for facial expression recognition (FER) models.

FERrep runs a method on a fixed dataset and protocol, and saves a result that can be checked
and compared with other results without running the methods again. It measures the quality and
the time cost, including the data preparation.

- Importers for RAVDESS, CREMA-D and DFEW. The data is not included.
- Data preparation: video decoding, face detection and alignment.
- Methods added as a single Python file, without changes in the benchmark.
- A time limit for each run, with pausing and resuming.
- Checksums of the data, protocol, method and results.

## Requirements

- Linux with cgroup v2 and systemd,
- Python 3.12 or newer.

```bash
python3 -m venv ~/.venvs/ferrep
source ~/.venvs/ferrep/bin/activate
pip install .
ferrep doctor
```

The core has no other dependencies. Data preparation and the GPU methods need additional packages, see
[installation](docs/installation.md).

By default, runs and data preparation require a memory limit of 1 GiB without swap.
`scripts/run_bounded.sh` runs a command with these limits. If it cannot find `ferrep`, use the
full path to the command. Other limits can be set with a [profile](docs/installation.md#memory-limits).

## Usage

Start with the [user guide](docs/user_guide.md) and the [synthetic example](examples/synthetic/README.md), which
needs no dataset. All documents are listed in the [documentation index](docs/README.md).

For a real dataset:

1. [Import the dataset](docs/datasets.md).
2. [Prepare the images](docs/preparation.md).
3. [Run a method and compare the results](docs/prepared_models.md).
4. Optionally, [use a GPU or run a method on several datasets](docs/gpu_suite.md).
5. For a full benchmark, [divide the time limit between the datasets](docs/phased_benchmark.md) or
   [measure the cost of all steps](docs/final_benchmark.md).

Formats, identifiers and rules for comparing results are described in [contracts](docs/contracts.md).

## Saved results

The [references](references/README.md) contain the reports of FAN and SVFAP on RAVDESS, CREMA-D and DFEW. A new
method can be compared with them without running FAN or SVFAP.

## Tests

```bash
bash scripts/run_bounded.sh python3 -m unittest discover -s tests/core -v
```

## Status

Version 1.0.0rc1 is a release candidate, see [release status](docs/release_status.md) and the
[changelog](CHANGELOG.md). To cite FERrep, use [CITATION.cff](CITATION.cff). Releases are prepared as
described in [releasing](docs/releasing.md). See also [contributing](CONTRIBUTING.md) and [security](SECURITY.md).

## License

MIT, see [LICENSE](LICENSE). The face alignment and the FAN adapter are based on
[Emotion-FAN](LICENSES/Emotion-FAN.txt). [SVFAP](integrations/svfap/README.md) is not included, only an adapter
for it. See [third-party code](THIRD_PARTY.md) and the [license review](docs/licensing.md).
