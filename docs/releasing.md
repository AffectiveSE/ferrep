# Releasing

There is no CI. Run these steps manually for each release candidate.

## 1. Check the files

`PUBLICATION_MANIFEST.json` lists all published files with their sizes and SHA256. `MANIFEST.in` lists the
same files for the source archive. After any change, update both and check the tree:

```bash
python3 scripts/verify_tree.py
```

The check refuses missing, changed and additional files, also `.git`. Run it on an exported copy, e.g.
`git archive HEAD | tar -x -C /tmp/ferrep-release`. It also refuses the SVFAP files from
[licensing](licensing.md), even under other names. Datasets, weights, passwords and logs must not be in
the repository.

## 2. Build and test

Install the tools from `requirements/build.txt` in a separate environment. The output directory must be new
and outside the source tree:

```bash
bash scripts/run_bounded.sh /path/to/build-env/bin/python scripts/build_release.py \
  --output /path/to/candidate-build
```

The script builds the source archive and the wheel from it, installs the wheel without network access and
runs the tests outside the source tree. It also runs two synthetic methods, removes the code of one of them
and compares their results. `verification.json` in the output directory contains the result and the hashes.

Then run the [API 3 example](../examples/api3/README.md) and audit the [saved results](../references/README.md)
with the installed package.

To check `CITATION.cff`, install `requirements/release-check.txt` in another environment, download the
[CFF 1.2.0 schema](https://raw.githubusercontent.com/citation-file-format/citation-file-format/1.2.0/schema.json)
and run:

```bash
python scripts/check_citation.py --schema /path/to/schema.json
```

It also checks that the version in `CITATION.cff`, `pyproject.toml` and `release/metadata-draft.json` is the same.

A method that will be published with GPU results must be checked on the target GPU with this version of FERrep.

## 3. Collect the files

```bash
python scripts/prepare_archive.py --build /path/to/candidate-build --output /path/to/handoff
```

The script checks the build and copies the source archive, the wheel, `verification.json`, `CITATION.cff`,
`CHANGELOG.md`, `THIRD_PARTY.md`, the manifest and `release/metadata-draft.json`, with `SHA256SUMS`. It does
not upload anything.

`release/metadata-draft.json` is a worksheet, not a Zenodo request. Replace the placeholders with real values
before publishing.

## 4. Publish

1. Fill in the repository URL, contact and other metadata. If the DOI should be in `CITATION.cff`, reserve it
   in a Zenodo draft first ([guide](https://help.zenodo.org/docs/deposit/create-new-upload/)).
2. Build and check again, because the files have changed.
3. Create the tag and publish the files from the handoff as a Zenodo record of type Software. Cite the DOI of
   the version, not the concept DOI ([records and versions](https://help.zenodo.org/docs/deposit/about-records/)).
