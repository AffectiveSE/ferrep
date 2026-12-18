# Datasets

The importers read existing local files and create a manifest and a receipt. They do not download, 
copy or modify the videos. Obtain each dataset from its author under their terms.

## Obtaining the data

| Dataset | Source | What to supply |
|---|---|---|
| RAVDESS | [Zenodo](https://zenodo.org/records/1188976) | `Video_Speech_Actor_01.zip` to `_24.zip`, extracted |
| CREMA-D | [GitHub](https://github.com/CheyneyComputerScience/CREMA-D) | the `VideoFlash` directory with the real FLV files |
| DFEW | the authors, after signing the license | the original archives and the password, not extracted |

CREMA-D stores the videos in Git LFS. Without it, the repository contains small text files instead of videos
and the import fails with `Git LFS pointer is not a video`:

```bash
git clone https://github.com/CheyneyComputerScience/CREMA-D.git
cd CREMA-D && git lfs pull --include "VideoFlash/*"
```

The directory structure does not matter: the importers find the files by their names and list the others in
the receipt as excluded. Symlinks are not allowed. The contents of the files are part of the data identity, so
use the original files, not converted ones; otherwise the results cannot be compared with the
[saved results](../references/full-cohort-v1/README.md).

## RAVDESS and CREMA-D

Like data preparation, the import requires the memory limits, so run it with `scripts/run_bounded.sh` or
[`ferrep bounded`](installation.md#memory-limits). Without them it fails with `MVP requires MemoryMax<=1GiB...`.

```bash
bash scripts/run_bounded.sh ferrep import-ravdess --root /data/RAVDESS --output output/ravdess \
  --ffprobe /usr/bin/ffprobe
bash scripts/run_bounded.sh ferrep import-cremad --root /data/CREMA-D/VideoFlash --output output/cremad
```

Relative paths are relative to the main directory of the repository, which `run_bounded.sh` uses as the working
directory.

`--ffprobe` is optional. It checks that each file has a readable video stream, but does not
decode the frames. The output directory must be new and outside the dataset. It contains
`manifest.json`, `receipt.json` (profile, hashes, excluded files, time) and `status.json`.

| | RAVDESS | CREMA-D |
|---|---|---|
| Files | extracted MP4, speech, modality `01` | extracted FLV, sentences DFA/IOM/IWW/TAI, intensity XX |
| Train | 704 clips, 16 actors | 1296 clips, 54 actors |
| Validation | 176 clips, 4 actors | 432 clips, 18 actors |
| Test | 176 clips, 4 actors | 456 clips, 19 actors |

Both use six classes: neutral, happy, sad, angry, fear, disgust. The actor splits are our
own, not official splits of these datasets. Use `--profile FILE.json` for another selection,
under a different profile name.

An import will fail if a selected recording is missing, duplicated, or empty; if a path is a symlink; 
or if an actor or identical file occurs in more than one split. Other recordings are listed in the 
receipt, along with the reason for their exclusion.

After moving the data, check the files again:

```bash
bash scripts/run_bounded.sh ferrep validate-dataset output/ravdess/manifest.json --root /new/data/RAVDESS
```

`data_id` does not depend on file paths, so moving or rearranging the same files keeps it.
Raw videos and DFEW archives cannot be used directly by `ferrep run`. [Prepare](preparation.md) them first.

## DFEW

```bash
bash scripts/run_bounded.sh ferrep import-dfew --root /data/DFEW --output output/dfew \
  --password-file ~/.dfew-password
```

The root directory must contain the original archives: `Clip/clip_224x224_part_1.zip` to
`part_11.zip`, and `EmoLabel_DataSplit/train(single-labeled).zip` and `test(single-labeled).zip`.
Their hashes must match the bundled profile.

DFEW is read only from the original password-protected archives, without extracting them. Extracted frames
are not supported: the hashes of the archives show that the data is the original distribution, and another
source would change the identity of the preparation, so the results could not be compared with the
[saved results](../references/full-cohort-v1/README.md).

Save the password once in a file that only you can read, and pass it to `import-dfew` and `prepare`:

```bash
install -m 600 /dev/null ~/.dfew-password
nano ~/.dfew-password        # only the password, in one line
```

Without `--password-file` the command asks for the password, but this does not work in background jobs
and under `run_bounded.sh` the typed password may be visible. The password is never saved.

The profile uses the official fold 1 and seven classes: the six above and surprise. The
validation set is our own stratified 10% of the official training set.

| Train | Validation | Test |
|---|---|---|
| 8417 clips | 938 clips | 2341 clips |

Clip 08064 (train) is excluded because it is an exact copy of test clip 00300. DFEW does not
identify actors or movies, so `group` is `null` and the splits are not subject-independent.

The archives are not extracted and the images are not decoded during the import.

## Preparation contract

A preparation plan describes how source files become RGB frames: the ordered steps, their
versions, parameters and hashes of the tools used. A receipt lists the outcome for every
sample, including rejected ones, and the time of every attempt, including failed ones.

```bash
ferrep validate-preparation --manifest output/ravdess/manifest.json --plan plan.json --receipt receipt.json
```

This command checks only the two JSON files. It does not prepare any data. See [preparation](preparation.md)
for the actual preparation.
