# Datasets

The importers read existing local files and create a manifest and a receipt. They do not download, 
copy or modify the videos. Obtain each dataset from its author under their terms.

```bash
ferrep import-ravdess --root /data/RAVDESS --output output/ravdess --ffprobe /usr/bin/ffprobe
ferrep import-cremad --root /data/CREMA-D/VideoFlash --output output/cremad
```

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
ferrep validate-dataset output/ravdess/manifest.json --root /new/data/RAVDESS
```

`data_id` does not depend on file paths, so moving or rearranging the same files keeps it.
Raw videos and DFEW archives cannot be used directly by `ferrep run`. [Prepare](preparation.md) them first.

## DFEW

```bash
ferrep import-dfew --root /data/DFEW --output output/dfew --password-file /private/dfew-password.txt
```

The root directory must contain the original archives: `Clip/clip_224x224_part_1.zip` to
`part_11.zip`, and `EmoLabel_DataSplit/train(single-labeled).zip` and `test(single-labeled).zip`.
Their hashes must match the bundled profile. Without `--password-file` the command asks for the
password. The password is never saved.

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
