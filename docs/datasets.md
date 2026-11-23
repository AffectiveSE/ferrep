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
Raw videos cannot be used directly by `ferrep run` yet.
