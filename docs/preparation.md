# Data preparation

Preparation turns an imported dataset into a cache of RGB face images. Videos from RAVDESS
and CREMA-D are decoded and the faces are detected and aligned. DFEW frames are already
aligned, so they are only checked and copied.

The required [packages](installation.md#optional-packages) are not installed with the core:

- all datasets: Pillow 11.1.0,
- videos: NumPy 1.26.4, opencv-python-headless 4.11.0.86, dlib-bin 19.24.6, ffmpeg and ffprobe.

Videos also need a directory with two dlib models: `shape_predictor_5_face_landmarks.dat`
and `mmod_human_face_detector.dat`.

## Running

`scripts/run_bounded.sh` runs a command with the required memory limits (1 GiB, no swap).

```bash
bash scripts/run_bounded.sh ferrep plan-preparation --manifest output/ravdess/manifest.json \
  --output output/ravdess-plan.json \
  --ffmpeg /usr/bin/ffmpeg --ffprobe /usr/bin/ffprobe --detectors /data/detectors

bash scripts/run_bounded.sh ferrep prepare --manifest output/ravdess/manifest.json \
  --plan output/ravdess-plan.json --import-receipt output/ravdess/receipt.json \
  --root /data/RAVDESS --output output/ravdess-cache \
  --ffmpeg /usr/bin/ffmpeg --ffprobe /usr/bin/ffprobe --detectors /data/detectors

bash scripts/run_bounded.sh ferrep verify-cache --output output/ravdess-cache
```

For DFEW omit the tool options and add `--password-file` to `prepare`. The password is not
passed on the command line of the worker and is not saved.

## More memory

If 1 GiB is not enough, e.g. for high-resolution videos, use the profile with 32 GiB of memory (24 GiB
soft limit, no swap) or [your own](installation.md#memory-limits) with the `preparation` scope:

```bash
ferrep bounded --profile config/resources/preparation-32g.json -- ferrep prepare ...
```

`bounded` passes the path of the profile in the environment variable `FERREP_PREPARATION_PROFILE`.

The profile applies to the import, `validate-dataset`, `plan-preparation` and `prepare`. Running a
method still needs the default limits or the GPU profile. The limits used by each launch are saved in
`receipt.json`.

`verify-cache` uses this profile only with `--preparation-mode`. To check the cache with the limits used for
running methods, add `--resource-profile` instead:

```bash
ferrep bounded --profile config/resources/preparation-32g.json -- \
  ferrep verify-cache --output output/ravdess-cache --preparation-mode

ferrep bounded --profile config/resources/gpu-96g.json -- \
  ferrep verify-cache --output output/ravdess-cache --resource-profile config/resources/gpu-96g.json
```

## Time budget and resuming

`--max-seconds` limits the total time of the import and all preparation attempts, 84600 s by
default. If an earlier import failed, add its status file with `--prior-import-attempt`.

`--max-clips N` pauses after N clips. Use `--resume` with the same arguments to continue.
Finished clips are verified and kept. If the process was killed, the time until the resume is
also charged. A resume with a different dataset, plan, budget or environment is refused.

A plan works only with the same source of FERrep. The exceptions are the earlier development versions
0.8.0 and 0.8.1, whose hashes are in `preparation_compat.py`: their plans can be continued, because only
the memory limits have changed since then. They are refused if the code creating the images, the tools or the
packages are different.

## Probe

To estimate the preparation time, prepare a few training clips first. `ids.json` is a JSON list of
their identifiers:

```bash
bash scripts/run_bounded.sh ferrep prepare ... --selected-ids ids.json
```

The report in `probes/` contains the number of frames, the size of the images and the detectors used.
It is finished if `selected_complete` is true. To prepare the remaining clips, run the same command
with `--resume` and without `--selected-ids`. The prepared clips are reused and the time of the
probe is charged.

## Cache

- `clips/`: one directory per clip with images and `index.json`, which lists every source frame.
- `receipt.json`, `cache.json`: written only after all clips have been prepared and verified.
- `job.json`, `ledger.json`, `status.json`, `progress.json`, `worker.log`: state of the job.

A frame without a detected face has the status `no_face`. A clip with no usable frames stays in
the receipt as `rejected`. A decoding error stops the preparation.

The face alignment is adapted from Emotion-FAN, see [its license](../LICENSES/Emotion-FAN.txt).
