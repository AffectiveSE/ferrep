# Running a method on prepared images

A run needs a complete [cache](preparation.md). The source videos and the detector files are
no longer needed.

## Running

First create a protocol. Use the same protocol for all methods that you want to compare.

```bash
ferrep plan-prepared-run --cache output/ravdess-cache --output output/protocol.json \
  --epochs 2 --max-seconds 86400

bash scripts/run_bounded.sh ferrep run --cache output/ravdess-cache \
  --protocol output/protocol.json --adapter examples/prepared/rgb_centroid.py:RGBCentroid \
  --name rgb-centroid --output output/rgb-centroid

ferrep audit output/rgb-centroid/result.json
ferrep compare output/other/result.json output/rgb-centroid/result.json
```

The example method uses the mean colour of the images and needs Pillow. It only shows how to
write an adapter.

- `--mode inference_only --epochs 0` creates a protocol without training.
- `--purpose benchmark` marks a benchmark run. The default is `diagnostic`.
- `run --max-epochs N` pauses after N epochs and `--resume` continues the run.

The hashes of all images are checked before the method is loaded and after it finishes.

## Adapter

An adapter is a class in a single Python file:

```python
class Method:
    api_version = 2

    def __init__(self, *, config, classes, seed): ...
    def train_epoch(self, samples, *, epoch): ...
    def predict(self, samples): ...
    def state_dict(self): ...
    def load_state_dict(self, state): ...
```

`config` comes from the `--config` JSON file. `predict` returns a list of
`{"id": ..., "probabilities": [...]}`. The state must be JSON data.

A training sample has `id`, `input` and `label`. A sample for prediction has no label. `input`
describes the images, which the adapter loads itself:

```json
{
  "kind": "ordered-rgb-frames-v1",
  "cache_root": "/data/ravdess-cache",
  "index_path": "/data/ravdess-cache/clips/<clip>/index.json",
  "index_sha256": "...",
  "frames": 120
}
```

Frames in the index are in the original order. Skip those with a status other than `ok`. For the
others, `output.path` is relative to `cache_root`. The adapter must not modify the cache.

Rejected clips are not passed to the adapter. In validation and test they count as wrong
predictions.

An adapter is ordinary Python code and is not isolated. Run only code that you trust.

## Cost

The cost of a run is the full time of the import and preparation, including failed attempts,
plus the time of all launches of the method. Using an existing cache does not lower the cost.
If the preparation alone uses the whole time limit, the method is not started.

`compare` reports separately whether the quality and the cost can be compared. The quality
requires the same protocol, and the cost also the same environment and memory limits.
