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

### Binary state (API 3)

`state_dict` is not practical for neural networks. An adapter with `api_version = 3` saves its state
to a file in any format:

```python
def __init__(self, *, config, classes, seed, assets): ...
def save_state(self, path): ...
def load_state(self, path): ...
def state_fingerprint(self): ...  # SHA256 of the current state
```

The state must contain everything needed to continue the training, e.g. the optimizer and the
random generators. `predict` must not change it.

`assets` maps names to paths of additional files, such as pretrained weights. They are given in a
JSON file, `{"weights": {"path": "/data/model.pth", "sha256": "..."}}`:

```bash
ferrep run ... --api-version 3 --assets assets.json
```

See the [API 3 example](../examples/api3/README.md). To run on a GPU or on several datasets, see
[GPU and suites](gpu_suite.md). To compare methods with different numbers of epochs or to measure
the time of an epoch, see [evaluation policy and calibration](evaluation_calibration.md).

An adapter is ordinary Python code and is not isolated. Run only code that you trust.

## Cost

The cost of a run is the full time of the import and preparation, including failed attempts,
plus the time of all launches of the method. Using an existing cache does not lower the cost.
If the preparation alone uses the whole time limit, the method is not started.

`compare` reports separately whether the quality and the cost can be compared. The quality
requires the same protocol, and the cost also the same environment and memory limits.
