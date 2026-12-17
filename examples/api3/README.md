# API 3 example

`linear_rgb.py` is a small adapter with a binary state: a linear classifier on the mean colour
of the images. It is not an emotion recognition method.

Run the check from the main directory of the repository:

```bash
pip install Pillow==11.1.0 numpy==1.26.4
bash scripts/run_bounded.sh python examples/api3/check_interface.py --output /tmp/ferrep-api3.json
```

The script trains the adapter on two generated images. It checks that a model loaded from a
saved state gives the same result as training without a break. A correct run prints
`"status": "PASS"`.

The dictionary returned by `train_epoch` describes the completed epoch. It is needed only for
[calibration](../../docs/evaluation_calibration.md).

To use the adapter on a prepared dataset, add
`--adapter examples/api3/linear_rgb.py:LinearRGB --api-version 3` to `ferrep run`.
See [adding a method](../../docs/adapter_api.md) for writing your own.
