# Synthetic example

This example shows how to run two methods and compare them. It uses 24 generated numeric
samples in four classes, so it needs no dataset or additional packages. The results say
nothing about emotion recognition.

Run the commands from the main directory of the repository.

```bash
python examples/synthetic/make_inputs.py /tmp/ferrep/inputs

bash scripts/run_bounded.sh ferrep run \
  --manifest /tmp/ferrep/inputs/manifest.json --protocol /tmp/ferrep/inputs/protocol.json \
  --adapter examples/synthetic/custom_method/constant.py:Constant \
  --name constant --output /tmp/ferrep/constant

bash scripts/run_bounded.sh ferrep run \
  --manifest /tmp/ferrep/inputs/manifest.json --protocol /tmp/ferrep/inputs/protocol.json \
  --adapter examples/synthetic/custom_method/centroid.py:Centroid \
  --name centroid --output /tmp/ferrep/centroid --max-epochs 1
```

The last command pauses after one epoch. Resume it with `--resume`:

```bash
bash scripts/run_bounded.sh ferrep run \
  --manifest /tmp/ferrep/inputs/manifest.json --protocol /tmp/ferrep/inputs/protocol.json \
  --adapter examples/synthetic/custom_method/centroid.py:Centroid \
  --name centroid --output /tmp/ferrep/centroid --resume
```

Check the result and compare both methods:

```bash
ferrep audit /tmp/ferrep/centroid/result.json
ferrep compare /tmp/ferrep/constant/result.json /tmp/ferrep/centroid/result.json \
  --output /tmp/ferrep/comparison.json
```

The comparison should have the status `compatible`. It uses only the two result files, not the
code of the methods.
