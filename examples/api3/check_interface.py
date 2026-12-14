"""Check training, saving and resuming of the example adapter on two small images."""
import argparse
import json
import tempfile
from pathlib import Path
from PIL import Image
from ferrep.adapter import load, predict
from ferrep.binary_state import save, load as restore
from ferrep.calibration import validate_workload
from ferrep.resources import require_profile
from ferrep.storage import file_hash


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require_profile(None)
    if args.output.exists():
        raise ValueError('Choose a new diagnostic output file')
    with tempfile.TemporaryDirectory(prefix='ferrep-api3-') as folder:
        root = Path(folder)
        rows = []
        for label, color in enumerate(((220, 30, 50), (25, 210, 45))):
            Image.new('RGB', (16, 16), color).save(root / f'{label}.jpg')
            index = dict(frames=[dict(status='ok', source_ordinal=1,
                                      output=dict(path=f'{label}.jpg'))])
            path = root / f'{label}.json'
            path.write_text(json.dumps(index))
            rows.append(dict(id=f'training-{label}', label=label, input=dict(
                kind='ordered-rgb-frames-v1', cache_root=str(root), index_path=str(path),
                index_sha256=file_hash(path), frames=1)))

        def model():
            return load(Path(__file__).with_name('linear_rgb.py'), 'LinearRGB',
                        config={}, classes=['red', 'green'], seed=41,
                        mode='train_eval', api_version=3, assets={})
        first = model()
        initial = first.state_fingerprint()
        workload = validate_workload(first.train_epoch(rows, epoch=1), len(rows))
        if first.state_fingerprint() == initial:
            raise AssertionError('Training did not change model')
        checkpoint = save(first, root)
        first.train_epoch(rows, epoch=2)
        expected = first.state_fingerprint()
        predictions = predict(first, rows)
        resumed = model()
        restore(resumed, root, checkpoint)
        resumed.train_epoch(rows, epoch=2)
        if resumed.state_fingerprint() != expected or predict(resumed, rows) != predictions:
            raise AssertionError('Resume changed state or predictions')
        value = dict(status='PASS', purpose='api3_interface_diagnostic',
                     exact_epoch_resume=True, state_changed=True,
                     prediction_state_unchanged=True, workload=workload, state_sha256=expected,
                     quality_metrics_computed=False, test_data_used=False, validation_data_used=False,
                     final_planner_qualification_receipt=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('x') as stream:
        json.dump(value, stream, indent=2)
        stream.write('\n')
    print(json.dumps(value, indent=2))


if __name__ == '__main__':
    main()
