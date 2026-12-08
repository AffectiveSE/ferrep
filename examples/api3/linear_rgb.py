"""Example API 3 adapter: a linear classifier on the mean RGB of the images.

Requires NumPy and Pillow. It is not an emotion recognition method.
"""
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageStat


class LinearRGB:
    api_version = 3

    def __init__(self, *, config, classes, seed, assets):
        if assets or set(config) - {'learning_rate'}:
            raise ValueError('This example accepts only learning_rate and no assets')
        self.rate = float(config.get('learning_rate', 0.1))
        if not np.isfinite(self.rate) or self.rate <= 0 or len(classes) < 2:
            raise ValueError('Positive finite learning rate and at least two classes required')
        self.classes = list(classes)
        self.weights = np.zeros((len(classes), 4), dtype=np.float32)
        self.epochs = 0
        self.updates = 0

    @staticmethod
    def feature(descriptor):
        if descriptor['kind'] != 'ordered-rgb-frames-v1':
            raise ValueError('Expected ordered RGB frame descriptor')
        path = Path(descriptor['index_path'])
        raw = path.read_bytes()
        if hashlib.sha256(raw).hexdigest() != descriptor['index_sha256']:
            raise ValueError('Index byte hash differs')
        index = json.loads(raw)
        total = np.zeros(3, dtype=np.float32)
        count = 0
        for frame in index['frames']:
            if frame['status'] != 'ok':
                continue
            with Image.open(Path(descriptor['cache_root']) / frame['output']['path']) as image:
                if image.mode != 'RGB':
                    raise ValueError('Expected RGB image')
                total += np.asarray(ImageStat.Stat(image).mean, dtype=np.float32) / np.float32(255)
            count += 1
        if not count or count != descriptor['frames']:
            raise ValueError('Usable frame count differs')
        return np.concatenate((total / np.float32(count), np.ones(1, dtype=np.float32)))

    def probabilities(self, x):
        scores = self.weights @ x
        exp = np.exp(scores - scores.max())
        return exp / exp.sum()

    def train_epoch(self, samples, *, epoch):
        if epoch != self.epochs + 1 or not samples:
            raise ValueError('Expected a nonempty next complete epoch')
        for row in samples:
            x = self.feature(row['input'])
            gradient = self.probabilities(x)
            gradient[row['label']] -= np.float32(1)
            self.weights -= np.float32(self.rate) * gradient[:, None] * x[None, :]
            self.updates += 1
        self.epochs = epoch
        return dict(schema='ferrep.workload.v1', optimizer_updates=len(samples), input_presentations=len(samples),
                    sample_unit='clip', unique_training_clips=len({r['id'] for r in samples}),
                    dropped_presentations=0, microbatch=1, accumulation=1, precision='FP32',
                    sampler_complete=True)

    def predict(self, samples):
        result = []
        for row in samples:
            if set(row) != {'id', 'input'}:
                raise ValueError('Prediction must not receive labels or groups')
            result.append(dict(id=row['id'], probabilities=self.probabilities(self.feature(row['input'])).tolist()))
        return result

    def state_bytes(self):
        return json.dumps(dict(classes=self.classes, learning_rate=self.rate,
                               weights=self.weights.tolist(), epochs=self.epochs,
                               updates=self.updates), sort_keys=True,
                          separators=(',', ':'), allow_nan=False).encode()

    def state_fingerprint(self):
        return hashlib.sha256(self.state_bytes()).hexdigest()

    def save_state(self, path):
        Path(path).write_bytes(self.state_bytes())

    def load_state(self, path):
        value = json.loads(Path(path).read_bytes())
        weights = np.asarray(value['weights'], dtype=np.float32)
        if (value['classes'] != self.classes or value['learning_rate'] != self.rate
                or weights.shape != self.weights.shape or not np.isfinite(weights).all()):
            raise ValueError('Checkpoint differs from configured model')
        self.weights = weights
        self.epochs = value['epochs']
        self.updates = value['updates']
