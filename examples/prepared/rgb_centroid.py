"""Example adapter for prepared images: mean RGB and the nearest class centroid.

Requires Pillow. It is not an emotion recognition method.
"""
import copy
import json
from pathlib import Path
from PIL import Image, ImageStat


class RGBCentroid:
    api_version = 2

    def __init__(self, *, config, classes, seed):
        if config:
            raise ValueError('This diagnostic example has no configurable parameters')
        self.n = len(classes)
        self.centroids = None

    @staticmethod
    def features(descriptor):
        if descriptor['kind'] != 'ordered-rgb-frames-v1':
            raise ValueError('Expected ordered frame input')
        index = json.loads(Path(descriptor['index_path']).read_text())
        total = [0., 0., 0.]
        count = 0
        for frame in index['frames']:
            if frame['status'] != 'ok':
                continue
            with Image.open(Path(descriptor['cache_root']) / frame['output']['path']) as image:
                if image.mode != 'RGB':
                    raise ValueError('Expected RGB image')
                means = ImageStat.Stat(image).mean
            total = [a + b / 255. for a, b in zip(total, means)]
            count += 1
        if count != descriptor['frames'] or not count:
            raise ValueError('Frame count mismatch')
        return [v / count for v in total]

    def train_epoch(self, samples, *, epoch):
        totals = [[0., 0., 0.] for _ in range(self.n)]
        counts = [0] * self.n
        for sample in samples:
            label = sample['label']
            totals[label] = [a + b for a, b in zip(totals[label], self.features(sample['input']))]
            counts[label] += 1
        if not all(counts):
            raise ValueError('Diagnostic centroid requires usable training clips for every class')
        self.centroids = [[v / count for v in row] for row, count in zip(totals, counts)]

    def predict(self, samples):
        if self.centroids is None:
            raise ValueError('Train this diagnostic model before prediction')
        results = []
        for sample in samples:
            feature = self.features(sample['input'])
            distances = [sum((a - b) ** 2 for a, b in zip(feature, row)) for row in self.centroids]
            label = min(range(self.n), key=distances.__getitem__)
            results.append(dict(id=sample['id'], probabilities=[float(i == label) for i in range(self.n)]))
        return results

    def state_dict(self):
        return dict(centroids=copy.deepcopy(self.centroids))

    def load_state_dict(self, state):
        self.centroids = copy.deepcopy(state['centroids'])
