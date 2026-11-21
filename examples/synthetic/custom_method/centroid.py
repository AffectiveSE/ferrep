"""Independent single-file example."""
import copy
import math


class Centroid:
    api_version = 1

    def __init__(self, *, config, classes, seed):
        self.classes = len(classes)
        self.rate = float(config.get('rate', 0.6))
        if not 0 < self.rate <= 1:
            raise ValueError('rate must be in (0, 1]')
        self.state = {'centers': None, 'epochs': 0}

    def train_epoch(self, samples, *, epoch):
        dimension = len(samples[0]['input'])
        centers = []
        for label in range(self.classes):
            group = [s['input'] for s in samples if s['label'] == label]
            centers.append([sum(x[d] for x in group) / len(group) for d in range(dimension)])
        if self.state['centers'] is None:
            self.state['centers'] = [[0.0] * dimension for _ in centers]
        self.state['centers'] = [[old + self.rate * (new - old) for old, new in zip(a, b)]
                                 for a, b in zip(self.state['centers'], centers)]
        self.state['epochs'] = epoch

    def predict(self, samples):
        if self.state['centers'] is None:
            raise ValueError('Model has not been trained')
        result = []
        for sample in samples:
            if set(sample) != {'id', 'input'}:
                raise ValueError('Unexpected label or metadata in prediction API')
            scores = [-sum((x - y) ** 2 for x, y in zip(sample['input'], center))
                      for center in self.state['centers']]
            weights = [math.exp(score - max(scores)) for score in scores]
            result.append(dict(id=sample['id'], probabilities=[w / sum(weights) for w in weights]))
        return result

    def state_dict(self):
        return copy.deepcopy(self.state)

    def load_state_dict(self, state):
        self.state = copy.deepcopy(state)
