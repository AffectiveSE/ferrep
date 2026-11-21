"""Diagnostic constant predictor for the synthetic comparison tutorial."""


class Constant:
    api_version = 1

    def __init__(self, *, config, classes, seed):
        self.n = len(classes)

    def train_epoch(self, samples, *, epoch):
        pass

    def predict(self, samples):
        return [dict(id=row['id'], probabilities=[1.] + [0.] * (self.n - 1))
                for row in samples]

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError('Constant predictor has no trainable state')
