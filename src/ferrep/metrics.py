"""Independent classification metrics. Rejections count as errors."""
import math
from fractions import Fraction
from .storage import ContractError, integer, keys


def score(truth, predictions, classes):
    if not isinstance(predictions, list) or len(predictions) != len(truth) or not truth:
        raise ContractError('Exactly one prediction per evaluated sample is required')
    nclasses = len(classes)
    by_id = {}
    for row in predictions:
        keys(row, ['id', 'probabilities'], 'prediction')
        if not isinstance(row['id'], str) or row['id'] in by_id:
            raise ContractError('Duplicate or invalid prediction ID')
        probabilities = row['probabilities']
        if probabilities is not None:
            if (not isinstance(probabilities, list) or len(probabilities) != nclasses
                    or any(type(p) not in (int, float) or not math.isfinite(p) or p < 0 or p > 1 for p in probabilities)
                    or not math.isclose(sum(probabilities), 1.0, rel_tol=0, abs_tol=1e-6)):
                raise ContractError('Invalid class probabilities')
        by_id[row['id']] = probabilities
    if set(by_id) != {r['id'] for r in truth} or len({r['id'] for r in truth}) != len(truth):
        raise ContractError('Prediction IDs differ from evaluation IDs')
    matrix = [[0] * (nclasses + 1) for _ in classes]
    for row in truth:
        integer(row['label'], 0, 'evaluation label')
        if row['label'] >= nclasses:
            raise ContractError('Evaluation label outside class map')
        p = by_id[row['id']]
        predicted = nclasses if p is None else max(range(nclasses), key=p.__getitem__)
        matrix[row['label']][predicted] += 1
    support = [sum(row) for row in matrix]
    if any(n == 0 for n in support):
        raise ContractError('Every class must occur in evaluation set')
    recalls = [Fraction(matrix[i][i], support[i]) for i in range(nclasses)]
    f1 = []
    for i in range(nclasses):
        tp = matrix[i][i]
        fp = sum(matrix[j][i] for j in range(nclasses)) - tp
        fn = support[i] - tp
        f1.append(Fraction(2 * tp, 2 * tp + fp + fn))
    uar = sum(recalls) / nclasses
    rejected = sum(row[-1] for row in matrix)
    return dict(n=len(truth), accuracy=sum(matrix[i][i] for i in range(nclasses)) / len(truth),
                uar=float(uar), uar_fraction=str(uar), macro_f1=float(sum(f1) / nclasses),
                confusion=matrix, confusion_columns=classes + ['rejected'], support=support,
                recall=[float(r) for r in recalls], rejected=rejected, coverage=1 - rejected / len(truth))
