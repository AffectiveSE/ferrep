"""Create tiny synthetic data and a bound protocol."""
import argparse
from pathlib import Path
from ferrep.contracts import make_protocol, validate_manifest
from ferrep.storage import write


def make_dataset():
    rows = []
    for split_index, split in enumerate(('train', 'validation', 'test')):
        for label in range(4):
            for sample in range(2):
                vector = [0.0] * 4
                vector[label] = 5.0 + split_index * 0.2 + sample * 0.05
                rows.append(dict(id=f'{split}-{label}-{sample}', split=split, label=label,
                                 group=f'{split}-person-{sample}', input=vector))
    return validate_manifest(dict(schema='ferrep.dataset.v1', name='synthetic-four-classes',
                                  input_kind='synthetic-vector-v1',
                                  classes=['class-a', 'class-b', 'class-c', 'class-d'], samples=rows))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    data = make_dataset()
    write(args.output / 'manifest.json', data)
    write(args.output / 'protocol.json', make_protocol(data))
