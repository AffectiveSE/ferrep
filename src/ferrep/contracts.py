"""Executable contracts for datasets and evaluation protocols."""
import math
from .media import validate_video_manifest, video_manifest_identity
from .sequences import sequence_identity, validate_sequences
from .storage import ContractError, digest, integer, keys

EVALUATOR = 'ferrep.single-label.v1'


def validate_manifest(value):
    if isinstance(value, dict) and value.get('schema') == 'ferrep.dataset.v2':
        return validate_video_manifest(value)
    if isinstance(value, dict) and value.get('schema') == 'ferrep.dataset.v3':
        return validate_sequences(value)
    keys(value, ['schema', 'name', 'input_kind', 'classes', 'samples'], 'manifest')
    if value['schema'] != 'ferrep.dataset.v1' or value['input_kind'] != 'synthetic-vector-v1':
        raise ContractError('MVP supports ferrep.dataset.v1 / synthetic-vector-v1 only')
    if not isinstance(value['name'], str) or not value['name']:
        raise ContractError('Dataset name required')
    classes = value['classes']
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(c, str) or not c for c in classes)
            or len(set(classes)) != len(classes)):
        raise ContractError('Expected at least two unique named classes')
    if not isinstance(value['samples'], list) or not value['samples']:
        raise ContractError('Empty manifest')
    ids, groups, contents, dimensions = set(), {}, {}, set()
    support = {s: set() for s in ('train', 'validation', 'test')}
    for row in value['samples']:
        keys(row, ['id', 'split', 'label', 'group', 'input'], 'sample')
        if not isinstance(row['id'], str) or not row['id'] or row['id'] in ids:
            raise ContractError('Missing or duplicate sample ID')
        ids.add(row['id'])
        if row['split'] not in support:
            raise ContractError('Unknown split')
        integer(row['label'], 0, 'label')
        if row['label'] >= len(classes):
            raise ContractError('Label outside class map')
        support[row['split']].add(row['label'])
        if not isinstance(row['group'], str) or not row['group']:
            raise ContractError('Synthetic demonstration requires explicit group IDs')
        data = row['input']
        if (not isinstance(data, list) or not data
                or any(type(x) not in (int, float) or not math.isfinite(x) for x in data)):
            raise ContractError('Synthetic input must be a nonempty finite vector')
        dimensions.add(len(data))
        for table, token in ((groups, row['group']), (contents, digest(data))):
            previous = table.setdefault(token, row['split'])
            if previous != row['split']:
                raise ContractError('Group or identical content crosses splits')
    if len(dimensions) != 1:
        raise ContractError('Inconsistent vector dimensions')
    if any(v != set(range(len(classes))) for v in support.values()):
        raise ContractError('MVP requires every class in each split')
    return dict(value, samples=sorted(value['samples'], key=lambda r: r['id']))


def dataset_id(manifest):
    manifest = validate_manifest(manifest)
    if manifest['schema'] == 'ferrep.dataset.v2':
        return digest(video_manifest_identity(manifest))
    if manifest['schema'] == 'ferrep.dataset.v3':
        return digest(sequence_identity(manifest))
    return digest(manifest)


def evaluation_rows(manifest):
    if manifest['input_kind'] == 'aligned-jpeg-zip-v1':
        raise ContractError('Sequence content/group qualification required before model evaluation')
    video = manifest['input_kind'] == 'video-file-v1'
    return [dict(id=r['id'], label=r['label'], group=r['group'],
                 content_sha256=r['input']['sha256'] if video else digest(r['input']))
            for r in manifest['samples'] if r['split'] == 'test']


def validate_protocol(value):
    keys(value, ['schema', 'data_id', 'test_set_id', 'classes', 'mode', 'seed',
                 'epochs', 'max_seconds', 'selection', 'evaluator', 'cost_scope'], 'protocol')
    if value['schema'] != 'ferrep.protocol.v1' or value['evaluator'] != EVALUATOR:
        raise ContractError('Unsupported protocol/evaluator version')
    if value['mode'] not in ('train_eval', 'inference_only'):
        raise ContractError('Unsupported evaluation mode')
    integer(value['epochs'], 0, 'epochs')
    integer(value['seed'], 0, 'seed')
    integer(value['max_seconds'], 1, 'max_seconds')
    if (value['mode'] == 'train_eval') != (value['epochs'] > 0):
        raise ContractError('train_eval requires epochs > 0; inference_only requires zero')
    if value['selection'] != 'max_validation_uar_first_tie':
        raise ContractError('Unsupported selection rule')
    if value['cost_scope'] != 'local_synthetic_inputs_to_result':
        raise ContractError('Unsupported cost scope')
    classes = value['classes']
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(c, str) or not c for c in classes)
            or len(set(classes)) != len(classes)):
        raise ContractError('Invalid class map')
    for field in ('data_id', 'test_set_id'):
        token = value[field]
        if not isinstance(token, str) or len(token) != 64 or any(c not in '0123456789abcdef' for c in token):
            raise ContractError('Invalid digest: ' + field)
    return value


def bind(manifest, protocol):
    manifest = validate_manifest(manifest)
    if manifest['input_kind'] != 'synthetic-vector-v1':
        raise ContractError('Use a verified prepared cache for model execution; raw media is not a model input')
    validate_protocol(protocol)
    if (protocol['data_id'] != digest(manifest)
            or protocol['test_set_id'] != digest(evaluation_rows(manifest))
            or protocol['classes'] != manifest['classes']):
        raise ContractError('Protocol does not match dataset content, splits or classes')
    return manifest


def make_protocol(manifest, *, mode='train_eval', seed=41, epochs=3, max_seconds=60):
    manifest = validate_manifest(manifest)
    if manifest['input_kind'] != 'synthetic-vector-v1':
        raise ContractError('Raw video needs a preparation/execution protocol; synthetic cost scope cannot be reused')
    return validate_protocol(dict(schema='ferrep.protocol.v1', data_id=digest(manifest),
                                  test_set_id=digest(evaluation_rows(manifest)), classes=manifest['classes'], mode=mode,
                                  seed=seed, epochs=epochs, max_seconds=max_seconds,
                                  selection='max_validation_uar_first_tie', evaluator=EVALUATOR,
                                  cost_scope='local_synthetic_inputs_to_result'))
