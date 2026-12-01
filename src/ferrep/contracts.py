"""Executable contracts for datasets and evaluation protocols."""
import math
from .media import sha256_string, validate_video_manifest, video_manifest_identity
from .sequences import sequence_identity, validate_sequences
from .storage import ContractError, digest, integer, keys

EVALUATOR = 'ferrep.single-label.v1'
PREPARATION_KEYS = ('cache_id', 'plan_id', 'source_data_id', 'group_semantics')


def validate_manifest(value):
    if isinstance(value, dict) and value.get('schema') == 'ferrep.dataset.v4':
        from .prepared_inputs import validate_prepared
        return validate_prepared(value)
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
    if manifest['input_kind'] == 'prepared-rgb-frames-v1':
        return [dict(id=r['id'], label=r['label'], group=r['group'], content_sha256=r['input']['content_sha256'],
                     preparation_status=r['input']['status'])
                for r in manifest['samples'] if r['split'] == 'test']
    if manifest['input_kind'] == 'aligned-jpeg-zip-v1':
        raise ContractError('Sequence content/group qualification required before model evaluation')
    video = manifest['input_kind'] == 'video-file-v1'
    return [dict(id=r['id'], label=r['label'], group=r['group'],
                 content_sha256=r['input']['sha256'] if video else digest(r['input']))
            for r in manifest['samples'] if r['split'] == 'test']


def validate_protocol(value):
    prepared = isinstance(value, dict) and value.get('schema') == 'ferrep.protocol.v2'
    fields = ['schema', 'data_id', 'test_set_id', 'classes', 'mode', 'seed',
              'epochs', 'max_seconds', 'selection', 'evaluator', 'cost_scope']
    keys(value, fields + (['preparation', 'purpose'] if prepared else []), 'protocol')
    if value['schema'] not in ('ferrep.protocol.v1', 'ferrep.protocol.v2') or value['evaluator'] != EVALUATOR:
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
    scope = 'recorded_source_preparation_plus_method_execution' if prepared else 'local_synthetic_inputs_to_result'
    if value['cost_scope'] != scope:
        raise ContractError('Unsupported cost scope')
    if prepared:
        keys(value['preparation'], PREPARATION_KEYS, 'protocol preparation')
        for key in ('cache_id', 'plan_id', 'source_data_id'):
            sha256_string(value['preparation'][key])
        if value['preparation']['group_semantics'] not in ('known_subject', 'actor_movie_unknown'):
            raise ContractError('Unsupported grouping semantics')
        if value['purpose'] not in ('diagnostic', 'benchmark'):
            raise ContractError('Declare run purpose')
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
    if manifest['input_kind'] not in ('synthetic-vector-v1', 'prepared-rgb-frames-v1'):
        raise ContractError('Use a verified prepared cache for model execution; raw media is not a model input')
    validate_protocol(protocol)
    prepared = manifest['input_kind'] == 'prepared-rgb-frames-v1'
    if prepared != (protocol['schema'] == 'ferrep.protocol.v2'):
        raise ContractError('Input/protocol version mismatch')
    if prepared and protocol['preparation'] != {k: manifest[k] for k in PREPARATION_KEYS}:
        raise ContractError('Protocol preparation mismatch')
    if (protocol['data_id'] != digest(manifest)
            or protocol['test_set_id'] != digest(evaluation_rows(manifest))
            or protocol['classes'] != manifest['classes']):
        raise ContractError('Protocol does not match dataset content, splits or classes')
    return manifest


def make_protocol(manifest, *, mode='train_eval', seed=41, epochs=3, max_seconds=60, purpose='diagnostic'):
    manifest = validate_manifest(manifest)
    if manifest['input_kind'] == 'prepared-rgb-frames-v1':
        return validate_protocol(dict(schema='ferrep.protocol.v2', data_id=digest(manifest),
                                      test_set_id=digest(evaluation_rows(manifest)), classes=manifest['classes'],
                                      mode=mode, seed=seed, epochs=epochs, max_seconds=max_seconds,
                                      selection='max_validation_uar_first_tie', evaluator=EVALUATOR,
                                      cost_scope='recorded_source_preparation_plus_method_execution', purpose=purpose,
                                      preparation={k: manifest[k] for k in PREPARATION_KEYS}))
    if manifest['input_kind'] != 'synthetic-vector-v1':
        raise ContractError('Raw video needs a preparation/execution protocol; synthetic cost scope cannot be reused')
    return validate_protocol(dict(schema='ferrep.protocol.v1', data_id=digest(manifest),
                                  test_set_id=digest(evaluation_rows(manifest)), classes=manifest['classes'], mode=mode,
                                  seed=seed, epochs=epochs, max_seconds=max_seconds,
                                  selection='max_validation_uar_first_tie', evaluator=EVALUATOR,
                                  cost_scope='local_synthetic_inputs_to_result'))
