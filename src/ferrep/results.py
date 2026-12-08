"""Reference auditing and comparison require only JSON."""
from fractions import Fraction
from .contracts import evaluation_identity, recipe_identity, validate_protocol
from .metrics import score
from .prepared_inputs import validate_proof
from .storage import ContractError, digest, keys, read, unseal


def audit_result(path):
    return audit_value(read(path))


def audit_value(sealed):
    value = unseal(sealed)
    separated = value.get('schema') == 'ferrep.result.v3'
    prepared = separated or value.get('schema') == 'ferrep.result.v2'
    fields = ['schema', 'status', 'kind', 'run_id', 'protocol_id', 'protocol',
              'method_id', 'method', 'core', 'environment', 'resources', 'cost',
              'selected', 'history', 'test', 'predictions', 'metrics']
    if prepared:
        fields += ['preparation']
    if separated:
        fields += ['evaluation_id', 'recipe', 'recipe_id']
    keys(value, fields, 'result')
    if (value['schema'] not in ('ferrep.result.v1', 'ferrep.result.v2', 'ferrep.result.v3')
            or value['status'] != 'complete' or value['kind'] != ('prepared_frames' if prepared else 'synthetic')):
        raise ContractError('Expected completed supported result')
    p = validate_protocol(value['protocol'])
    if (prepared != (p['schema'] in ('ferrep.protocol.v2', 'ferrep.protocol.v3'))
            or separated != (p['schema'] == 'ferrep.protocol.v3')):
        raise ContractError('Result/protocol type mismatch')
    if separated and (value['evaluation_id'] != digest(evaluation_identity(p))
                      or value['recipe'] != recipe_identity(p, value['method'])
                      or value['recipe_id'] != digest(value['recipe'])):
        raise ContractError('Evaluation/recipe identity mismatch')
    if prepared:
        proof = validate_proof(value['preparation'])
        if any(proof[k] != p['preparation'][k] for k in ('cache_id', 'plan_id', 'source_data_id')):
            raise ContractError('Result preparation identity mismatch')
        if value['method']['api_version'] not in (2, 3):
            raise ContractError('Wrong prepared adapter API')
    if value['protocol_id'] != digest(p) or value['method_id'] != digest(value['method']):
        raise ContractError('Result identity mismatch')
    if not isinstance(value['test'], list) or not value['test']:
        raise ContractError('Missing test manifest')
    for row in value['test']:
        keys(row, ['id', 'label', 'group', 'content_sha256'] + (['preparation_status'] if prepared else []),
             'evaluation sample')
        if prepared:
            if row['preparation_status'] not in ('prepared', 'rejected'):
                raise ContractError('Invalid preparation status')
            if p['preparation']['group_semantics'] == 'actor_movie_unknown' and row['group'] is not None:
                raise ContractError('Unknown actor/movie identity must stay null')
    if value['test'] != sorted(value['test'], key=lambda r: r['id']) or digest(value['test']) != p['test_set_id']:
        raise ContractError('Test manifest mismatch')
    metrics = score(value['test'], value['predictions'], p['classes'])
    if metrics != value['metrics']:
        raise ContractError('Reported metrics differ from predictions')
    if prepared:
        predictions = {r['id']: r['probabilities'] for r in value['predictions']}
        if any(predictions[r['id']] is not None for r in value['test'] if r['preparation_status'] == 'rejected'):
            raise ContractError('Preparation rejection was replaced by a model prediction')
    history = value['history']
    if p['mode'] == 'train_eval':
        if [r['epoch'] for r in history] != list(range(1, p['epochs'] + 1)):
            raise ContractError('Incomplete training history')
        best = max(history, key=lambda r: Fraction(r['validation']['uar_fraction']))
        expected = dict(epoch=best['epoch'], uar_fraction=best['validation']['uar_fraction'])
        if value['selected'] != expected:
            raise ContractError('Selection does not match validation history')
    elif history or value['selected'] is not None:
        raise ContractError('Inference-only result contains training selection')
    cost = value['cost']
    fields = ['scope', 'charged_seconds', 'sessions', 'report_allowance_per_session_seconds']
    keys(cost, fields + (['preparation_charged_seconds', 'method_charged_seconds', 'cache_verification']
                         if prepared else []), 'cost')
    if (cost['scope'] != p['cost_scope'] or cost['report_allowance_per_session_seconds'] != 1.0
            or not cost['sessions']):
        raise ContractError('Cost accounting mismatch')
    for session in cost['sessions']:
        number = session.get('charged_seconds')
        if type(number) not in (int, float) or not 0 <= number <= p['max_seconds']:
            raise ContractError('Invalid or unclosed cost session')
    total = sum(s['charged_seconds'] for s in cost['sessions'])
    if prepared:
        if cost['method_charged_seconds'] != total or cost['preparation_charged_seconds'] != proof['charged_seconds']:
            raise ContractError('Preparation or method charge mismatch')
        if cost['cache_verification'] != 'all_index_and_image_hashes_before_and_after_execution':
            raise ContractError('Missing cache verification policy')
        total += proof['charged_seconds']
    if total != cost['charged_seconds'] or not 0 <= total < p['max_seconds']:
        raise ContractError('Total cost inconsistent or exceeds budget')
    return value


def compare(paths):
    if len(paths) < 2:
        raise ContractError('Comparison requires at least two results')
    results = [audit_result(path) for path in paths]
    if len({r['run_id'] for r in results}) != len(results):
        raise ContractError('The same run was supplied twice')
    base = results[0]
    compatibility = []
    for other in results[1:]:
        left, right = evaluation_identity(base['protocol']), evaluation_identity(other['protocol'])
        differences = [k for k in sorted(set(left) | set(right)) if left.get(k) != right.get(k)]
        hardware_equal = base['environment'] == other['environment']
        preparation_equal = (base.get('preparation', {}).get('environment')
                             == other.get('preparation', {}).get('environment'))
        limits = ('memory.max', 'memory.high', 'memory.swap.max')
        limits_equal = all(base['resources'][k] == other['resources'][k] for k in limits)
        cost_equal = not differences and hardware_equal and limits_equal and preparation_equal
        compatibility.append(dict(left=base['run_id'], right=other['run_id'],
                                  quality='compatible' if not differences else 'incompatible',
                                  cost='compatible' if cost_equal else 'incompatible',
                                  protocol_differences=differences, same_environment=hardware_equal,
                                  same_resource_limits=limits_equal,
                                  same_preparation_environment=preparation_equal))
    quality_ok = all(row['quality'] == 'compatible' for row in compatibility)
    return dict(schema='ferrep.comparison.v1', status='compatible' if quality_ok else 'incompatible',
                compatibility=compatibility, rows=[dict(method=r['method']['name'], run_id=r['run_id'],
                                                        protocol_id=r['protocol_id'], method_id=r['method_id'],
                                                        metrics=r['metrics'],
                                                        charged_seconds=r['cost']['charged_seconds'], epochs=r['protocol']['epochs'],
                                                        evaluation_id=r.get('evaluation_id'),
                                                        recipe_id=r.get('recipe_id')) for r in results],
                uar_differences_from_first=[r['metrics']['uar'] - base['metrics']['uar'] for r in
                                            results[1:]] if quality_ok else None,
                notes=['Respect the declared protocol purpose; synthetic and diagnostic results '
                       'are not scientific FER method benchmarks.',
                       'Checksums detect inconsistent artifacts; they do not authenticate their author.',
                       'Compatibility describes recorded settings, not proof against training/test leakage by a dishonest adapter.',
                       'Point comparisons only; paired statistical inference is not implemented.'])
