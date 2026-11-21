"""Reference auditing and comparison require only JSON."""
from fractions import Fraction
from .contracts import validate_protocol
from .metrics import score
from .storage import ContractError, digest, keys, read, unseal


def audit_result(path):
    return audit_value(read(path))


def audit_value(sealed):
    value = unseal(sealed)
    keys(value, ['schema', 'status', 'kind', 'run_id', 'protocol_id', 'protocol',
                 'method_id', 'method', 'core', 'environment', 'resources', 'cost',
                 'selected', 'history', 'test', 'predictions', 'metrics'], 'result')
    if value['schema'] != 'ferrep.result.v1' or value['status'] != 'complete' or value['kind'] != 'synthetic':
        raise ContractError('Expected completed supported result')
    p = validate_protocol(value['protocol'])
    if value['protocol_id'] != digest(p) or value['method_id'] != digest(value['method']):
        raise ContractError('Result identity mismatch')
    if not isinstance(value['test'], list) or not value['test']:
        raise ContractError('Missing test manifest')
    for row in value['test']:
        keys(row, ['id', 'label', 'group', 'content_sha256'], 'evaluation sample')
    if value['test'] != sorted(value['test'], key=lambda r: r['id']) or digest(value['test']) != p['test_set_id']:
        raise ContractError('Test manifest mismatch')
    metrics = score(value['test'], value['predictions'], p['classes'])
    if metrics != value['metrics']:
        raise ContractError('Reported metrics differ from predictions')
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
    keys(cost, ['scope', 'charged_seconds', 'sessions', 'report_allowance_per_session_seconds'], 'cost')
    if (cost['scope'] != p['cost_scope'] or cost['report_allowance_per_session_seconds'] != 1.0
            or not cost['sessions']):
        raise ContractError('Cost accounting mismatch')
    for session in cost['sessions']:
        number = session.get('charged_seconds')
        if type(number) not in (int, float) or not 0 <= number <= p['max_seconds']:
            raise ContractError('Invalid or unclosed cost session')
    total = sum(s['charged_seconds'] for s in cost['sessions'])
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
        left, right = base['protocol'], other['protocol']
        differences = [k for k in sorted(left) if left[k] != right[k]]
        hardware_equal = base['environment'] == other['environment']
        limits = ('memory.max', 'memory.high', 'memory.swap.max')
        limits_equal = all(base['resources'][k] == other['resources'][k] for k in limits)
        compatibility.append(dict(left=base['run_id'], right=other['run_id'],
                                  quality='compatible' if not differences else 'incompatible',
                                  cost='compatible' if not differences and hardware_equal and limits_equal else 'incompatible',
                                  protocol_differences=differences, same_environment=hardware_equal,
                                  same_resource_limits=limits_equal))
    quality_ok = all(row['quality'] == 'compatible' for row in compatibility)
    return dict(schema='ferrep.comparison.v1', status='compatible' if quality_ok else 'incompatible',
                compatibility=compatibility, rows=[dict(method=r['method']['name'], run_id=r['run_id'],
                                                        protocol_id=r['protocol_id'], method_id=r['method_id'],
                                                        metrics=r['metrics'],
                                                        charged_seconds=r['cost']['charged_seconds']) for r in results],
                uar_differences_from_first=[r['metrics']['uar'] - base['metrics']['uar'] for r in
                                            results[1:]] if quality_ok else None,
                notes=['Synthetic results are not scientific FER method benchmarks.',
                       'Checksums detect inconsistent artifacts; they do not authenticate their author.',
                       'Compatibility describes recorded settings, not proof against training/test leakage by a dishonest adapter.',
                       'Point comparisons only; paired statistical inference is not implemented.'])
