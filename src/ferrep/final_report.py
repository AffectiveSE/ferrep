"""Audit and comparison of final benchmark reports, without running the methods."""
import math
from .contracts import evaluation_identity
from .final_budget import accounting_policy, audit_plan
from .results import audit_value
from .storage import ContractError, digest, keys, read, unseal

SCHEMAS = ('ferrep.final-benchmark.v1', 'ferrep.final-benchmark.v2')
EXECUTION = 'all_training_and_selection_before_any_test'


def final_protocol(plan):
    """Protocols of all datasets with the planned numbers of epochs."""
    inputs = plan['inputs']
    epochs = plan['decision']['epochs']
    datasets = [dict(name=e['name'], protocol=dict(e['protocol'], epochs=epochs[e['name']]))
                for e in inputs['datasets']]
    return dict(schema='ferrep.final-suite-protocol.v1', max_seconds=inputs['maximum'], datasets=datasets,
                execution_policy=EXECUTION, accounting=accounting_policy(plan)['accounting'])


def audit_sessions(sessions):
    seen = set()
    for session in sessions:
        keys(session, ['id', 'started_unix', 'charged_seconds', 'state'], 'final session')
        seconds = session['charged_seconds']
        if (session['id'] in seen or type(seconds) not in (int, float) or not math.isfinite(seconds) or seconds < 0
                or session['state'] not in ('complete', 'failed', 'paused', 'budget_exhausted',
                                            'interrupted_downtime_charged')):
            raise ContractError('Invalid final session')
        seen.add(session['id'])
    return sum(s['charged_seconds'] for s in sessions)


def audit_events(events, names):
    gate = False
    selected = set()
    tested = set()
    for event in events:
        keys(event, ['phase', 'dataset'], 'final event')
        if event['phase'] == 'barrier':
            if gate or event['dataset'] is not None:
                raise ContractError('Invalid barrier event')
            if selected != set(names):
                raise ContractError('Barrier before all selections')
            gate = True
        elif event['phase'] in ('training', 'selection_frozen'):
            if gate or event['dataset'] not in names:
                raise ContractError('Training after test barrier')
            if event['phase'] == 'selection_frozen':
                selected.add(event['dataset'])
        elif event['phase'] == 'test':
            if not gate or event['dataset'] not in names:
                raise ContractError('Test before barrier')
            tested.add(event['dataset'])
        else:
            raise ContractError('Unknown phase event')
    if not gate or tested != set(names):
        raise ContractError('Missing test evidence')


def audit_report(value):
    keys(value, ['schema', 'status', 'job', 'ledger', 'total_charged_seconds', 'results', 'barrier', 'resources'],
         'final report')
    if value['schema'] not in SCHEMAS or value['status'] != 'complete':
        raise ContractError('Incomplete final benchmark')
    job = value['job']
    ledger = value['ledger']
    plan = audit_plan(job['plan'])
    inputs, decision = plan['inputs'], plan['decision']
    keys(job, ['plan', 'protocol', 'execution_id', 'run_id'], 'final job')
    keys(ledger, ['job_id', 'sessions', 'events'], 'final ledger')
    if not isinstance(job['run_id'], str) or not job['run_id']:
        raise ContractError('Missing final run ID')
    if (value['schema'] == 'ferrep.final-benchmark.v2') != (plan['schema'] == 'ferrep.final-plan.v2'):
        raise ContractError('Report/plan versions differ')
    if job['protocol'] != final_protocol(plan):
        raise ContractError('Final suite protocol differs')
    if ledger['job_id'] != digest(job) or not ledger['sessions'] or ledger['sessions'][-1]['state'] != 'complete':
        raise ContractError('Invalid final ledger')
    seconds = audit_sessions(ledger['sessions'])
    if (value['total_charged_seconds'] != decision['prior_charged_seconds'] + seconds
            or value['total_charged_seconds'] >= decision['planned_cap_seconds']):
        raise ContractError('Final cumulative budget mismatch')
    names = [e['name'] for e in inputs['datasets']]
    barrier = value['barrier']
    if ([e['name'] for e in value['results']] != names or [e['name'] for e in barrier['selections']] != names
            or barrier['schema'] != 'ferrep.test-barrier.v1' or barrier['suite_job_id'] != digest(job)):
        raise ContractError('Missing/wrong test barrier or datasets')
    child_seconds = 0.
    for entry, frozen, chosen in zip(value['results'], inputs['datasets'], barrier['selections']):
        result = audit_value(entry['result'])
        if result['protocol'] != dict(frozen['protocol'], epochs=decision['epochs'][entry['name']]):
            raise ContractError('Wrong final recipe')
        if (any(result[k] != inputs[k] for k in ('core', 'environment', 'method'))
                or result['preparation'] != frozen['preparation']):
            raise ContractError('Final result identity changed')
        selection = chosen['selection']
        if (selection['selected'] != result['selected'] or selection['history_sha256'] != digest(result['history'])
                or selection['protocol_id'] != result['protocol_id']):
            raise ContractError('Selection changed after barrier')
        child_seconds += result['cost']['method_charged_seconds']
    if child_seconds > seconds + 1e-6:
        raise ContractError('Final outer ledger omits child time')
    audit_events(ledger['events'], names)
    return value


def audit(path):
    return audit_report(unseal(read(path)))


def summary(value):
    value = audit_report(value)
    plan = value['job']['plan']
    decision = plan['decision']
    cost = dict(shared_preparation_seconds=decision['shared_preparation_seconds'],
                method_measurement_seconds=decision['method_measurement_seconds'],
                planning_seconds=decision.get('planning_seconds', 0.),
                final_seconds=sum(s['charged_seconds'] for s in value['ledger']['sessions']),
                total_seconds=value['total_charged_seconds'], maximum_seconds=value['job']['protocol']['max_seconds'])
    datasets = []
    for entry in value['results']:
        result = unseal(entry['result'])
        datasets.append(dict(name=entry['name'], metrics=result['metrics'], epochs=result['protocol']['epochs'],
                             selected=result['selected']))
    return dict(status='valid', schema=value['schema'], run_id=value['job']['run_id'],
                method=plan['inputs']['method']['name'], cost=cost, datasets=datasets)


def quality_conditions(value):
    return dict(execution_policy=value['job']['protocol']['execution_policy'],
                datasets=[dict(name=e['name'], evaluation=evaluation_identity(unseal(e['result'])['protocol']))
                          for e in value['results']])


def cost_environment(value):
    results = [unseal(e['result']) for e in value['results']]
    return [dict(environment=r['environment'], preparation_environment=r['preparation']['environment'],
                 limits={k: r['resources'][k] for k in ('memory.max', 'memory.high', 'memory.swap.max')})
            for r in results]


def budget_rule(value):
    # Policies v1 and v2 differ only in the schema.
    return {k: v for k, v in value['job']['plan']['policy'].items() if k != 'schema'}


def compare(paths):
    if len(paths) < 2:
        raise ContractError('At least two final results required')
    values = [audit(p) for p in paths]
    if len({v['job']['run_id'] for v in values}) != len(values):
        raise ContractError('Repeated final run')
    base = values[0]
    compatibility = []
    differences = []
    for other in values[1:]:
        quality = quality_conditions(base) == quality_conditions(other)
        same_environment = cost_environment(base) == cost_environment(other)
        same_policy = budget_rule(base) == budget_rule(other)
        cost = quality and same_environment and same_policy
        compatibility.append(dict(left=base['job']['run_id'], right=other['job']['run_id'],
                                  quality='compatible' if quality else 'incompatible',
                                  cost='compatible' if cost else 'incompatible',
                                  same_environment=same_environment, same_allocation_policy=same_policy,
                                  same_evaluation_identity=quality))
        if quality:
            differences.append({a['name']: unseal(b['result'])['metrics']['uar'] - unseal(a['result'])['metrics']['uar']
                                for a, b in zip(base['results'], other['results'])})
        else:
            differences.append(None)
    compatible = all(c['quality'] == 'compatible' for c in compatibility)
    return dict(schema='ferrep.final-comparison.v1', status='compatible' if compatible else 'incompatible',
                compatibility=compatibility, rows=[summary(v) for v in values],
                uar_differences_from_first=differences,
                notes=['Only authoritative outer costs are totalled; child preparation costs are not added again.',
                       'Historical v1 artifacts remain unchanged. Reading them does not qualify execution on a new '
                       'core.',
                       'Point comparisons, not statistical significance or proof against dishonest adapters.'])
