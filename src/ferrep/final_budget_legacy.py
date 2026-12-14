"""Reading of final plans v1, used by earlier reference results."""
import math
from .allocation import POLICY, decide, fit_epochs
from .storage import ContractError, keys

FINAL_POLICY = dict(POLICY, schema='ferrep.final-allocation-policy.v1', controller_reserve_seconds=300,
                    accounting='shared_outer_plus_selected_method_outer_plus_final_outer; nested_receipts_not_added')


def check_item(item, ids, states, message):
    seconds = item['seconds']
    if (item['id'] in ids or item['state'] not in states or type(seconds) not in (int, float)
            or not math.isfinite(seconds) or seconds < 0):
        raise ContractError(message)
    ids.add(item['id'])


def outer_cost(ledger, group):
    if ledger['group'] != group or not ledger['sessions']:
        raise ContractError('Missing/wrong outer ledger')
    ids = set()
    total = 0.
    for session in ledger['sessions']:
        check_item(session, ids, ('complete', 'failed', 'interrupted_downtime_charged'),
                   'Invalid/unclosed outer session')
        total += session['seconds']
        stages = 0.
        for stage in session['stages']:
            check_item(stage, ids, ('complete', 'failed'), 'Invalid/unclosed outer stage')
            if stage['state'] == 'complete' and stage['returncode'] != 0:
                raise ContractError('Failed stage claimed complete')
            stages += stage['seconds']
        if stages > session['seconds']:
            raise ContractError('Stages exceed enclosing time')
    if ledger['sessions'][-1]['state'] != 'complete':
        raise ContractError('Last measurement did not complete')
    return total


def decision(inputs, ledgers):
    base = decide(inputs)
    if inputs['planning_seconds'] != 0:
        raise ContractError('Final planning is charged by outer runtime, not a second receipt')
    keys(ledgers, ['shared', 'method'], 'outer measurement ledgers')
    shared = outer_cost(ledgers['shared'], 'shared')
    method = outer_cost(ledgers['method'], inputs['method']['name'])
    nested_preparation = base['preparation_seconds']
    nested_method = base['qualification_seconds'] + base['calibration_seconds']
    if shared < nested_preparation or method < nested_method:
        raise ContractError('Outer ledgers omit nested costs')
    upper = {name: m['epoch_upper_seconds'] for name, m in base['measurements'].items()}
    controller = FINAL_POLICY['controller_reserve_seconds']
    pool = min(POLICY['training_pool_cap_seconds'],
               base['planned_cap_seconds'] - shared - method - base['overhead_reserve_seconds']
               - base['test_reserve_seconds'] - controller)
    epochs = None
    if pool >= base['minimum_training_seconds']:
        epochs = fit_epochs(inputs['datasets'], upper, pool)
    return dict(status='feasible' if epochs else 'infeasible', epochs=epochs,
                shared_preparation_seconds=shared, method_measurement_seconds=method,
                prior_charged_seconds=shared + method, nested_preparation_seconds=nested_preparation,
                nested_method_seconds=nested_method,
                prior_outer_overhead_seconds=shared + method - nested_preparation - nested_method,
                planned_cap_seconds=base['planned_cap_seconds'], training_pool_seconds=pool,
                controller_reserve_seconds=controller, overhead_reserve_seconds=base['overhead_reserve_seconds'],
                test_reserve_seconds=base['test_reserve_seconds'],
                minimum_training_seconds=base['minimum_training_seconds'], measurements=base['measurements'],
                estimated_training_seconds=sum(epochs[n] * upper[n] for n in epochs) if epochs else None)


def audit_plan(value):
    keys(value, ['schema', 'policy', 'inputs', 'outer_ledgers', 'decision'], 'final plan')
    if value['schema'] != 'ferrep.final-plan.v1' or value['policy'] != FINAL_POLICY:
        raise ContractError('Unknown final allocation policy')
    if value['decision'] != decision(value['inputs'], value['outer_ledgers']):
        raise ContractError('Final cost/epoch decision differs')
    return value
