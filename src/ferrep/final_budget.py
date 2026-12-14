"""Plan of the final benchmark: numbers of epochs which fit after the measured costs."""
import copy
import re
import time
from pathlib import Path
from .allocation import allocation_inputs, decide
from .final_budget_legacy import (FINAL_POLICY as LEGACY_POLICY, audit_plan as audit_legacy_plan,
                                  decision as legacy_decision)
from .preparation import finite_seconds
from .prior_cost import audit as audit_cost, bindings, total as cost_total
from .resources import require_profile
from .storage import ContractError, digest, keys, read, seal, unseal, write
from .suite import load_spec

FINAL_POLICY = dict(LEGACY_POLICY, schema='ferrep.final-allocation-policy.v2')


def accounting_policy(plan):
    return LEGACY_POLICY if plan['schema'] == 'ferrep.final-plan.v1' else FINAL_POLICY


def validate_costs(inputs, ledgers):
    keys(ledgers, ['shared', 'method'], 'enclosing costs')
    for value in ledgers.values():
        audit_cost(value)
        if value['sessions'][-1]['state'] != 'complete':
            raise ContractError('Last enclosing stage must complete')
    shared, method = ledgers['shared'], ledgers['method']
    if (shared['purpose'] != 'shared_preparation' or method['purpose'] != 'method_measurement'
            or method['group'] != inputs['method']['name']):
        raise ContractError('Enclosing cost scope differs')
    if shared['prior_costs'] or method['prior_costs'] != [dict(id=digest(shared), seconds=cost_total(shared))]:
        raise ContractError('Method cost must reference the exact shared enclosing cost')
    sessions = [s['id'] for ledger in ledgers.values() for s in ledger['sessions']]
    if len(set(sessions)) != len(sessions):
        raise ContractError('Overlapping enclosing sessions')
    preparations = {('preparation', digest(e['preparation'])) for e in inputs['datasets']}
    measurements = {('check', digest(c)) for c in inputs['checks']}
    measurements |= {('calibration', digest(c)) for c in inputs['calibrations']}
    if not preparations <= bindings(shared) or not measurements <= bindings(method):
        raise ContractError('Enclosing cost does not bind all nested evidence')


def decision(inputs, ledgers):
    if inputs['method'].get('api_version') not in (2, 3):
        raise ContractError('Final execution requires a prepared-input adapter API 2 or 3')
    validate_costs(inputs, ledgers)
    base_inputs = dict(copy.deepcopy(inputs), planning_seconds=0.)
    base = decide(base_inputs)
    if (cost_total(ledgers['shared']) < base['preparation_seconds']
            or cost_total(ledgers['method']) < base['qualification_seconds'] + base['calibration_seconds']):
        raise ContractError('Enclosing measurements omit nested costs; planning cannot cover them')
    finite_seconds(inputs['planning_seconds'])
    # The same calculation as in v1 plans. The planning is an additional session.
    converted = {}
    for name, ledger in ledgers.items():
        sessions = [dict(id=s['id'], seconds=s['seconds'], stages=[],
                         state='failed' if s['state'] == 'budget_exhausted' else s['state'])
                    for s in ledger['sessions']]
        converted[name] = dict(group=ledger['group'], sessions=sessions)
    converted['method']['sessions'].append(dict(id='final-planning', seconds=inputs['planning_seconds'],
                                                state='complete', stages=[]))
    result = legacy_decision(base_inputs, converted)
    result['method_measurement_seconds'] = cost_total(ledgers['method'])
    result['planning_seconds'] = inputs['planning_seconds']
    return result


def audit_plan(value):
    if value.get('schema') == 'ferrep.final-plan.v1':
        return audit_legacy_plan(value)
    keys(value, ['schema', 'policy', 'inputs', 'outer_ledgers', 'decision'], 'final plan')
    if value['schema'] != 'ferrep.final-plan.v2' or value['policy'] != FINAL_POLICY:
        raise ContractError('Unknown public final allocation policy')
    names = [e['name'] for e in value['inputs']['datasets']]
    if any(not isinstance(name, str) or not re.fullmatch('[A-Za-z0-9_-]+', name) for name in names):
        raise ContractError('Filesystem-safe dataset names required')
    if len(set(names)) != len(names):
        raise ContractError('Repeated dataset')
    if value['decision'] != decision(value['inputs'], value['outer_ledgers']):
        raise ContractError('Final allocation calculation differs')
    return value


def create(*, spec_path, bounds_path, check_paths, calibration_paths, shared_cost_path, method_cost_path, output,
           resource_profile=None):
    started = time.monotonic()
    require_profile(resource_profile)
    maximum, entries = load_spec(spec_path)
    if any(Path(output).resolve().is_relative_to(e['cache']) for e in entries):
        raise ContractError('Final plan must be outside read-only caches')
    inputs = allocation_inputs(maximum, entries, bounds_path, calibration_paths, check_paths, resource_profile)
    ledgers = dict(shared=unseal(read(shared_cost_path)), method=unseal(read(method_cost_path)))
    decision(inputs, ledgers)  # The time of this calculation is charged too.
    inputs['planning_seconds'] = time.monotonic() - started + 10.
    value = dict(schema='ferrep.final-plan.v2', policy=FINAL_POLICY, inputs=inputs, outer_ledgers=ledgers,
                 decision=decision(inputs, ledgers))
    audit_plan(value)
    write(output, seal(value))
    return dict(status=value['decision']['status'], plan=str(output), decision=value['decision'])
