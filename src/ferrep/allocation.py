"""Choosing the number of epochs for each dataset from the measured costs."""
import math
import time
from .calibration import validate_receipts
from .contracts import evaluation_identity
from .preparation import finite_seconds
from .prepared_inputs import coverage, load_metadata, validate_proof
from .resources import environment, require_profile
from .runner import core_identity
from .storage import ContractError, digest, integer, keys, read, seal, unseal, write
from .suite import load_spec, validate_checks

POLICY = dict(schema='ferrep.allocation-policy.v1', planned_cap_seconds=84600, training_pool_cap_seconds=64800,
              epoch_factor=1.25, test_factor=1.5, test_floor_seconds=1800, report_reserve_seconds=300,
              rule='scale_caps_floor_then_decrement_largest_cost_tie_dataset_order',
              phase_policy='all_training_and_selection_before_any_test', quality_guided=False)


def validate_datasets(entries, maximum):
    if not isinstance(entries, list) or not entries or len({e['name'] for e in entries}) != len(entries):
        raise ContractError('Unique datasets required')
    policies = set()
    caches = set()
    for entry in entries:
        keys(entry, ['name', 'protocol', 'preparation', 'coverage', 'minimum', 'ceiling'], 'allocation dataset')
        protocol = entry['protocol']
        evaluation_identity(protocol)
        if (protocol['schema'] != 'ferrep.protocol.v3' or protocol['mode'] != 'train_eval'
                or protocol['max_seconds'] != maximum):
            raise ContractError('Allocation needs matching v3 train_eval budgets')
        policies.add(digest(protocol['evaluation_policy']))
        validate_proof(entry['preparation'])
        for key in ('cache_id', 'plan_id', 'source_data_id'):
            if protocol['preparation'][key] != entry['preparation'][key]:
                raise ContractError('Allocation preparation identity differs')
        caches.add(entry['preparation']['cache_id'])
        integer(entry['minimum'], 1, 'minimum')
        integer(entry['ceiling'], entry['minimum'], 'ceiling')
        keys(entry['coverage'], ['train', 'validation', 'test'], 'allocation coverage')
        for counts in entry['coverage'].values():
            keys(counts, ['total', 'usable', 'rejected', 'usable_frames', 'ids_sha256'], 'coverage')
            for key in ('total', 'usable', 'rejected', 'usable_frames'):
                integer(counts[key], 0, key)
            if counts['total'] != counts['usable'] + counts['rejected']:
                raise ContractError('Invalid coverage')
    if len(policies) != 1 or len(caches) != len(entries):
        raise ContractError('Mixed policies or repeated datasets')


def dataset_calibration(entry, calibrations):
    """The only successful calibration of a dataset."""
    identity = digest(evaluation_identity(entry['protocol']))
    candidates = [c for c in calibrations if c['evaluation_id'] == identity]
    if any(c['preparation_id'] != digest(entry['preparation']) for c in candidates):
        raise ContractError('Calibration preparation differs')
    complete = [c for c in candidates if c['status'] == 'complete']
    if len(complete) != 1:
        raise ContractError('Exactly one completed calibration per dataset required; failures remain charged')
    measurement = complete[0]['measurement']
    if any(measurement['coverage'][s] != entry['coverage'][s] for s in ('train', 'validation')):
        raise ContractError('Calibration did not cover full train/validation inputs')
    if measurement['timings']['training'] <= 0 or measurement['timings']['validation'] <= 0:
        raise ContractError('Positive training and validation timing required')
    return complete[0]


def decide(inputs):
    keys(inputs, ['maximum', 'method', 'core', 'environment', 'datasets', 'checks', 'calibrations',
                  'planning_seconds'], 'allocation inputs')
    integer(inputs['maximum'], 1, 'maximum')
    if inputs['maximum'] > 86400:
        raise ContractError('Maximum exceeds 24 hours')
    finite_seconds(inputs['planning_seconds'])
    entries = inputs['datasets']
    validate_datasets(entries, inputs['maximum'])
    validate_checks(inputs['checks'], inputs['method'], inputs['core'], inputs['environment'])
    if not inputs['checks']:
        raise ContractError('Current method qualification receipt required')
    validate_receipts(inputs['calibrations'], inputs['method'], inputs['core'], inputs['environment'],
                      dict(datasets=entries))
    upper = {}
    overhead = 0.
    test_time = 0.
    test_setup = 0.
    measurements = {}
    for entry in entries:
        name = entry['name']
        calibration = dataset_calibration(entry, inputs['calibrations'])
        times = calibration['measurement']['timings']
        validation = entry['coverage']['validation']
        test = entry['coverage']['test']
        if not validation['total'] or not validation['usable_frames']:
            raise ContractError('Validation timing cannot project test')
        upper[name] = POLICY['epoch_factor'] * (times['training'] + times['validation'])
        projection = times['validation'] * max(test['total'] / validation['total'],
                                               test['usable_frames'] / validation['usable_frames'])
        test_time += projection
        # Time of loading and checks, without the epoch itself.
        fixed = (calibration['sessions'][-1]['charged_seconds'] - times['training'] - times['validation']
                 - times['checkpoint_write'] - times['checkpoint_read'])
        if fixed < 0:
            raise ContractError('Invalid phase timings')
        overhead += fixed + entry['ceiling'] * times['checkpoint_write']
        test_setup += fixed + times['checkpoint_read']
        measurements[name] = dict(calibration_id=digest(calibration), epoch_upper_seconds=upper[name],
                                  test_projection_seconds=projection, training_fixed_overhead_seconds=fixed,
                                  checkpoint_write_ceiling_seconds=entry['ceiling'] * times['checkpoint_write'])
    preparation = sum(e['preparation']['charged_seconds'] for e in entries)
    checks = sum(c['charged_seconds'] for c in inputs['checks'])
    calibrations = sum(c['charged_seconds'] for c in inputs['calibrations'])
    reserve = max(POLICY['test_floor_seconds'],
                  POLICY['test_factor'] * test_time + test_setup + POLICY['report_reserve_seconds'])
    planned = min(POLICY['planned_cap_seconds'], inputs['maximum'] - 1)
    pool = min(POLICY['training_pool_cap_seconds'],
               planned - preparation - checks - calibrations - inputs['planning_seconds'] - overhead - reserve)
    minimum = sum(e['minimum'] * upper[e['name']] for e in entries)
    result = dict(preparation_seconds=preparation, qualification_seconds=checks, calibration_seconds=calibrations,
                  planning_seconds=inputs['planning_seconds'], overhead_reserve_seconds=overhead,
                  test_reserve_seconds=reserve, planned_cap_seconds=planned, training_pool_seconds=pool,
                  measurements=measurements, minimum_training_seconds=minimum, epochs=None,
                  estimated_training_seconds=None, status='infeasible')
    if pool < minimum:
        return result
    epochs = fit_epochs(entries, upper, pool)
    if epochs is None:
        return result
    result.update(status='feasible', epochs=epochs,
                  estimated_training_seconds=sum(epochs[n] * upper[n] for n in epochs))
    return result


def fit_epochs(entries, upper, pool):
    factor = min(1., pool / sum(e['ceiling'] * upper[e['name']] for e in entries))
    epochs = {e['name']: max(e['minimum'], math.floor(factor * e['ceiling'])) for e in entries}
    while sum(epochs[n] * upper[n] for n in epochs) > pool:
        eligible = [e['name'] for e in entries if epochs[e['name']] > e['minimum']]
        if not eligible:
            return None
        epochs[max(eligible, key=lambda n: epochs[n] * upper[n])] -= 1
    return epochs


def audit(value):
    keys(value, ['schema', 'policy', 'inputs', 'decision'], 'allocation')
    if value['schema'] != 'ferrep.allocation.v1' or value['policy'] != POLICY:
        raise ContractError('Unsupported allocation policy')
    if value['decision'] != decide(value['inputs']):
        raise ContractError('Allocation calculation differs')
    return value


def allocation_inputs(maximum, entries, bounds_path, calibration_paths, check_paths, resource_profile):
    bounds = read(bounds_path)
    if set(bounds) != {e['name'] for e in entries}:
        raise ContractError('Declare minimum and ceiling for every dataset')
    calibrations = [unseal(read(p)) for p in calibration_paths]
    if not calibrations:
        raise ContractError('Calibration evidence required')
    datasets = []
    for entry in entries:
        limits = bounds[entry['name']]
        keys(limits, ['minimum', 'ceiling'], 'epoch bounds')
        manifest, proof = load_metadata(entry['cache'])
        datasets.append(dict(name=entry['name'], protocol=entry['protocol'], preparation=proof,
                             coverage={s: coverage(manifest, s) for s in ('train', 'validation', 'test')}, **limits))
    return dict(maximum=maximum, method=calibrations[0]['method'], core=core_identity(),
                environment=environment(resource_profile), datasets=datasets,
                checks=[unseal(read(p)) for p in check_paths], calibrations=calibrations, planning_seconds=0.)


def create(*, spec_path, bounds_path, calibration_paths, check_paths, output, resource_profile=None):
    started = time.monotonic()
    require_profile(resource_profile)
    maximum, entries = load_spec(spec_path)
    inputs = allocation_inputs(maximum, entries, bounds_path, calibration_paths, check_paths, resource_profile)
    decide(inputs)  # The time of this calculation is charged too.
    inputs['planning_seconds'] = time.monotonic() - started + 1.
    result = dict(schema='ferrep.allocation.v1', policy=POLICY, inputs=inputs, decision=decide(inputs))
    write(output, seal(result))
    return dict(status=result['decision']['status'], allocation=str(output), decision=result['decision'])
