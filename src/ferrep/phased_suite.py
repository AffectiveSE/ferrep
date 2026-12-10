"""Suite which trains a method on all datasets before the first test."""
import copy
import fcntl
import time
import uuid
from pathlib import Path
from .allocation import POLICY, audit as audit_allocation
from .binary_state import assets
from .contracts import evaluation_identity
from .phases import authorize_test, read_selection
from .prepared_inputs import coverage, load_metadata
from .resources import environment, require_profile, snapshot
from .runner import core_identity, run
from .storage import ContractError, digest, file_hash, integer, keys, read, seal, unseal, write
from .suite import ACCOUNTING, audit_suite_value, load_spec, prior_sessions

EXECUTION = 'all_training_before_test_with_reserved_budget_v1'


def planning_session(allocation):
    return dict(state='allocation_planning', charged_seconds=allocation['inputs']['planning_seconds'],
                allocation_id=digest(allocation))


def allocated_entries(entries, allocation):
    """Suite datasets with the allocated numbers of epochs."""
    inputs = allocation['inputs']
    if [e['name'] for e in entries] != [e['name'] for e in inputs['datasets']]:
        raise ContractError('Dataset order differs from allocation')
    result = []
    for entry, frozen in zip(entries, inputs['datasets']):
        manifest, proof = load_metadata(entry['cache'])
        if (evaluation_identity(entry['protocol']) != evaluation_identity(frozen['protocol'])
                or proof != frozen['preparation']
                or frozen['coverage'] != {s: coverage(manifest, s) for s in ('train', 'validation', 'test')}):
            raise ContractError('Allocation cohort or preparation differs')
        epochs = allocation['decision']['epochs'][entry['name']]
        result.append(dict(entry, protocol=dict(entry['protocol'], epochs=epochs), ceiling=frozen['ceiling']))
    return result


def completed_epochs(target, protocol):
    path = target / 'checkpoint.json'
    if not path.exists():
        return 0
    checkpoint = unseal(read(path))
    if checkpoint['job_id'] != digest(unseal(read(target / 'job.json'))):
        raise ContractError('Checkpoint job differs')
    integer(checkpoint['next_epoch'], 0, 'completed epochs')
    if checkpoint['next_epoch'] > protocol['epochs']:
        raise ContractError('Too many completed epochs')
    return checkpoint['next_epoch']


def execute(*, spec_path, allocation_path, adapter_path, adapter_class, name, config, output, asset_records=None,
            api_version=3, resource_profile=None, resume=False, max_epochs=None):
    started = time.monotonic()
    require_profile(resource_profile)
    maximum, entries = load_spec(spec_path)
    allocation = audit_allocation(unseal(read(allocation_path)))
    inputs, decision = allocation['inputs'], allocation['decision']
    if decision['status'] != 'feasible':
        raise ContractError('Allocation is infeasible; no quality run can start')
    identity, _ = assets(asset_records or {})
    method = dict(name=name, adapter_class=adapter_class, source_sha256=file_hash(adapter_path),
                  config=config, api_version=api_version)
    if api_version == 3:
        method['assets'] = identity
    elif identity:
        raise ContractError('Assets require API 3')
    core = core_identity()
    env = environment(resource_profile)
    if (method != inputs['method'] or core != inputs['core'] or env != inputs['environment']
            or maximum != inputs['maximum']):
        raise ContractError('Frozen allocation execution identity differs')
    entries = allocated_entries(entries, allocation)
    protocol = dict(schema='ferrep.suite-protocol.v3', max_seconds=maximum,
                    datasets=[dict(name=e['name'], protocol=e['protocol']) for e in entries],
                    accounting=ACCOUNTING, execution_policy=EXECUTION, allocation_policy_id=digest(POLICY))
    desired = dict(protocol=protocol, allocation=allocation, method=method, core=core, environment=env,
                   resource_profile=resource_profile)
    out = Path(output).resolve()
    for entry in entries:
        cache = Path(entry['cache'])
        if out.is_relative_to(cache) or cache.is_relative_to(out):
            raise ContractError('Suite must be outside caches')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ContractError('Suite is running') from exc
        if (out / 'job.json').exists():
            if not resume:
                raise ContractError('Suite exists; use --resume')
            job = unseal(read(out / 'job.json'))
            if {k: job[k] for k in desired} != desired:
                raise ContractError('Frozen suite identity changed')
            if (out / 'result.json').exists():
                audit_result(unseal(read(out / 'result.json')))
                return dict(status='complete', reused=True, result=str(out / 'result.json'))
            ledger = read(out / 'ledger.json')
        else:
            if resume or any(p.name != '.lock' for p in out.iterdir()):
                raise ContractError('New empty output required')
            job = dict(desired, run_id=uuid.uuid4().hex)
            write(out / 'job.json', seal(job))
            sessions = prior_sessions(inputs['checks'], inputs['calibrations']) + [planning_session(allocation)]
            ledger = dict(run_id=job['run_id'], sessions=sessions, events=[])
        if ledger['run_id'] != job['run_id']:
            raise ContractError('Wrong suite ledger')
        for old in ledger['sessions']:
            if old['charged_seconds'] is None:
                elapsed = time.time() - old['started_unix']
                if elapsed < 0:
                    raise ContractError('Wall clock moved backwards')
                old.update(charged_seconds=elapsed + 1., state='interrupted_downtime_charged')
        preparation = decision['preparation_seconds']
        previous = sum(s['charged_seconds'] for s in ledger['sessions'])
        session = dict(started_unix=time.time() - (time.monotonic() - started), charged_seconds=None, state='running')
        ledger['sessions'].append(session)
        write(out / 'ledger.json', ledger, replace=True)
        allowance = 1.
        state = 'complete'
        error = None

        def event(phase, dataset=None):
            ledger['events'].append(dict(phase=phase, dataset=dataset))
            write(out / 'ledger.json', ledger, replace=True)

        def remaining():
            return (decision['planned_cap_seconds'] - preparation - previous
                    - (time.monotonic() - started) - allowance)

        def epoch_seconds(entry):
            measured = decision['measurements'][entry['name']]
            return (measured['epoch_upper_seconds']
                    + measured['checkpoint_write_ceiling_seconds'] / entry['ceiling'])

        def training_seconds(entry):
            count = entry['protocol']['epochs'] - completed_epochs(out / 'datasets' / entry['name'], entry['protocol'])
            fixed = decision['measurements'][entry['name']]['training_fixed_overhead_seconds']
            return count * epoch_seconds(entry) + (fixed if count else 0.)

        def launch(entry, phase, limit):
            nonlocal allowance
            target = out / 'datasets' / entry['name']
            path = out / 'protocols' / (entry['name'] + '.json')
            if not path.exists():
                write(path, entry['protocol'])
            elif read(path) != entry['protocol']:
                raise ContractError('Frozen protocol changed')
            event(phase, entry['name'])
            write(out / 'progress.json', dict(phase=phase, dataset=entry['name'], remaining_seconds=remaining()),
                  replace=True)
            options = dict(phase='test', test_gate=out / 'barrier.json')
            if phase == 'training':
                options = dict(phase='train', max_epochs=max_epochs, epoch_seconds=epoch_seconds(entry))
            allowance += 1.
            return run(cache_path=entry['cache'], protocol_path=path, adapter_path=adapter_path,
                       adapter_class=adapter_class, name=name, config=config, output=target,
                       resume=(target / 'job.json').exists(), api_version=api_version, asset_records=asset_records,
                       resource_profile=resource_profile, wall_limit=limit, **options)

        try:
            if not (out / 'barrier.json').exists():
                for entry in entries:
                    target = out / 'datasets' / entry['name']
                    if (target / 'selection.json').exists():
                        read_selection(target)
                        continue
                    if remaining() <= sum(training_seconds(e) for e in entries) + decision['test_reserve_seconds'] + 2.:
                        state = 'budget_exhausted'
                        break
                    other = sum(training_seconds(e) for e in entries if e['name'] != entry['name'])
                    child = launch(entry, 'training', remaining() - decision['test_reserve_seconds'] - other - 1.)
                    if child['status'] != 'training_complete':
                        state = child['status']
                        break
                    event('selection_frozen', entry['name'])
                if state == 'complete':
                    selections = [dict(name=e['name'], selection=read_selection(out / 'datasets' / e['name']))
                                  for e in entries]
                    write(out / 'barrier.json', seal(dict(schema='ferrep.test-barrier.v1', suite_job_id=digest(job),
                                                          selections=selections)))
                    event('barrier')
            elif not any(e['phase'] == 'barrier' for e in ledger['events']):
                event('barrier')  # Interrupted just after writing barrier.json.
            if state == 'complete':
                for entry in entries:
                    target = out / 'datasets' / entry['name']
                    authorize_test(target, out / 'barrier.json')
                    if (target / 'result.json').exists():
                        continue
                    if remaining() <= 2.:
                        state = 'budget_exhausted'
                        break
                    child = launch(entry, 'test', remaining() - 1.)
                    if child['status'] != 'complete':
                        state = child['status']
                        break
        except Exception as exc:
            state = 'failed'
            error = f'{type(exc).__name__}: {exc}'
        elapsed = time.monotonic() - started + allowance
        if preparation + previous + elapsed >= decision['planned_cap_seconds']:
            state = 'budget_exhausted'
        session.update(state=state, charged_seconds=elapsed)
        write(out / 'ledger.json', ledger, replace=True)
        total = sum(s['charged_seconds'] for s in ledger['sessions'])
        cost = dict(preparation_seconds=preparation, method_seconds=total, total_seconds=preparation + total,
                    sessions=ledger['sessions'], scope=ACCOUNTING)
        if state == 'complete':
            results = [dict(name=e['name'], result=read(out / 'datasets' / e['name'] / 'result.json'))
                       for e in entries]
            value = dict(schema='ferrep.suite-result.v3', status='complete', run_id=job['run_id'], protocol=protocol,
                         protocol_id=digest(protocol), method=method, method_id=digest(method), core=core,
                         environment=env, resources=snapshot(), cost=cost, results=results,
                         checks=inputs['checks'], calibrations=inputs['calibrations'], allocation=allocation,
                         barrier=unseal(read(out / 'barrier.json')), phase_events=ledger['events'])
            audit_result(value)
            write(out / 'result.json', seal(value))
        result = dict(status=state, charged_seconds=cost['total_seconds'],
                      result=str(out / 'result.json') if state == 'complete' else None, error=error)
        write(out / 'status.json', result, replace=True)
        return result


def audit_result(value):
    keys(value, ['schema', 'status', 'run_id', 'protocol', 'protocol_id', 'method', 'method_id', 'core',
                 'environment', 'resources', 'cost', 'results', 'checks', 'calibrations', 'allocation',
                 'barrier', 'phase_events'], 'phased result')
    if value['schema'] != 'ferrep.suite-result.v3':
        raise ContractError('Unsupported phased result')
    protocol = value['protocol']
    keys(protocol, ['schema', 'max_seconds', 'datasets', 'accounting', 'execution_policy', 'allocation_policy_id'],
         'phased protocol')
    if (protocol['schema'] != 'ferrep.suite-protocol.v3' or protocol['execution_policy'] != EXECUTION
            or protocol['allocation_policy_id'] != digest(POLICY) or value['protocol_id'] != digest(protocol)):
        raise ContractError('Phased protocol differs')
    allocation = audit_allocation(value['allocation'])
    inputs, decision = allocation['inputs'], allocation['decision']
    if decision['status'] != 'feasible' or inputs['maximum'] != protocol['max_seconds']:
        raise ContractError('Infeasible/wrong allocation')
    for key in ('method', 'core', 'environment', 'checks', 'calibrations'):
        if value[key] != inputs[key]:
            raise ContractError('Allocation identity mismatch')
    names = [e['name'] for e in protocol['datasets']]
    if names != [e['name'] for e in inputs['datasets']]:
        raise ContractError('Allocation dataset mismatch')
    for entry, frozen in zip(protocol['datasets'], inputs['datasets']):
        if entry['protocol'] != dict(frozen['protocol'], epochs=decision['epochs'][entry['name']]):
            raise ContractError('Allocated recipe differs')
    index = len(inputs['checks']) + len(inputs['calibrations'])
    if value['cost']['sessions'][index] != planning_session(allocation):
        raise ContractError('Allocation planning not charged')
    if value['cost']['total_seconds'] >= decision['planned_cap_seconds']:
        raise ContractError('Planned cap exceeded')
    # The common part is checked as a v2 suite.
    common = copy.deepcopy(value)
    for key in ('allocation', 'barrier', 'phase_events'):
        del common[key]
    for key in ('execution_policy', 'allocation_policy_id'):
        del common['protocol'][key]
    common['schema'] = 'ferrep.suite-result.v2'
    common['protocol']['schema'] = 'ferrep.suite-protocol.v2'
    common['protocol_id'] = digest(common['protocol'])
    audit_suite_value(seal(common))
    audit_phases(value, names)
    return value


def audit_phases(value, names):
    barrier = value['barrier']
    keys(barrier, ['schema', 'suite_job_id', 'selections'], 'barrier')
    if barrier['schema'] != 'ferrep.test-barrier.v1' or [e['name'] for e in barrier['selections']] != names:
        raise ContractError('Incomplete training barrier')
    for frozen, child in zip(barrier['selections'], value['results']):
        selection = frozen['selection']
        result = unseal(child['result'])
        if (selection['selected'] != result['selected'] or selection['history_sha256'] != digest(result['history'])
                or selection['protocol_id'] != result['protocol_id']):
            raise ContractError('Test result differs from frozen selection')
    gate = False
    tested = set()
    for event in value['phase_events']:
        keys(event, ['phase', 'dataset'], 'phase event')
        if event['phase'] == 'barrier':
            if gate or event['dataset'] is not None:
                raise ContractError('Invalid repeated barrier')
            gate = True
        elif event['phase'] in ('training', 'selection_frozen'):
            if gate or event['dataset'] not in names:
                raise ContractError('Training after test barrier')
        elif event['phase'] == 'test':
            if not gate or event['dataset'] not in names:
                raise ContractError('Test before all selections frozen')
            tested.add(event['dataset'])
        else:
            raise ContractError('Unknown phase event')
    if not gate or tested != set(names):
        raise ContractError('Missing test phase evidence')
