"""Final benchmark of one method: training on all datasets, then the tests."""
import fcntl
import signal
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from .binary_state import assets
from .final_budget import audit_plan
from .final_report import audit_report, final_protocol
from .phased_suite import completed_epochs
from .phases import authorize_test, read_selection
from .prepared_inputs import coverage, load_metadata
from .resources import environment, require_profile, snapshot
from .runner import core_identity, run
from .storage import ContractError, digest, file_hash, read, seal, unseal, write
from .suite import load_spec


def execute(*, spec_path, plan_path, adapter_path, adapter_class, output, asset_records=None, resource_profile=None,
            resume=False, max_epochs=None):
    started = time.monotonic()
    require_profile(resource_profile)
    plan = audit_plan(unseal(read(plan_path)))
    inputs = plan['inputs']
    if plan['schema'] != 'ferrep.final-plan.v2':
        raise ContractError('Historical plans are read-only; create a current final plan')
    if adapter_class != inputs['method']['adapter_class']:
        raise ContractError('Adapter class differs from frozen plan')
    maximum, entries = load_spec(spec_path)
    if maximum != inputs['maximum']:
        raise ContractError('Budget differs from final plan')
    if [e['name'] for e in entries] != [e['name'] for e in inputs['datasets']]:
        raise ContractError('Final dataset order differs')
    if plan['decision']['status'] != 'feasible':
        raise ContractError('Infeasible allocation')
    if max_epochs is not None and (type(max_epochs) is not int or max_epochs < 1):
        raise ContractError('Invalid epoch pause')
    asset_records = asset_records or {}
    out = Path(output).resolve()
    protected = [adapter_path, spec_path, plan_path, *(e['protocol_path'] for e in entries),
                 *(v['path'] for v in asset_records.values())]
    if any(Path(p).resolve().is_relative_to(out) for p in protected):
        raise ContractError('Final output overlaps immutable input files')
    for entry, frozen in zip(entries, inputs['datasets']):
        cache = Path(entry['cache'])
        if out.is_relative_to(cache) or cache.is_relative_to(out):
            raise ContractError('Final output overlaps a cache')
        if entry['protocol'] != frozen['protocol']:
            raise ContractError('Input protocol changed after allocation')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ContractError('Final benchmark already running') from exc
        return execute_locked(plan, entries, adapter_path, asset_records, resource_profile, out, resume,
                              max_epochs, started)


def close_interrupted(ledger, now):
    for session in ledger['sessions']:
        if session['charged_seconds'] is None:
            elapsed = now - session['started_unix']
            if elapsed < 0:
                raise ContractError('Wall clock moved backwards')
            session.update(charged_seconds=elapsed + 10., state='interrupted_downtime_charged')


@contextmanager
def interruptible():
    """Signals and the alarm raise an exception, so the session can be closed."""

    def expired(signum, frame):
        raise TimeoutError('Enclosing final budget exhausted')

    def interrupted(signum, frame):
        raise InterruptedError('Final benchmark interrupted; resume explicitly')

    handlers = {signal.SIGALRM: signal.signal(signal.SIGALRM, expired)}
    for number in (signal.SIGTERM, signal.SIGINT):
        handlers[number] = signal.signal(number, interrupted)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        for number, handler in handlers.items():
            signal.signal(number, handler)


def check_identity(inputs, entries, adapter_path, asset_records, resource_profile):
    """Everything must be the same as during the measurements."""
    require_profile(resource_profile)
    if core_identity() != inputs['core'] or environment(resource_profile) != inputs['environment']:
        raise ContractError('Qualified execution environment changed')
    method = inputs['method']
    if file_hash(adapter_path) != method['source_sha256'] or assets(asset_records)[0] != method.get('assets', {}):
        raise ContractError('Qualified model or assets changed')
    for entry, frozen in zip(entries, inputs['datasets']):
        manifest, proof = load_metadata(entry['cache'])
        if (proof != frozen['preparation']
                or {s: coverage(manifest, s) for s in ('train', 'validation', 'test')} != frozen['coverage']):
            raise ContractError('Frozen data/preparation changed')


def execute_locked(plan, entries, adapter_path, asset_records, resource_profile, out, resume, max_epochs, started):
    inputs, decision = plan['inputs'], plan['decision']
    method = inputs['method']
    protocol = final_protocol(plan)
    protocols = {e['name']: e['protocol'] for e in protocol['datasets']}
    ceilings = {e['name']: e['ceiling'] for e in inputs['datasets']}
    execution_id = digest(dict(controller='ferrep.final-execution.v2', core=core_identity(),
                               resource_profile=resource_profile))
    desired = dict(plan=plan, protocol=protocol, execution_id=execution_id)
    if (out / 'job.json').exists():
        if not resume:
            raise ContractError('Final job exists; use --resume')
        job = unseal(read(out / 'job.json'))
        if {k: job[k] for k in desired} != desired:
            raise ContractError('Frozen final job changed')
        if (out / 'report.json').exists():
            audit_report(unseal(read(out / 'report.json')))
            return dict(status='complete', reused=True, report=str(out / 'report.json'))
        ledger = read(out / 'ledger.json')
    else:
        if resume or any(p.name != '.lock' for p in out.iterdir()):
            raise ContractError('New final job needs empty output')
        job = dict(desired, run_id=uuid.uuid4().hex)
        write(out / 'job.json', seal(job))
        ledger = dict(job_id=digest(job), sessions=[], events=[])
    if ledger['job_id'] != digest(job):
        raise ContractError('Ledger belongs to another job')
    close_interrupted(ledger, time.time())
    previous = sum(s['charged_seconds'] for s in ledger['sessions'])
    session = dict(id=uuid.uuid4().hex, started_unix=time.time() - (time.monotonic() - started),
                   charged_seconds=None, state='running')
    ledger['sessions'].append(session)
    write(out / 'ledger.json', ledger, replace=True)
    allowance = 10.
    state = 'complete'
    error = None

    def event(phase, dataset=None):
        ledger['events'].append(dict(phase=phase, dataset=dataset))
        write(out / 'ledger.json', ledger, replace=True)

    def recorded(phase, dataset=None):
        return dict(phase=phase, dataset=dataset) in ledger['events']

    def total_seconds():
        return decision['prior_charged_seconds'] + sum(s['charged_seconds'] for s in ledger['sessions'])

    def remaining():
        return (decision['planned_cap_seconds'] - decision['prior_charged_seconds'] - previous
                - (time.monotonic() - started) - allowance)

    def epoch_seconds(name):
        measured = decision['measurements'][name]
        return measured['epoch_upper_seconds'] + measured['checkpoint_write_ceiling_seconds'] / ceilings[name]

    def training_seconds(name):
        count = protocols[name]['epochs'] - completed_epochs(out / 'datasets' / name, protocols[name])
        fixed = decision['measurements'][name]['training_fixed_overhead_seconds']
        return count * epoch_seconds(name) + (fixed if count else 0.)

    def launch(entry, phase, limit):
        nonlocal allowance
        name = entry['name']
        target = out / 'datasets' / name
        path = out / 'protocols' / (name + '.json')
        event(phase, name)
        write(out / 'progress.json', dict(phase=phase, dataset=name, remaining_seconds=remaining()), replace=True)
        if not path.exists():
            write(path, protocols[name])
        elif read(path) != protocols[name]:
            raise ContractError('Protocol changed')
        options = dict(phase='test', test_gate=out / 'barrier.json')
        if phase == 'training':
            options = dict(phase='train', max_epochs=max_epochs, epoch_seconds=epoch_seconds(name))
        allowance += 1.
        return run(cache_path=entry['cache'], protocol_path=path, adapter_path=adapter_path,
                   adapter_class=method['adapter_class'], name=method['name'], config=method['config'],
                   output=target, resume=(target / 'job.json').exists(), api_version=method['api_version'],
                   asset_records=asset_records, resource_profile=resource_profile, wall_limit=limit, **options)

    def train_all():
        for entry in entries:
            name = entry['name']
            target = out / 'datasets' / name
            if (target / 'selection.json').exists():
                read_selection(target)
                if not recorded('selection_frozen', name):
                    event('selection_frozen', name)
                continue
            if remaining() <= sum(training_seconds(n) for n in protocols) + decision['test_reserve_seconds'] + 2.:
                return 'budget_exhausted'
            other = sum(training_seconds(n) for n in protocols if n != name)
            child = launch(entry, 'training', remaining() - decision['test_reserve_seconds'] - other - 1.)
            if child['status'] != 'training_complete':
                return child['status']
            event('selection_frozen', name)
        selections = [dict(name=n, selection=read_selection(out / 'datasets' / n)) for n in protocols]
        write(out / 'barrier.json', seal(dict(schema='ferrep.test-barrier.v1', suite_job_id=digest(job),
                                              selections=selections)))
        return 'complete'

    def test_all():
        for entry in entries:
            target = out / 'datasets' / entry['name']
            authorize_test(target, out / 'barrier.json')
            if (target / 'result.json').exists():
                continue
            if remaining() <= 2.:
                return 'budget_exhausted'
            child = launch(entry, 'test', remaining() - 1.)
            if child['status'] != 'complete':
                return child['status']
        return 'complete'

    with interruptible():
        try:
            if remaining() <= 15:
                state = 'budget_exhausted'
            else:
                signal.setitimer(signal.ITIMER_REAL, max(1., remaining() - 10.))
                check_identity(inputs, entries, adapter_path, asset_records, resource_profile)
                if not (out / 'barrier.json').exists():
                    state = train_all()
                if state == 'complete':
                    if not recorded('barrier'):
                        event('barrier')
                    state = test_all()
        except Exception as exc:
            state = 'budget_exhausted' if isinstance(exc, TimeoutError) else 'failed'
            error = f'{type(exc).__name__}: {exc}'
    session.update(charged_seconds=time.monotonic() - started + allowance, state=state)
    if total_seconds() >= decision['planned_cap_seconds']:
        state = 'budget_exhausted'
        session['state'] = state
    write(out / 'ledger.json', ledger, replace=True)
    if state == 'complete':
        try:
            results = [dict(name=n, result=read(out / 'datasets' / n / 'result.json')) for n in protocols]
            value = dict(schema='ferrep.final-benchmark.v2', status='complete', job=job, ledger=ledger,
                         total_charged_seconds=total_seconds(), results=results,
                         barrier=unseal(read(out / 'barrier.json')), resources=snapshot())
            audit_report(value)
            # Writing the report must fit in the time already charged.
            if time.monotonic() - started + 2 > session['charged_seconds']:
                raise ContractError('Report allowance exceeded; retry to finalize')
            write(out / 'report.json', seal(value))
        except Exception as exc:
            state = 'failed'
            error = f'{type(exc).__name__}: {exc}'
            session.update(state=state, charged_seconds=time.monotonic() - started + allowance)
            write(out / 'ledger.json', ledger, replace=True)
    result = dict(status=state, total_charged_seconds=total_seconds(),
                  report=str(out / 'report.json') if state == 'complete' else None, error=error)
    write(out / 'status.json', result, replace=True)
    return result
