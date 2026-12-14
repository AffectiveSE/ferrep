"""Measured time of the commands executed before the final benchmark."""
import ctypes
import fcntl
import os
import signal
import subprocess
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from .calibration import audit_receipt
from .final_budget_legacy import outer_cost
from .media import sha256_string
from .preparation import finite_seconds
from .prepared_inputs import load_metadata, validate_proof
from .resources import require_local, require_preparation, require_profile
from .runner import core_identity
from .storage import ContractError, digest, file_hash, integer, keys, read, seal, unseal, write

SCHEMA = 'ferrep.prior-cost.v1'
IMPORTED = 'imported_final_reference_preparation'
ALLOWANCE = 10.
PR_SET_CHILD_SUBREAPER = 36
PR_GET_CHILD_SUBREAPER = 37


def children(pid):
    try:
        return [int(p) for p in Path(f'/proc/{pid}/task/{pid}/children').read_text().split()]
    except FileNotFoundError:
        return []


@contextmanager
def adopt_orphans():
    """Orphaned descendants become children of this process, so they can be stopped."""
    libc = ctypes.CDLL(None, use_errno=True)
    previous = ctypes.c_int()
    if (libc.prctl(PR_GET_CHILD_SUBREAPER, ctypes.byref(previous), 0, 0, 0)
            or libc.prctl(PR_SET_CHILD_SUBREAPER, 1, 0, 0, 0)):
        raise ContractError('Linux child subreaper required for command containment')
    try:
        yield
    finally:
        libc.prctl(PR_SET_CHILD_SUBREAPER, previous.value, 0, 0, 0)


def stop_descendants(process, existing):
    for _ in range(10):
        roots = [p for p in children(os.getpid()) if p not in existing]
        pending = list(roots)
        descendants = []
        while pending:
            pid = pending.pop()
            descendants.append(pid)
            pending.extend(children(pid))
        for pid in reversed(descendants):
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        if process is not None:
            process.wait()
        for pid in roots:
            try:
                os.waitpid(pid, 0)
            except ChildProcessError:
                pass
        if not [p for p in children(os.getpid()) if p not in existing]:
            return
    raise ContractError('Could not terminate all command descendants')


def audit(value, *, running=False):
    keys(value, ['schema', 'purpose', 'group', 'identity', 'maximum', 'prior_costs', 'sessions'], 'prior cost')
    if value['schema'] != SCHEMA or value['purpose'] not in ('shared_preparation', 'method_measurement'):
        raise ContractError('Unsupported prior cost')
    if not isinstance(value['group'], str) or not value['group']:
        raise ContractError('Cost group required')
    if (value['group'] == 'shared') != (value['purpose'] == 'shared_preparation'):
        raise ContractError('Reserved shared cost group')
    if not isinstance(value['identity'], dict) or not value['identity']:
        raise ContractError('Cost provenance identity required')
    integer(value['maximum'], 1, 'cost maximum')
    if value['maximum'] > 86400:
        raise ContractError('Cost maximum exceeds 24 hours')
    ids = set()
    for prior in value['prior_costs']:
        keys(prior, ['id', 'seconds'], 'previous enclosing cost')
        sha256_string(prior['id'])
        finite_seconds(prior['seconds'])
        if prior['id'] in ids:
            raise ContractError('Repeated prior cost')
        ids.add(prior['id'])
    if not isinstance(value['sessions'], list) or not value['sessions']:
        raise ContractError('No measured cost sessions')
    previous = None
    for index, session in enumerate(value['sessions']):
        keys(session, ['id', 'previous', 'started_unix', 'seconds', 'state', 'command_sha256', 'returncode',
                       'bindings'], 'cost session')
        if (not isinstance(session['id'], str) or not session['id'] or session['id'] in ids
                or session['previous'] != previous):
            raise ContractError('Repeated/unlinked cost session')
        ids.add(session['id'])
        audit_session(session, running and index == len(value['sessions']) - 1)
        previous = digest(session)
    if value['identity'].get('kind') == IMPORTED:
        audit_import(value)
    return value


def audit_session(session, running):
    finite_seconds(session['started_unix'])
    sha256_string(session['command_sha256'])
    if session['state'] == 'running':
        if not running or session['seconds'] is not None:
            raise ContractError('Unclosed cost session')
    else:
        finite_seconds(session['seconds'])
        if session['state'] not in ('complete', 'failed', 'budget_exhausted', 'interrupted_downtime_charged'):
            raise ContractError('Invalid cost session state')
    if session['state'] == 'complete' and session['returncode'] != 0:
        raise ContractError('Nonzero completed cost session')
    if session['returncode'] is not None and type(session['returncode']) is not int:
        raise ContractError('Invalid return code')
    bindings = set()
    for binding in session['bindings']:
        keys(binding, ['kind', 'sha256'], 'nested cost binding')
        if binding['kind'] not in ('preparation', 'check', 'calibration'):
            raise ContractError('Unknown nested evidence kind')
        sha256_string(binding['sha256'])
        token = (binding['kind'], binding['sha256'])
        if token in bindings:
            raise ContractError('Repeated nested evidence binding')
        bindings.add(token)


def imported_sessions(ledger, proofs):
    sessions = []
    for source in ledger['sessions']:
        sessions.append(dict(id=source['id'], previous=digest(sessions[-1]) if sessions else None,
                             started_unix=source['started_unix'], seconds=source['seconds'], state=source['state'],
                             command_sha256=digest(source), returncode=0 if source['state'] == 'complete' else None,
                             bindings=[]))
    sessions[-1]['bindings'] = [dict(kind='preparation', sha256=digest(p)) for p in proofs]
    return sessions


def audit_import(value):
    origin = value['identity']
    keys(origin, ['kind', 'source_report_sha256', 'source_plan_sha256', 'source_ledger', 'preparation_proofs'],
         'imported preparation origin')
    sha256_string(origin['source_report_sha256'])
    sha256_string(origin['source_plan_sha256'])
    seconds = outer_cost(origin['source_ledger'], 'shared')
    proofs = origin['preparation_proofs']
    if not proofs or len({p['cache_id'] for p in proofs}) != len(proofs):
        raise ContractError('Missing/repeated imported preparation')
    for proof in proofs:
        validate_proof(proof)
    if seconds < sum(p['charged_seconds'] for p in proofs):
        raise ContractError('Imported outer cost omits nested preparation')
    if (value['purpose'] != 'shared_preparation' or value['prior_costs']
            or value['sessions'] != imported_sessions(origin['source_ledger'], proofs)):
        raise ContractError('Imported preparation cost differs from source ledger')


def import_preparation(*, reference, output):
    """Take the preparation cost from a finished final benchmark."""
    from .final_report import audit as audit_final
    require_local()
    plan = audit_final(reference)['job']['plan']
    shared = plan['outer_ledgers']['shared']
    if plan['schema'] == 'ferrep.final-plan.v2':
        value = audit(shared)
    else:
        proofs = [e['preparation'] for e in plan['inputs']['datasets']]
        origin = dict(kind=IMPORTED, source_report_sha256=file_hash(reference), source_plan_sha256=digest(plan),
                      source_ledger=shared, preparation_proofs=proofs)
        value = audit(dict(schema=SCHEMA, purpose='shared_preparation', group='shared', identity=origin,
                           maximum=plan['inputs']['maximum'], prior_costs=[],
                           sessions=imported_sessions(shared, proofs)))
    write(output, seal(value))
    return dict(status='imported', receipt=str(output), charged_seconds=total(value), cost_id=digest(value),
                source_report_sha256=file_hash(reference), reexecuted_preparation=False,
                note='Metadata/cost import only; the matching cache must be supplied and its bytes are checked '
                     'during execution.')


def total(value):
    audit(value)
    return sum(s['seconds'] for s in value['sessions'])


def bindings(value):
    audit(value)
    return {(b['kind'], b['sha256']) for s in value['sessions'] for b in s['bindings']}


def collect(items):
    result = []
    for kind, path in items:
        if kind == 'preparation':
            _, value = load_metadata(path)
        elif kind == 'calibration':
            value = audit_receipt(unseal(read(path)))
        elif kind == 'check':
            value = unseal(read(path))
            if value.get('schema') not in ('ferrep.method-check.v1', 'ferrep.method-startup-failure.v1'):
                raise ContractError('Not a method check')
        else:
            raise ContractError('Expected preparation=cache, check=receipt or calibration=receipt')
        result.append(dict(kind=kind, sha256=digest(value)))
    return result


def measure(*, output, group, purpose, command, evidence=(), maximum=84600, prior_paths=(), resume=False,
            resource_profile=None):
    """Run a command and add its time to the cost, also if it fails."""
    started = time.monotonic()
    if resource_profile:
        require_profile(resource_profile)
    else:
        require_preparation()
    if not command:
        raise ContractError('Command required after --')
    integer(maximum, 1, 'cost maximum')
    if maximum > 86400:
        raise ContractError('Maximum exceeds 24 hours')
    out = Path(output).resolve()
    for kind, location in evidence:
        path = Path(location).resolve()
        if path.is_relative_to(out) or (kind == 'preparation' and out.is_relative_to(path)):
            raise ContractError('Cost output overlaps evidence')
    priors = [unseal(read(p)) for p in prior_paths]
    desired = dict(schema=SCHEMA, purpose=purpose, group=group, identity=dict(core=core_identity()),
                   maximum=maximum, prior_costs=[dict(id=digest(p), seconds=total(p)) for p in priors])
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ContractError('Cost command already running') from exc
        cost_path = out / 'cost.json'
        if cost_path.exists():
            if not resume:
                raise ContractError('Cost ledger exists; append with --resume')
            value = audit(unseal(read(cost_path)), running=True)
            if value['identity'].get('kind') == IMPORTED:
                raise ContractError('Imported historical preparation is immutable; do not append new stages')
            if any(value[k] != v for k, v in desired.items()):
                raise ContractError('Cost ledger identity changed')
            for old in value['sessions']:
                if old['seconds'] is None:
                    elapsed = time.time() - old['started_unix']
                    if elapsed < 0:
                        raise ContractError('Wall clock moved backwards')
                    old.update(state='interrupted_downtime_charged', seconds=elapsed + ALLOWANCE)
        else:
            if resume or any(p.name != '.lock' for p in out.iterdir()):
                raise ContractError('New empty cost output required')
            value = dict(desired, sessions=[])
        sessions = value['sessions']
        previous = sum(s['seconds'] for s in sessions) + sum(p['seconds'] for p in desired['prior_costs'])
        session = dict(id=uuid.uuid4().hex, previous=digest(sessions[-1]) if sessions else None,
                       started_unix=time.time() - (time.monotonic() - started), seconds=None, state='running',
                       command_sha256=digest(list(command)), returncode=None, bindings=[])
        sessions.append(session)
        audit(value, running=True)
        write(cost_path, seal(value), replace=True)
        process = None
        error = None

        def interrupted(signum, frame):
            raise InterruptedError('Cost command interrupted')

        with adopt_orphans():
            existing = set(children(os.getpid()))
            handlers = {s: signal.signal(s, interrupted) for s in (signal.SIGTERM, signal.SIGINT)}
            try:
                remaining = maximum - previous - (time.monotonic() - started) - ALLOWANCE
                if remaining <= 0:
                    raise subprocess.TimeoutExpired(command, 0)
                with (out / (session['id'] + '.log')).open('wb') as log:
                    process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
                    session['returncode'] = process.wait(timeout=remaining)
                session['state'] = 'complete' if session['returncode'] == 0 else 'failed'
                session['bindings'] = collect(evidence)
            except BaseException as exc:
                session['state'] = 'budget_exhausted' if isinstance(exc, subprocess.TimeoutExpired) else 'failed'
                error = f'{type(exc).__name__}: {exc}'
            finally:
                try:
                    stop_descendants(process, existing)
                except Exception as exc:
                    session['state'] = 'failed'
                    error = f'{type(exc).__name__}: {exc}'
                for number, handler in handlers.items():
                    signal.signal(number, handler)
        session['seconds'] = time.monotonic() - started + ALLOWANCE
        if previous + session['seconds'] >= maximum:
            session['state'] = 'budget_exhausted'
        audit(value)
        write(cost_path, seal(value), replace=True)
        result = dict(status=session['state'], cost=str(cost_path), charged_seconds=total(value),
                      including_prior_seconds=previous + session['seconds'], error=error)
        write(out / 'status.json', result, replace=True)
        return result
