"""One selected external adapter."""
import fcntl
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from . import __version__
from .binary_state import assets
from .contracts import bind, evaluation_identity, recipe_identity
from .preparation import finite_seconds
from .prepared_inputs import load_metadata
from .resources import environment, require_profile, snapshot
from .results import audit_result
from .storage import ContractError, digest, file_hash, read, seal, unseal, write


def core_identity():
    folder = Path(__file__).parent
    sources = [p for p in sorted(folder.rglob('*')) if p.suffix in ('.py', '.json')]
    return dict(version=__version__, source_sha256=digest({p.relative_to(folder).as_posix(): file_hash(p)
                                                           for p in sources}))


def _session_close(ledger, session, elapsed, state):
    session.update(charged_seconds=elapsed + 1.0, ended_unix=time.time(), state=state)


def run(*, manifest_path=None, protocol_path, adapter_path, adapter_class, name, config,
        output, resume=False, max_epochs=None, cache_path=None, api_version=None,
        asset_records=None, resource_profile=None, wall_limit=None, phase='all', test_gate=None, epoch_seconds=None):
    started = time.monotonic()
    require_profile(resource_profile)
    if phase not in ('all', 'train', 'test'):
        raise ContractError('Unsupported execution phase')
    if max_epochs is not None and (type(max_epochs) is not int or max_epochs < 1):
        raise ContractError('max_epochs must be positive')
    protocol = read(protocol_path)
    preparation = None
    if cache_path is not None:
        if manifest_path is not None:
            raise ContractError('Choose --cache or --manifest, not both')
        manifest, preparation = load_metadata(cache_path)
        manifest = bind(manifest, protocol)
    else:
        if manifest_path is None:
            raise ContractError('A manifest or cache is required')
        manifest = bind(read(manifest_path), protocol)
        if manifest['input_kind'] == 'prepared-rgb-frames-v1':
            raise ContractError('Prepared execution requires --cache')
    if not isinstance(config, dict) or not name:
        raise ContractError('Method name and JSON object configuration required')
    adapter_path = Path(adapter_path).resolve()
    if adapter_path.suffix != '.py' or not adapter_path.is_file():
        raise ContractError('MVP adapter must be a single Python file')
    source = adapter_path.read_bytes()
    api_version = api_version or (2 if preparation else 1)
    if api_version not in ((2, 3) if preparation else (1,)):
        raise ContractError('Unsupported input/adapter API')
    if asset_records and api_version != 3:
        raise ContractError('Assets require API 3')
    asset_identity, asset_paths = assets(asset_records or {})
    method = dict(name=name, adapter_class=adapter_class, source_sha256=file_hash(adapter_path),
                  config=config, api_version=api_version)
    if api_version == 3:
        method['assets'] = asset_identity
    desired = dict(manifest=manifest, protocol=protocol, method=method, core=core_identity(),
                   environment=environment(resource_profile))
    if resource_profile is not None:
        desired['resource_profile'] = resource_profile
    if preparation:
        desired['preparation'] = preparation
    if phase != 'all':
        if protocol['schema'] != 'ferrep.protocol.v3' or protocol['mode'] != 'train_eval':
            raise ContractError('Phased execution requires v3 train_eval')
        desired['execution_policy'] = 'all_training_before_test_v1'
    out = Path(output).resolve()
    if cache_path is not None:
        cache_root = Path(cache_path).resolve()
        if out.is_relative_to(cache_root) or cache_root.is_relative_to(out):
            raise ContractError('Run output must be outside read-only cache')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ContractError('Another process owns this run') from error
        job_path = out / 'job.json'
        if job_path.exists():
            if not resume:
                raise ContractError('Run already exists; choose a new output or use --resume')
            job = unseal(read(job_path))
            if {k: job[k] for k in desired} != desired:
                raise ContractError(
                    'Resume requires identical dataset, protocol, adapter, config, core and environment')
            if ('execution_policy' in job) != (phase != 'all'):
                raise ContractError('Cannot bypass phased execution')
            if file_hash(out / 'method.py') != method['source_sha256']:
                raise ContractError('Stored adapter source changed')
            if (out / 'result.json').exists():
                value = audit_result(out / 'result.json')
                return dict(status='complete', run_id=value['run_id'], result=str(out / 'result.json'), reused=True)
            ledger = read(out / 'ledger.json')
        else:
            if resume or any(p.name != '.lock' for p in out.iterdir()):
                raise ContractError('Expected a new empty run directory')
            job = dict(desired, run_id=uuid.uuid4().hex)
            with (out / 'method.py').open('xb') as stream:
                stream.write(source)
            write(job_path, seal(job))
            ledger = dict(run_id=job['run_id'], sessions=[])
        if ledger['run_id'] != job['run_id']:
            raise ContractError('Ledger belongs to another run')
        for old in ledger['sessions']:
            if old['charged_seconds'] is None:
                elapsed = time.time() - old['started_unix']
                if elapsed < 0:
                    raise ContractError('Wall clock moved backwards during interruption')
                _session_close(ledger, old, elapsed, 'interrupted_downtime_charged')
        prep_charge = preparation['charged_seconds'] if preparation else 0.
        spent = prep_charge + sum(row['charged_seconds'] for row in ledger['sessions'])
        if preparation:
            write(out / 'runtime.json', dict(cache_root=str(cache_root), assets=asset_paths), replace=True)
        session = dict(started_unix=time.time() - (time.monotonic() - started), charged_seconds=None)
        ledger['sessions'].append(session)
        write(out / 'ledger.json', ledger, replace=True)
        remaining = protocol['max_seconds'] - spent - (time.monotonic() - started) - 1.0
        if wall_limit is not None:
            if type(wall_limit) not in (int, float) or wall_limit <= 0:
                raise ContractError('Positive enclosing budget required')
            remaining = min(remaining, wall_limit - (time.monotonic() - started) - 1.0)
        state = 'budget_exhausted'
        if remaining > 0:
            command = [sys.executable, '-m', 'ferrep', '_worker', str(out)]
            if max_epochs is not None:
                command += ['--max-epochs', str(max_epochs)]
            if phase != 'all':
                command += ['--phase', phase]
            if test_gate is not None:
                command += ['--test-gate', str(Path(test_gate).resolve())]
            if epoch_seconds is not None:
                finite_seconds(epoch_seconds)
                command += ['--epoch-seconds', str(epoch_seconds), '--phase-seconds', str(remaining)]
            with (out / 'worker.log').open('ab') as log:
                process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True)
                try:
                    code = process.wait(timeout=remaining)
                    state = 'failed' if code else ('complete' if (out / 'evaluation.json').exists() else 'paused')
                    if not code and phase == 'train':
                        if read(out / 'progress.json')['state'] == 'budget_exhausted':
                            state = 'budget_exhausted'
                        elif (out / 'selection.json').exists():
                            state = 'training_complete'
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                    state = 'budget_exhausted'
                finally:
                    try:
                        os.killpg(process.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass
        elapsed = time.monotonic() - started
        if spent + elapsed + 1.0 >= protocol['max_seconds']:
            state = 'budget_exhausted'
        _session_close(ledger, session, elapsed, state)
        write(out / 'ledger.json', ledger, replace=True)
        method_charge = sum(s['charged_seconds'] for s in ledger['sessions'])
        charged = prep_charge + method_charge
        if state == 'complete':
            evaluation = unseal(read(out / 'evaluation.json'))
            if evaluation.pop('job_id') != digest(job):
                raise ContractError('Wrong evaluation identity')
            cost = dict(scope=protocol['cost_scope'], charged_seconds=charged, sessions=ledger['sessions'],
                        report_allowance_per_session_seconds=1.0)
            if preparation:
                cost.update(preparation_charged_seconds=prep_charge, method_charged_seconds=method_charge,
                            cache_verification='all_index_and_image_hashes_before_and_after_execution')
            result = dict(schema='ferrep.result.v2' if preparation else 'ferrep.result.v1',
                          kind='prepared_frames' if preparation else 'synthetic', status='complete',
                          run_id=job['run_id'], protocol=protocol, protocol_id=digest(protocol),
                          method=method, method_id=digest(method), core=job['core'], environment=job['environment'],
                          resources=snapshot(), cost=cost, **evaluation)
            if preparation:
                result['preparation'] = preparation
            if protocol['schema'] == 'ferrep.protocol.v3':
                recipe = recipe_identity(protocol, method)
                result.update(schema='ferrep.result.v3', evaluation_id=digest(evaluation_identity(protocol)),
                              recipe=recipe, recipe_id=digest(recipe))
            # Validate before exposing result.json as a completed artifact.
            candidate = out / 'result.candidate.json'
            write(candidate, seal(result), replace=True)
            audit_result(candidate)
            os.link(candidate, out / 'result.json')
            candidate.unlink()
        progress = dict(status=state, run_id=job['run_id'], charged_seconds=charged,
                        result=str(out / 'result.json') if state == 'complete' else None)
        write(out / 'status.json', progress, replace=True)
        return progress
