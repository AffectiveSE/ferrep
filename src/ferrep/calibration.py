"""Time measurement of one training epoch and validation, without the test or metrics."""
import fcntl
import hashlib
import math
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from . import adapter, binary_state
from .contracts import bind, evaluation_identity, validate_protocol
from .media import sha256_string
from .preparation import finite_seconds
from .prepared_inputs import load_metadata, runtime_rows
from .resources import environment, require_profile, snapshot
from .runner import core_identity
from .storage import ContractError, digest, file_hash, integer, keys, read, seal, unseal, write
from .worker import check_assets, check_cache


def validate_workload(value, available):
    keys(value, ['schema', 'optimizer_updates', 'input_presentations', 'sample_unit', 'unique_training_clips',
                 'dropped_presentations', 'microbatch', 'accumulation', 'precision', 'sampler_complete'], 'workload')
    if value['schema'] != 'ferrep.workload.v1' or value['sampler_complete'] is not True:
        raise ContractError('Calibration requires a full epoch under the declared sampler')
    for key in ('optimizer_updates', 'input_presentations', 'unique_training_clips', 'microbatch', 'accumulation'):
        integer(value[key], 1, key)
    integer(value['dropped_presentations'], 0, 'dropped presentations')
    if (value['unique_training_clips'] > available or value['unique_training_clips'] > value['input_presentations']
            or not isinstance(value['sample_unit'], str) or not value['sample_unit']
            or value['precision'] not in ('FP32', 'FP16', 'BF16', 'AMP-FP16', 'AMP-BF16')):
        raise ContractError('Invalid workload declaration')
    return value


def audit_receipt(value):
    keys(value, ['schema', 'status', 'run_id', 'protocol', 'evaluation_id', 'method', 'core', 'environment',
                 'preparation_id', 'sessions', 'charged_seconds', 'measurement', 'test_data_used',
                 'quality_metrics_computed', 'resources'], 'calibration receipt')
    if value['schema'] != 'ferrep.calibration.v1' or value['status'] not in ('complete', 'failed', 'budget_exhausted'):
        raise ContractError('Unclosed calibration')
    p = validate_protocol(value['protocol'])
    if (p['schema'] != 'ferrep.protocol.v3' or p['mode'] != 'train_eval'
            or value['evaluation_id'] != digest(evaluation_identity(p))):
        raise ContractError('Calibration evaluation identity mismatch')
    if value['test_data_used'] is not False or value['quality_metrics_computed'] is not False:
        raise ContractError('Calibration cannot use test inference or quality metrics')
    sha256_string(value['preparation_id'])
    keys(value['core'], ['version', 'source_sha256'], 'calibration core')
    sha256_string(value['core']['source_sha256'])
    if not isinstance(value['environment'], dict) or not value['environment']:
        raise ContractError('Missing calibration environment')
    if not value['sessions']:
        raise ContractError('Empty calibration ledger')
    ids = set()
    for session in value['sessions']:
        keys(session, ['id', 'started_unix', 'charged_seconds', 'state'], 'calibration session')
        if not isinstance(session['id'], str) or not session['id'] or session['id'] in ids:
            raise ContractError('Duplicate calibration attempt')
        ids.add(session['id'])
        finite_seconds(session['charged_seconds'])
        finite_seconds(session['started_unix'])
        if session['state'] not in ('complete', 'failed', 'budget_exhausted', 'interrupted_downtime_charged'):
            raise ContractError('Unclosed calibration attempt')
    if (value['status'] != value['sessions'][-1]['state']
            or value['charged_seconds'] != sum(s['charged_seconds'] for s in value['sessions'])):
        raise ContractError('Calibration cost mismatch')
    m = value['measurement']
    if value['status'] == 'complete':
        if value['charged_seconds'] >= p['max_seconds']:
            raise ContractError('Calibration exceeds method budget')
        keys(m, ['job_id', 'attempt_id', 'timings', 'workload', 'coverage', 'initial_state', 'trained_state',
                 'checkpoint_roundtrip', 'quality_metrics_computed', 'test_data_used'], 'calibration measurement')
        if (m['attempt_id'] != value['sessions'][-1]['id'] or m['checkpoint_roundtrip'] is not True
                or m['quality_metrics_computed'] is not False or m['test_data_used'] is not False):
            raise ContractError('Invalid calibration measurement')
        for k in ('job_id', 'initial_state', 'trained_state'):
            sha256_string(m[k])
        keys(m['timings'], ['cache_before', 'assets_before', 'initialization', 'training', 'validation',
                            'checkpoint_write', 'checkpoint_read', 'cache_after', 'assets_after'],
             'calibration timings')
        for seconds in m['timings'].values():
            finite_seconds(seconds)
        if sum(m['timings'].values()) > value['sessions'][-1]['charged_seconds']:
            raise ContractError('Calibration timings exceed charged time')
        keys(m['coverage'], ['train', 'validation'], 'calibration coverage')
        for coverage in m['coverage'].values():
            keys(coverage, ['total', 'usable', 'rejected', 'usable_frames', 'ids_sha256'], 'coverage')
            for k in ('total', 'usable', 'rejected', 'usable_frames'):
                integer(coverage[k], 0, k)
            sha256_string(coverage['ids_sha256'])
            if coverage['total'] != coverage['usable'] + coverage['rejected']:
                raise ContractError('Coverage mismatch')
        validate_workload(m['workload'], m['coverage']['train']['usable'])
    elif m is not None:
        raise ContractError('Failed calibration cannot publish measurement')
    return value


def validate_receipts(receipts, method, core, env, suite_protocol):
    if not isinstance(receipts, list):
        raise ContractError('Calibration receipts must be a list')
    identities = {digest(evaluation_identity(e['protocol'])) for e in suite_protocol['datasets']}
    seen = set()
    for c in receipts:
        audit_receipt(c)
        if (c['method'] != method or c['core'] != core or c['environment'] != env
                or c['evaluation_id'] not in identities):
            raise ContractError('Calibration identity mismatch')
        for session in c['sessions']:
            token = session['id']
            if token in seen:
                raise ContractError('Overlapping calibration costs')
            seen.add(token)


def execute(*, cache_path, protocol_path, adapter_path, adapter_class, name, config, output,
            asset_records=None, resource_profile=None, api_version=3, max_seconds=3600, resume=False):
    started = time.monotonic()
    require_profile(resource_profile)
    integer(max_seconds, 1, 'calibration time cap')
    manifest, proof = load_metadata(cache_path)
    protocol = read(protocol_path)
    bind(manifest, protocol)
    if protocol['schema'] != 'ferrep.protocol.v3' or protocol['mode'] != 'train_eval':
        raise ContractError('Calibration requires a v3 train_eval protocol')
    if max_seconds > protocol['max_seconds']:
        raise ContractError('Calibration cap exceeds method cap')
    if api_version not in (2, 3) or not isinstance(config, dict) or not name:
        raise ContractError('Prepared adapter API and named configuration required')
    asset_identity, asset_paths = binary_state.assets(asset_records or {})
    if api_version != 3 and asset_identity:
        raise ContractError('Assets require API 3')
    source = Path(adapter_path).resolve()
    cache = Path(cache_path).resolve()
    out = Path(output).resolve()
    if out.is_relative_to(cache) or cache.is_relative_to(out):
        raise ContractError('Calibration must be outside cache')
    method = dict(name=name, adapter_class=adapter_class, source_sha256=file_hash(source),
                  config=config, api_version=api_version)
    if api_version == 3:
        method['assets'] = asset_identity
    desired = dict(schema='ferrep.calibration-job.v1', manifest=manifest, protocol=protocol, method=method,
                   core=core_identity(), environment=environment(resource_profile), preparation=proof,
                   resource_profile=resource_profile, max_seconds=max_seconds)
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ContractError('Calibration is running') from exc
        if (out / 'job.json').exists():
            if not resume:
                raise ContractError('Calibration exists; use --resume to retry')
            job = unseal(read(out / 'job.json'))
            if {k: job[k] for k in desired} != desired:
                raise ContractError('Calibration resume identity changed')
            if (out / 'receipt.json').exists():
                previous = audit_receipt(unseal(read(out / 'receipt.json')))
                if (previous['run_id'] != job['run_id'] or previous['protocol'] != protocol
                        or any(previous[k] != job[k] for k in ('method', 'core', 'environment'))
                        or previous['preparation_id'] != digest(proof)):
                    raise ContractError('Calibration receipt identity changed')
                if previous['status'] == 'complete':
                    return dict(status='complete', reused=True, receipt=str(out / 'receipt.json'))
            ledger = read(out / 'ledger.json')
        else:
            if resume or any(p.name != '.lock' for p in out.iterdir()):
                raise ContractError('New empty calibration output required')
            job = dict(desired, run_id=uuid.uuid4().hex)
            (out / 'method.py').write_bytes(source.read_bytes())
            write(out / 'job.json', seal(job))
            ledger = dict(run_id=job['run_id'], sessions=[])
        if ledger['run_id'] != job['run_id']:
            raise ContractError('Wrong calibration ledger')
        if file_hash(out / 'method.py') != method['source_sha256']:
            raise ContractError('Adapter snapshot changed')
        for old in ledger['sessions']:
            if old['charged_seconds'] is None:
                elapsed = time.time() - old['started_unix']
                if elapsed < 0:
                    raise ContractError('Wall clock moved backwards')
                old.update(charged_seconds=elapsed + 1., state='interrupted_downtime_charged')
        spent = sum(s['charged_seconds'] for s in ledger['sessions'])
        session = dict(id=uuid.uuid4().hex, started_unix=time.time() - (time.monotonic() - started),
                       charged_seconds=None, state='running')
        ledger['sessions'].append(session)
        write(out / 'ledger.json', ledger, replace=True)
        write(out / 'runtime.json', dict(cache_root=str(cache),
              assets=asset_paths, attempt_id=session['id']), replace=True)
        limit = min(max_seconds, protocol['max_seconds'] - proof['charged_seconds'])
        remaining = limit - spent - (time.monotonic() - started) - 1.
        state = 'budget_exhausted'
        error = None
        if remaining > 0:
            try:
                with (out / 'worker.log').open('ab') as log:
                    process = subprocess.Popen([sys.executable, '-m', 'ferrep', '_calibrate-worker', str(out)],
                                               stdout=log, stderr=log, start_new_session=True)
                    try:
                        code = process.wait(timeout=remaining)
                        state = 'failed' if code else 'complete'
                    except subprocess.TimeoutExpired:
                        os.killpg(process.pid, signal.SIGKILL)
                        process.wait()
                        state = 'budget_exhausted'
                    finally:
                        try:
                            os.killpg(process.pid, signal.SIGKILL)
                        except ProcessLookupError:
                            pass
            except Exception as exc:
                state = 'failed'
                error = f'{type(exc).__name__}: {exc}'
        elapsed = time.monotonic() - started + 1.
        if spent + elapsed >= limit:
            state = 'budget_exhausted'
        measurement = None
        if state == 'complete':
            try:
                measurement = unseal(read(out / ('measurement-' + session['id'] + '.json')))
                if measurement['job_id'] != digest(job) or measurement['attempt_id'] != session['id']:
                    raise ContractError('Wrong calibration measurement')
            except Exception as exc:
                state = 'failed'
                measurement = None
                error = f'{type(exc).__name__}: {exc}'
        session.update(state=state, charged_seconds=elapsed)
        write(out / 'ledger.json', ledger, replace=True)
        total = sum(s['charged_seconds'] for s in ledger['sessions'])
        receipt = dict(schema='ferrep.calibration.v1', status=state, run_id=job['run_id'], protocol=protocol,
                       evaluation_id=digest(evaluation_identity(protocol)), method=method, core=job['core'],
                       environment=job['environment'], preparation_id=digest(proof),
                       sessions=ledger['sessions'], charged_seconds=total, measurement=measurement,
                       test_data_used=False, quality_metrics_computed=False, resources=snapshot())
        try:
            audit_receipt(receipt)
        except ContractError as exc:
            state = 'failed'
            session['state'] = state
            receipt.update(status=state, measurement=None)
            error = str(exc)
            write(out / 'ledger.json', ledger, replace=True)
            audit_receipt(receipt)
        write(out / 'receipt.json', seal(receipt), replace=True)
        status = dict(status=state, receipt=str(out / 'receipt.json'), charged_seconds=total, error=error)
        write(out / 'status.json', status, replace=True)
        return status


def worker(output):
    out = Path(output)
    job = unseal(read(out / 'job.json'))
    runtime = read(out / 'runtime.json')
    require_profile(job['resource_profile'])
    manifest = bind(job['manifest'], job['protocol'])
    cache = runtime['cache_root']
    timings = {}

    def timed(key, fn, sync=None):
        if sync:
            sync()
        start = time.monotonic()
        result = fn()
        if sync:
            sync()
        timings[key] = time.monotonic() - start
        return result

    def verify_bound_cache():
        check_cache(cache, manifest, job['preparation'], job['resource_profile'])

    def verify_assets():
        check_assets(runtime['assets'], job['method'].get('assets', {}))

    timed('cache_before', verify_bound_cache)
    timed('assets_before', verify_assets)
    if file_hash(out / 'method.py') != job['method']['source_sha256']:
        raise ContractError('Adapter changed')
    method = job['method']
    model = timed('initialization', lambda: adapter.load(
        out / 'method.py', method['adapter_class'], config=method['config'], classes=job['protocol']['classes'],
        seed=job['protocol']['seed'], mode='train_eval', api_version=method['api_version'], assets=runtime['assets']))
    sync = getattr(model, 'synchronize', None)
    if method['config'].get('device') == 'cuda' and not callable(sync):
        raise ContractError('CUDA calibration requires adapter.synchronize() for wall timings')
    if callable(sync):
        start = time.monotonic()
        sync()
        timings['initialization'] += time.monotonic() - start
    else:
        sync = None
    initial = adapter.state_identity(model)
    # The test split is never passed to the method.
    filtered = dict(manifest, samples=[r for r in manifest['samples'] if r['split'] != 'test'])
    inputs = runtime_rows(filtered, cache)
    coverage = {}
    rows = {}
    for split in ('train', 'validation'):
        original = [r for r in filtered['samples'] if r['split'] == split]
        usable = {r['id'] for r in original if r['input']['status'] == 'prepared'}
        rows[split] = [r for r in inputs if r['id'] in usable]
        coverage[split] = dict(total=len(original), usable=len(usable), rejected=len(original) - len(usable),
                               usable_frames=sum(r['input']['frames'] for r in original if r['id'] in usable),
                               ids_sha256=digest(sorted(usable)))
    if not rows['train'] or not rows['validation']:
        raise ContractError('Usable train and validation clips required')
    training = [dict(id=r['id'], input=r['input'], label=r['label']) for r in rows['train']]
    write(out / 'progress.json', dict(state='training', attempt_id=runtime['attempt_id']), replace=True)
    workload = timed('training', lambda: model.train_epoch(training, epoch=1), sync)
    validate_workload(workload, len(training))
    write(out / 'progress.json', dict(state='validation_timing', attempt_id=runtime['attempt_id']), replace=True)
    predictions = timed('validation', lambda: adapter.predict(model, rows['validation']), sync)
    # Only the format is checked; the predictions are not saved.
    if not isinstance(predictions, list) or len(predictions) != len(rows['validation']):
        raise ContractError('Incomplete validation predictions')
    ids = []
    for pred in predictions:
        keys(pred, ['id', 'probabilities'], 'prediction')
        ids.append(pred['id'])
        p = pred['probabilities']
        if p is not None and (not isinstance(p, list) or len(p) != len(job['protocol']['classes'])
                              or any(type(x) not in (float, int) or not math.isfinite(x) or not 0 <= x <= 1 for x in p)
                              or not math.isclose(sum(p), 1., abs_tol=1e-6, rel_tol=0)):
            raise ContractError('Invalid validation probabilities')
    if sorted(ids) != sorted(r['id'] for r in rows['validation']):
        raise ContractError('Validation IDs mismatch')
    del predictions
    trained = adapter.state_identity(model)
    if method['api_version'] == 3:
        state = timed('checkpoint_write', lambda: binary_state.save(model, out), sync)
        timed('checkpoint_read', lambda: binary_state.load(model, out, state), sync)
    else:
        path = out / 'diagnostic-state.json'
        timed('checkpoint_write', lambda: write(path, model.state_dict(), replace=True))
        timed('checkpoint_read', lambda: model.load_state_dict(read(path)))
    if adapter.state_identity(model) != trained:
        raise ContractError('Calibration checkpoint roundtrip mismatch')
    timed('cache_after', verify_bound_cache)
    timed('assets_after', verify_assets)

    def token(identity):
        # API 2 identity is JSON bytes, API 3 identity is already a SHA256.
        return hashlib.sha256(identity).hexdigest() if isinstance(identity, bytes) else identity

    measurement = dict(job_id=digest(job), attempt_id=runtime['attempt_id'], timings=timings, workload=workload,
                       coverage=coverage, initial_state=token(initial), trained_state=token(trained),
                       checkpoint_roundtrip=True, quality_metrics_computed=False, test_data_used=False)
    write(out / ('measurement-' + runtime['attempt_id'] + '.json'), seal(measurement))
