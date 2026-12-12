"""Restartable dataset preparation with a cumulative time budget."""
import fcntl
import os
import signal
import subprocess
import sys
import time
import uuid
from pathlib import Path
from .contracts import dataset_id, validate_manifest
from .frame_backend import make_plan
from .preparation import finite_seconds, validate_plan, validate_receipt
from .preparation_compat import check_execution_plan
from .prepared_cache import tick, verify_cache, verify_clip, verify_indices
from .resources import environment, preparation_profile, require_preparation, snapshot
from .runner import core_identity
from .storage import ContractError, digest, file_hash, integer, read, seal, unseal, write


def imported_attempts(manifest, receipt_path, previous):
    receipt = unseal(read(receipt_path))
    if receipt.get('status') != 'imported' or receipt.get('data_id') != dataset_id(manifest):
        raise ContractError('Import receipt does not match source manifest')
    if receipt.get('manifest_sha256') != digest(manifest):
        raise ContractError('Import manifest digest mismatch')
    result = []
    for path in previous:
        record = read(path)
        if record.get('status') != 'failed':
            raise ContractError('Expected prior failed import status')
        elapsed = record['elapsed_seconds']
        finite_seconds(elapsed)
        result.append(dict(id='import-' + file_hash(path), status='failed', elapsed_seconds=elapsed))
    elapsed = receipt['elapsed_seconds']
    finite_seconds(elapsed)
    result.append(dict(id='import-' + file_hash(receipt_path), status='complete', elapsed_seconds=elapsed))
    if len({r['id'] for r in result}) != len(result):
        raise ContractError('Repeated import attempt')
    return result


def run_clip(command, *, timeout, log, password=None):
    read_fd = None
    try:
        if password is not None:
            if not 0 < len(password) < 4096:
                raise ContractError('Invalid password length')
            read_fd, write_fd = os.pipe()
            try:
                os.write(write_fd, password)
            finally:
                os.close(write_fd)
            command += ['--password-fd', str(read_fd)]
        process = subprocess.Popen(command, stdout=log, stderr=log, start_new_session=True,
                                   pass_fds=(read_fd,) if read_fd is not None else ())
    finally:
        if read_fd is not None:
            os.close(read_fd)
    try:
        if process.wait(timeout=timeout):
            raise ContractError('Preparation worker failed; see worker.log')
    finally:
        try:
            os.killpg(process.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
        process.wait()


def probe_details(out, infos, deadline):
    detectors = {}
    stored_bytes = 0
    for info in infos:
        tick(deadline)
        for frame in unseal(read(out / info['token']['path']))['frames']:
            detectors[frame['detector']] = detectors.get(frame['detector'], 0) + 1
            if frame['output'] is not None:
                stored_bytes += frame['output']['bytes']
    return dict(source_frames=sum(i['source_frames'] for i in infos), usable_frames=sum(i['frames'] for i in infos),
                stored_image_bytes=stored_bytes, detector_frame_counts=detectors,
                clip_indices=[i['token'] for i in infos])


def prepare(*, manifest_path, plan_path, root, output, import_receipt, previous_imports=(),
            ffmpeg=None, ffprobe=None, detectors=None, password=None, max_seconds=84600, max_clips=None, resume=False,
            selected_ids=None):
    started = time.monotonic()
    require_preparation()
    integer(max_seconds, 1, 'max seconds')
    if max_clips is not None:
        integer(max_clips, 1, 'max clips')
    manifest = validate_manifest(read(manifest_path))
    plan = validate_plan(read(plan_path), manifest)
    if selected_ids is not None:
        training = {r['id'] for r in manifest['samples'] if r['split'] == 'train'}
        if (not isinstance(selected_ids, list) or not selected_ids
                or any(not isinstance(i, str) for i in selected_ids)
                or len(set(selected_ids)) != len(selected_ids) or not set(selected_ids) <= training):
            raise ContractError('Probe IDs must be unique, known training clips from the full manifest')
        selected_ids = sorted(selected_ids)
    compatibility = check_execution_plan(plan, make_plan(manifest, ffmpeg=ffmpeg, ffprobe=ffprobe,
                                                         detectors=detectors))
    initial = imported_attempts(manifest, import_receipt, previous_imports)
    root = Path(root).resolve(strict=True)
    out = Path(output).resolve()
    if not root.is_dir() or out.is_relative_to(root) or root.is_relative_to(out):
        raise ContractError('Preparation output must be outside read-only source tree')
    out.mkdir(parents=True, exist_ok=True)
    for path in out.iterdir():
        if path.is_symlink():
            raise ContractError('Unsafe cache symlink')
    desired = dict(manifest=manifest, plan=plan, initial_attempts=initial,
                   max_seconds=max_seconds, environment=environment())
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ContractError('Another process owns preparation') from error
        if (out / 'job.json').exists():
            if not resume:
                raise ContractError('Preparation exists; use --resume or new output')
            job = unseal(read(out / 'job.json'))
            if {k: job[k] for k in desired} != desired:
                raise ContractError('Resume requires identical preparation identity and budget')
            if (out / 'cache.json').exists():
                if selected_ids is not None:
                    raise ContractError('Cannot probe an already complete cache')
                report = verify_cache(out, preparation_mode=True)
                report.update(status='reused_verified_cache', actual_reuse_seconds=time.monotonic() - started)
                write(out / 'reuse' / f'{uuid.uuid4().hex}.json', report)
                return report
            ledger = read(out / 'ledger.json')
        else:
            if resume or any(p.name != '.lock' for p in out.iterdir()):
                raise ContractError('Expected new empty preparation output')
            job = dict(desired, job_id=uuid.uuid4().hex)
            write(out / 'job.json', seal(job))
            ledger = dict(job_id=job['job_id'], sessions=[])
        if ledger['job_id'] != job['job_id']:
            raise ContractError('Preparation ledger identity mismatch')
        for old in ledger['sessions']:
            if old['elapsed_seconds'] is None:
                elapsed = time.time() - old['started_unix']
                if elapsed < 0:
                    raise ContractError('Wall clock moved backwards')
                old.update(status='interrupted', elapsed_seconds=elapsed + 1., state='interrupted_downtime_charged')
        spent = sum(a['elapsed_seconds'] for a in initial + ledger['sessions'])
        session = dict(id=uuid.uuid4().hex, status='running', state='running', elapsed_seconds=None,
                       started_unix=time.time() - (time.monotonic() - started))
        session['execution'] = dict(core=core_identity(), profile=preparation_profile(),
                                    resources_at_start=snapshot(), plan_compatibility=compatibility)
        if selected_ids is not None:
            session['selected_training_ids'] = selected_ids
        ledger['sessions'].append(session)
        write(out / 'ledger.json', ledger, replace=True)
        deadline = started + max_seconds - spent - 1.
        state = 'failed'
        error = None
        infos = []
        completed_this_launch = 0
        details = {}
        try:
            tick(deadline)
            command = [sys.executable, '-m', 'ferrep', 'validate-dataset', str(Path(manifest_path).resolve()),
                       '--root', str(root)]
            with (out / 'worker.log').open('ab') as log:
                run_clip(command, timeout=max(.001, deadline - time.monotonic()), log=log)
                infos = verify_indices(out, manifest, plan, allow_partial=True, deadline=deadline)
                done = {i['sample']['id'] for i in infos}
                for row in manifest['samples']:
                    tick(deadline)
                    if row['id'] in done or selected_ids is not None and row['id'] not in selected_ids:
                        continue
                    if max_clips is not None and completed_this_launch >= max_clips:
                        break
                    command = [sys.executable, '-m', 'ferrep', '_prepare-worker', '--output', str(out),
                               '--root', str(root), '--clip', row['id']]
                    for name, value in [('ffmpeg', ffmpeg), ('ffprobe', ffprobe), ('detectors', detectors)]:
                        if value is not None:
                            command += ['--' + name, str(Path(value).resolve())]
                    run_clip(command, timeout=max(.001, deadline - time.monotonic()), log=log, password=password)
                    info = verify_clip(out, row, plan, deadline=deadline)
                    infos.append(info)
                    done.add(row['id'])
                    completed_this_launch += 1
                    write(out / 'progress.json', dict(status='preparing', completed=len(done),
                                                      total=len(manifest['samples']), last_clip=row['id'],
                                                      elapsed_this_launch=time.monotonic() - started), replace=True)
                    print(f'PREPARED {len(done)}/{len(manifest["samples"])} {row["id"]}', flush=True)
            if selected_ids is None and len(done) == len(manifest['samples']):
                infos = verify_indices(out, manifest, plan, deadline=deadline)
                state = 'complete'
            else:
                state = 'paused'
            if selected_ids is not None:
                details = probe_details(out, [i for i in infos if i['sample']['id'] in selected_ids], deadline)
            tick(deadline)
        except (TimeoutError, subprocess.TimeoutExpired):
            state = 'budget_exhausted'
        except Exception as exc:
            error = str(exc)
        session['execution']['resources_at_end'] = snapshot()
        elapsed = time.monotonic() - started + 1.
        if spent + elapsed >= max_seconds:
            state = 'budget_exhausted'
        statuses = dict(complete='complete', paused='interrupted', budget_exhausted='interrupted', failed='failed')
        session.update(status=statuses[state], state=state, elapsed_seconds=elapsed)
        write(out / 'ledger.json', ledger, replace=True)
        if state == 'complete':
            attempts = initial + [{k: r[k] for k in ('id', 'status', 'elapsed_seconds')} for r in ledger['sessions']]
            legacy = dict(scope='legacy session; execution details in original logs')
            executions = [dict(id=s['id'], execution=s.get('execution', legacy)) for s in ledger['sessions']]
            receipt = dict(schema='ferrep.preparation-receipt.v1', plan_id=digest(plan),
                           source_data_id=dataset_id(manifest), samples=[i['sample'] for i in infos], attempts=attempts,
                           charged_seconds=sum(a['elapsed_seconds'] for a in attempts),
                           actual_reuse_seconds=0.,
                           environment=dict(job['environment'], preparation_execution_sessions=executions))
            validate_receipt(receipt, plan, manifest)
            tokens = [i['token'] for i in infos]
            cache_id = digest(dict(source_data_id=plan['source_data_id'], plan_id=digest(plan), clip_indices=tokens))
            write(out / 'receipt.json', receipt, replace=True)
            write(out / 'cache.json', seal(dict(schema='ferrep.prepared-cache.v1', job_id=job['job_id'],
                                                cache_id=cache_id, clip_indices=tokens,
                                                receipt_sha256=file_hash(out / 'receipt.json'))))
        result = dict(status=state, completed_clips=len(infos), total_clips=len(manifest['samples']),
                      completed_this_launch=completed_this_launch, charged_seconds=spent + elapsed,
                      resources=snapshot(), error=error, model_execution_performed=False)
        if selected_ids is not None:
            selected_complete = state == 'paused' and len(details['clip_indices']) == len(selected_ids)
            path = out / 'probes' / (session['id'] + '.json')
            write(path, seal(dict(schema='ferrep.preparation-probe.v1', source_data_id=dataset_id(manifest),
                                  plan_id=digest(plan), selected_training_ids=selected_ids,
                                  selected_complete=selected_complete, complete_cache=False,
                                  session_id=session['id'], **details, **result)))
            result.update(selected_complete=selected_complete, probe=str(path))
        write(out / 'status.json', result, replace=True)
        return result
