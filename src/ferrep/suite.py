"""One method on several datasets with a single cumulative time budget."""
import fcntl
import re
import time
import uuid
from pathlib import Path
from .binary_state import assets
from .calibration import validate_receipts
from .contracts import bind, evaluation_identity
from .media import sha256_string
from .preparation import finite_seconds
from .prepared_inputs import load_metadata
from .resources import environment, require_profile, snapshot
from .results import audit_value
from .runner import core_identity, run
from .storage import ContractError, digest, file_hash, integer, keys, read, seal, unseal, write

ACCOUNTING = 'sum_full_preparation_once_per_dataset_plus_all_suite_launches'


def load_spec(path):
    value = read(path)
    keys(value, ['schema', 'max_seconds', 'datasets'], 'suite specification')
    if value['schema'] not in ('ferrep.suite-spec.v1', 'ferrep.suite-spec.v2'):
        raise ContractError('Unsupported suite')
    integer(value['max_seconds'], 1, 'suite budget')
    if value['max_seconds'] > 86400:
        raise ContractError('Suite budget must be <=24 hours')
    if not isinstance(value['datasets'], list) or not value['datasets']:
        raise ContractError('Empty suite')
    entries = []
    names = set()
    caches = set()
    base = Path(path).resolve().parent
    for row in value['datasets']:
        keys(row, ['name', 'cache', 'protocol'], 'suite dataset')
        name = row['name']
        if not isinstance(name, str) or not re.fullmatch('[A-Za-z0-9_-]+', name) or name in names:
            raise ContractError('Unique filesystem-safe dataset name required')
        names.add(name)
        cache = (base / row['cache']).resolve(strict=True)
        protocol_path = (base / row['protocol']).resolve(strict=True)
        manifest, proof = load_metadata(cache)
        protocol = read(protocol_path)
        bind(manifest, protocol)
        if (value['schema'] == 'ferrep.suite-spec.v2') != (protocol['schema'] == 'ferrep.protocol.v3'):
            raise ContractError('Suite/protocol version mismatch')
        if proof['cache_id'] in caches:
            raise ContractError('Repeated cache in suite')
        caches.add(proof['cache_id'])
        if protocol['max_seconds'] != value['max_seconds']:
            raise ContractError('Child and suite budget caps must match')
        entries.append(dict(name=name, cache=str(cache), protocol_path=str(protocol_path),
                            protocol=protocol, preparation=proof))
    if value['schema'] == 'ferrep.suite-spec.v2':
        check_policy([e['protocol'] for e in entries])
    return value['max_seconds'], entries


def check_policy(protocols):
    if len({digest(p['evaluation_policy']) for p in protocols}) != 1:
        raise ContractError('All datasets must share one evaluation policy')


def execute(*, spec_path, adapter_path, adapter_class, name, config, output, api_version=3,
            asset_records=None, resource_profile=None, resume=False, max_epochs=None, prior_costs=(),
            prior_calibrations=()):
    started = time.monotonic()
    require_profile(resource_profile)
    maximum, entries = load_spec(spec_path)
    asset_identity, _ = assets(asset_records or {})
    method = dict(name=name, adapter_class=adapter_class, source_sha256=file_hash(adapter_path),
                  config=config, api_version=api_version)
    if api_version == 3:
        method['assets'] = asset_identity
    elif asset_identity:
        raise ContractError('Assets require API 3')
    separated = entries[0]['protocol']['schema'] == 'ferrep.protocol.v3'
    if prior_calibrations and not separated:
        raise ContractError('Calibration costs require suite v2')
    protocol = dict(schema='ferrep.suite-protocol.v2' if separated else 'ferrep.suite-protocol.v1',
                    max_seconds=maximum,
                    datasets=[dict(name=e['name'], protocol=e['protocol']) for e in entries], accounting=ACCOUNTING)
    proofs = [e['preparation'] for e in entries]
    desired = dict(protocol=protocol, preparation=proofs, method=method, core=core_identity(),
                   environment=environment(resource_profile), resource_profile=resource_profile)
    checks = [unseal(read(p)) for p in prior_costs]
    validate_checks(checks, method, desired['core'], desired['environment'])
    desired['checks'] = checks
    calibrations = [unseal(read(p)) for p in prior_calibrations]
    if separated:
        validate_receipts(calibrations, method, desired['core'], desired['environment'], protocol)
        check_calibration_preparation(calibrations, [(digest(evaluation_identity(e['protocol'])), e['preparation'])
                                                     for e in entries])
        desired['calibrations'] = calibrations
    out = Path(output).resolve()
    for entry in entries:
        cache = Path(entry['cache'])
        if out.is_relative_to(cache) or cache.is_relative_to(out):
            raise ContractError('Suite output must be outside caches')
    out.mkdir(parents=True, exist_ok=True)
    with (out / '.lock').open('a') as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ContractError('Suite already running') from error
        if (out / 'job.json').exists():
            if not resume:
                raise ContractError('Suite exists; use --resume')
            job = unseal(read(out / 'job.json'))
            if {k: job[k] for k in desired} != desired:
                raise ContractError('Suite resume identity changed')
            if (out / 'result.json').exists():
                audit_suite(out / 'result.json')
                return dict(status='complete', reused=True, result=str(out / 'result.json'))
            ledger = read(out / 'ledger.json')
        else:
            if resume or any(p.name != '.lock' for p in out.iterdir()):
                raise ContractError('New empty suite output required')
            job = dict(desired, run_id=uuid.uuid4().hex)
            write(out / 'job.json', seal(job))
            ledger = dict(run_id=job['run_id'], sessions=prior_sessions(checks, calibrations))
        if ledger['run_id'] != job['run_id']:
            raise ContractError('Wrong suite ledger')
        for old in ledger['sessions']:
            if old['charged_seconds'] is None:
                elapsed = time.time() - old['started_unix']
                if elapsed < 0:
                    raise ContractError('Wall clock moved backwards')
                old.update(charged_seconds=elapsed + 1., state='interrupted_downtime_charged')
        preparation = sum(p['charged_seconds'] for p in proofs)
        previous = sum(s['charged_seconds'] for s in ledger['sessions'])
        session = dict(started_unix=time.time() - (time.monotonic() - started), charged_seconds=None, state='running')
        ledger['sessions'].append(session)
        write(out / 'ledger.json', ledger, replace=True)
        allowance = 1.
        state = 'complete'
        error = None
        try:
            for entry in entries:
                remaining = maximum - preparation - previous - (time.monotonic() - started) - allowance
                if remaining <= 2.:
                    state = 'budget_exhausted'
                    break
                target = out / 'datasets' / entry['name']
                if (target / 'result.json').exists():
                    audit_value(read(target / 'result.json'))
                    continue
                allowance += 1.  # Reporting allowance of the child run.
                write(out / 'progress.json', dict(state='running', dataset=entry['name'],
                                                  remaining_seconds=remaining), replace=True)
                result = run(cache_path=entry['cache'], protocol_path=entry['protocol_path'],
                             adapter_path=adapter_path, adapter_class=adapter_class, name=name, config=config,
                             output=target, resume=(target / 'job.json').exists(), max_epochs=max_epochs,
                             api_version=api_version, asset_records=asset_records,
                             resource_profile=resource_profile, wall_limit=remaining - 1.)
                if result['status'] != 'complete':
                    state = result['status']
                    break
        except Exception as exc:
            state = 'failed'
            error = f'{type(exc).__name__}: {exc}'
        elapsed = time.monotonic() - started + allowance
        if preparation + previous + elapsed >= maximum:
            state = 'budget_exhausted'
        session.update(charged_seconds=elapsed, state=state)
        write(out / 'ledger.json', ledger, replace=True)
        total = sum(s['charged_seconds'] for s in ledger['sessions'])
        cost = dict(preparation_seconds=preparation, method_seconds=total, total_seconds=preparation + total,
                    sessions=ledger['sessions'], scope=ACCOUNTING)
        if state == 'complete':
            results = [dict(name=e['name'], result=read(out / 'datasets' / e['name'] / 'result.json'))
                       for e in entries]
            result = dict(schema='ferrep.suite-result.v2' if separated else 'ferrep.suite-result.v1',
                          status='complete', run_id=job['run_id'], protocol=protocol, protocol_id=digest(protocol),
                          method=method, method_id=digest(method), core=job['core'],
                          environment=job['environment'], resources=snapshot(), cost=cost, results=results,
                          checks=checks)
            if separated:
                result['calibrations'] = calibrations
            result = seal(result)
            audit_suite_value(result)
            write(out / 'result.json', result)
        status = dict(status=state, charged_seconds=cost['total_seconds'],
                      result=str(out / 'result.json') if state == 'complete' else None, error=error)
        write(out / 'status.json', status, replace=True)
        return status


def audit_suite(path):
    return audit_suite_value(read(path))


def audit_suite_value(sealed):
    value = unseal(sealed)
    if value.get('schema') == 'ferrep.suite-result.v3':
        from .phased_suite import audit_result
        return audit_result(value)
    separated = value.get('schema') == 'ferrep.suite-result.v2'
    fields = ['schema', 'status', 'run_id', 'protocol', 'protocol_id', 'method', 'method_id', 'core',
              'environment', 'resources', 'cost', 'results', 'checks']
    keys(value, fields + (['calibrations'] if separated else []), 'suite result')
    if value['schema'] not in ('ferrep.suite-result.v1', 'ferrep.suite-result.v2') or value['status'] != 'complete':
        raise ContractError('Expected completed suite')
    validate_checks(value['checks'], value['method'], value['core'], value['environment'])
    protocol = value['protocol']
    keys(protocol, ['schema', 'max_seconds', 'datasets', 'accounting'], 'suite protocol')
    if (protocol['schema'] != ('ferrep.suite-protocol.v2' if separated else 'ferrep.suite-protocol.v1')
            or protocol['accounting'] != ACCOUNTING):
        raise ContractError('Unknown suite accounting')
    integer(protocol['max_seconds'], 1, 'suite budget')
    if (protocol['max_seconds'] > 86400 or digest(protocol) != value['protocol_id']
            or digest(value['method']) != value['method_id']):
        raise ContractError('Suite identity/budget mismatch')
    if not protocol['datasets'] or len(protocol['datasets']) != len(value['results']):
        raise ContractError('Incomplete suite')
    if any((e['protocol']['schema'] == 'ferrep.protocol.v3') != separated for e in protocol['datasets']):
        raise ContractError('Suite/protocol version mismatch')
    calibrations = value['calibrations'] if separated else []
    if separated:
        check_policy([e['protocol'] for e in protocol['datasets']])
        validate_receipts(calibrations, value['method'], value['core'], value['environment'], protocol)
    preparation = 0.
    child_seconds = 0.
    names = set()
    caches = set()
    proofs = []
    for expected, row in zip(protocol['datasets'], value['results']):
        keys(expected, ['name', 'protocol'], 'suite dataset protocol')
        keys(row, ['name', 'result'], 'suite child')
        if row['name'] != expected['name'] or row['name'] in names:
            raise ContractError('Suite dataset mismatch')
        names.add(row['name'])
        child = audit_value(row['result'])
        if (child['kind'] != 'prepared_frames' or child['protocol'] != expected['protocol']
                or child['method'] != value['method']):
            raise ContractError('Child method/protocol differs')
        if child['environment'] != value['environment'] or child['core'] != value['core']:
            raise ContractError('Child execution environment differs')
        if child['protocol']['max_seconds'] != protocol['max_seconds']:
            raise ContractError('Wrong child budget')
        cache = child['preparation']['cache_id']
        if cache in caches:
            raise ContractError('Repeated suite cache')
        caches.add(cache)
        preparation += child['cost']['preparation_charged_seconds']
        child_seconds += child['cost']['method_charged_seconds']
        proofs.append((child.get('evaluation_id'), child['preparation']))
    check_calibration_preparation(calibrations, proofs)
    cost = value['cost']
    keys(cost, ['preparation_seconds', 'method_seconds', 'total_seconds', 'sessions', 'scope'], 'suite cost')
    if not cost['sessions']:
        raise ContractError('Empty suite ledger')
    prior = prior_sessions(value['checks'], calibrations)
    if cost['sessions'][:len(prior)] != prior:
        raise ContractError('Method check or calibration was not charged')
    for session in cost['sessions']:
        finite_seconds(session['charged_seconds'])
    total = sum(s['charged_seconds'] for s in cost['sessions'])
    if (cost['scope'] != protocol['accounting'] or cost['preparation_seconds'] != preparation
            or cost['method_seconds'] != total or total + preparation != cost['total_seconds']
            or child_seconds > total + 1e-6 or not 0 <= cost['total_seconds'] < protocol['max_seconds']):
        raise ContractError('Suite cost mismatch or exhausted budget')
    return value


def prior_sessions(checks, calibrations):
    return ([dict(state='prior_method_check', charged_seconds=c['charged_seconds'], check_id=digest(c))
             for c in checks]
            + [dict(state='prior_calibration', charged_seconds=c['charged_seconds'], calibration_id=digest(c))
               for c in calibrations])


def check_calibration_preparation(calibrations, proofs):
    expected = {evaluation_id: digest(proof) for evaluation_id, proof in proofs}
    if any(c['preparation_id'] != expected[c['evaluation_id']] for c in calibrations):
        raise ContractError('Calibration preparation receipt differs')


def suite_evaluation_identity(protocol):
    datasets = [dict(name=e['name'], protocol=evaluation_identity(e['protocol'])) for e in protocol['datasets']]
    return dict(protocol, datasets=datasets)


def validate_checks(checks, method, core, env):
    if not isinstance(checks, list):
        raise ContractError('Check receipts must be a list')
    seen = set()
    for check in checks:
        keys(check, ['schema', 'status', 'method_source_sha256', 'assets', 'core', 'environment',
                     'charged_seconds', 'details'], 'method check')
        startup = check['schema'] == 'ferrep.method-startup-failure.v1'
        if ((not startup and check['schema'] != 'ferrep.method-check.v1')
                or check['status'] not in ('PASS', 'FAIL')):
            raise ContractError('Unclosed method check')
        finite_seconds(check['charged_seconds'])
        if check['method_source_sha256'] != method['source_sha256'] or check['assets'] != method.get('assets', {}):
            raise ContractError('Method check identity mismatch')
        keys(check['core'], ['version', 'source_sha256'], 'check core')
        sha256_string(check['core']['source_sha256'])
        if not isinstance(check['core']['version'], str) or not check['core']['version']:
            raise ContractError('Invalid check core version')
        if startup:
            details = check['details']
            if (check['status'] != 'FAIL' or check['environment'] is not None or not isinstance(details, dict)
                    or details.get('phase') not in ('assets', 'environment')
                    or details.get('model_loaded') is not False):
                raise ContractError('Invalid pre-model startup failure')
        elif not isinstance(check['environment'], dict) or not check['environment']:
            raise ContractError('Missing method check environment')
        if digest(check) in seen:
            raise ContractError('Duplicate method check')
        seen.add(digest(check))
    # Earlier checks add only their cost; the last one must match the current run.
    if checks and (checks[-1]['schema'] != 'ferrep.method-check.v1' or checks[-1]['status'] != 'PASS'):
        raise ContractError('Last method check must pass')
    if checks and (checks[-1]['core'] != core or checks[-1]['environment'] != env):
        raise ContractError('Last method check identity mismatch')


def cost_conditions(value):
    """Settings which must be equal to compare the cost of two suites."""
    return dict(environment=value['environment'],
                preparation=[unseal(r['result'])['preparation']['environment'] for r in value['results']],
                limits={k: value['resources'][k] for k in ('memory.max', 'memory.high', 'memory.swap.max')})


def compare_suites(paths):
    if len(paths) < 2:
        raise ContractError('At least two suites required')
    suites = [audit_suite(p) for p in paths]
    if len({s['run_id'] for s in suites}) != len(suites):
        raise ContractError('Repeated suite')
    base = suites[0]
    comparisons = []
    for other in suites[1:]:
        quality = suite_evaluation_identity(base['protocol']) == suite_evaluation_identity(other['protocol'])
        cost = quality and cost_conditions(base) == cost_conditions(other)
        comparisons.append(dict(left=base['run_id'], right=other['run_id'],
                                quality='compatible' if quality else 'incompatible',
                                cost='compatible' if cost else 'incompatible'))
    return dict(status='compatible' if all(c['quality'] == 'compatible' for c in comparisons) else 'incompatible',
                compatibility=comparisons,
                rows=[dict(method=s['method']['name'], run_id=s['run_id'], cost=s['cost']['total_seconds'],
                           metrics={r['name']: unseal(r['result'])['metrics'] for r in s['results']})
                      for s in suites],
                note='Per-dataset metrics; no pooling across different class maps. '
                     'Diagnostic protocols are not FER quality evidence.')
