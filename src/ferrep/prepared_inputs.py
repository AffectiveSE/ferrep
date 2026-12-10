"""Prepared datasets as model inputs, with the recorded preparation cost."""
import hashlib
from pathlib import Path
from .media import media_path, relative_path, sha256_string
from .preparation import finite_seconds, validate_receipt
from .storage import ContractError, digest, file_hash, integer, keys, read, unseal

KIND = 'prepared-rgb-frames-v1'
SCOPE = 'recorded_source_preparation_plus_method_execution'


def validate_prepared(value):
    keys(value, ['schema', 'name', 'input_kind', 'classes', 'samples', 'source_data_id', 'cache_id', 'plan_id',
                 'group_semantics'], 'prepared manifest')
    if value['schema'] != 'ferrep.dataset.v4' or value['input_kind'] != KIND:
        raise ContractError('Unsupported prepared manifest')
    if not isinstance(value['name'], str) or not value['name']:
        raise ContractError('Dataset name required')
    for k in ('source_data_id', 'cache_id', 'plan_id'):
        sha256_string(value[k])
    classes = value['classes']
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes)):
        raise ContractError('Invalid classes')
    if value['group_semantics'] not in ('known_subject', 'actor_movie_unknown'):
        raise ContractError('Unknown grouping policy')
    support = {s: set() for s in ('train', 'validation', 'test')}
    ids, paths, groups, contents = set(), set(), {}, {}
    if not isinstance(value['samples'], list) or not value['samples']:
        raise ContractError('Empty prepared manifest')
    for row in value['samples']:
        keys(row, ['id', 'split', 'label', 'group', 'input'], 'prepared row')
        if not isinstance(row['id'], str) or not row['id'] or row['id'] in ids:
            raise ContractError('Invalid or duplicate ID')
        ids.add(row['id'])
        integer(row['label'], 0, 'label')
        if row['split'] not in support or row['label'] >= len(classes):
            raise ContractError('Invalid split/label')
        support[row['split']].add(row['label'])
        if value['group_semantics'] == 'actor_movie_unknown':
            if row['group'] is not None:
                raise ContractError('Unknown groups must stay null')
        elif not isinstance(row['group'], str) or not row['group']:
            raise ContractError('Known group required')
        if row['group'] is not None and groups.setdefault(row['group'], row['split']) != row['split']:
            raise ContractError('Subject crosses prepared splits')
        data = row['input']
        keys(data, ['status', 'reason', 'index_path', 'index_sha256',
             'frames', 'content_sha256'], 'prepared descriptor')
        relative_path(data['index_path'])
        sha256_string(data['index_sha256'])
        sha256_string(data['content_sha256'])
        if data['index_path'] in paths:
            raise ContractError('Repeated index path')
        paths.add(data['index_path'])
        integer(data['frames'], 0, 'frame count')
        if data['status'] == 'prepared':
            if not data['frames'] or data['reason'] is not None:
                raise ContractError('Invalid prepared descriptor')
        elif data['status'] == 'rejected':
            if data['frames'] or not isinstance(data['reason'], str) or not data['reason']:
                raise ContractError('Invalid rejected descriptor')
        else:
            raise ContractError('Unknown preparation status')
        if contents.setdefault(data['content_sha256'], row['split']) != row['split']:
            raise ContractError('Content crosses prepared splits')
    if any(v != set(range(len(classes))) for v in support.values()):
        raise ContractError('Each split must contain every class')
    return dict(value, samples=sorted(value['samples'], key=lambda r: r['id']))


def load_metadata(cache):
    cache = Path(cache).resolve(strict=True)
    job = unseal(read(media_path(cache, 'job.json')))
    complete = unseal(read(media_path(cache, 'cache.json')))
    receipt = read(media_path(cache, 'receipt.json'))
    validate_receipt(receipt, job['plan'], job['manifest'])
    if complete['job_id'] != job['job_id'] or complete['receipt_sha256'] != file_hash(cache / 'receipt.json'):
        raise ContractError('Cache receipt mismatch')
    tokens = complete['clip_indices']
    by_id = {s['id']: s for s in receipt['samples']}
    if (len(tokens) != len(by_id) or len({t['id'] for t in tokens}) != len(tokens)
            or {t['id'] for t in tokens} != set(by_id)):
        raise ContractError('Cache inventory coverage mismatch')
    identity = dict(source_data_id=job['plan']['source_data_id'], plan_id=digest(job['plan']), clip_indices=tokens)
    if digest(identity) != complete['cache_id']:
        raise ContractError('Cache identity mismatch')
    rows = []
    for token in tokens:
        sample = by_id[token['id']]
        path = media_path(cache, token['path'])
        if file_hash(path) != token['sha256']:
            raise ContractError('Frame index changed')
        index = unseal(read(path))
        h = hashlib.sha256()
        count = 0
        for frame in index['frames']:
            if sample['status'] == 'prepared':
                if frame['status'] != 'ok':
                    continue
                h.update(bytes.fromhex(frame['output']['sha256']))
                count += 1
            else:
                h.update(bytes.fromhex(frame['source_sha256']))
        if sample['status'] == 'prepared':
            if (sample['output']['index_path'] != token['path'] or sample['output']['index_sha256'] != token['sha256']
                    or sample['output']['frames'] != count):
                raise ContractError('Prepared descriptor mismatch')
        descriptor = dict(status=sample['status'], reason=sample['reason'], index_path=token['path'],
                          index_sha256=token['sha256'], frames=count, content_sha256=h.hexdigest())
        rows.append(dict({k: sample[k] for k in ('id', 'split', 'label', 'group')}, input=descriptor))
    dfew = job['manifest']['schema'] == 'ferrep.dataset.v3'
    manifest = validate_prepared(dict(schema='ferrep.dataset.v4', name=job['manifest']['name'], input_kind=KIND,
                                      classes=job['manifest']['classes'], samples=rows,
                                      source_data_id=identity['source_data_id'], plan_id=identity['plan_id'],
                                      cache_id=complete['cache_id'],
                                      group_semantics='actor_movie_unknown' if dfew else 'known_subject'))
    proof = dict(cache_id=complete['cache_id'], plan_id=identity['plan_id'],
                 source_data_id=identity['source_data_id'],
                 receipt_sha256=file_hash(cache / 'receipt.json'), charged_seconds=receipt['charged_seconds'],
                 attempts=receipt['attempts'], environment=receipt['environment'])
    validate_proof(proof)
    return manifest, proof


def validate_proof(value):
    keys(value, ['cache_id', 'plan_id', 'source_data_id', 'receipt_sha256', 'charged_seconds', 'attempts',
                 'environment'], 'preparation cost provenance')
    for k in ('cache_id', 'plan_id', 'source_data_id', 'receipt_sha256'):
        sha256_string(value[k])
    finite_seconds(value['charged_seconds'])
    attempts = value['attempts']
    if not isinstance(attempts, list) or not attempts:
        raise ContractError('Preparation attempts required')
    seen = set()
    for attempt in attempts:
        keys(attempt, ['id', 'status', 'elapsed_seconds'], 'preparation attempt')
        if not isinstance(attempt['id'], str) or not attempt['id'] or attempt['id'] in seen:
            raise ContractError('Repeated/invalid attempt')
        seen.add(attempt['id'])
        if attempt['status'] not in ('failed', 'interrupted', 'complete'):
            raise ContractError('Open preparation attempt')
        finite_seconds(attempt['elapsed_seconds'])
    if attempts[-1]['status'] != 'complete' or sum(a['elapsed_seconds'] for a in attempts) != value['charged_seconds']:
        raise ContractError('Preparation charge mismatch')
    if not isinstance(value['environment'], dict) or not value['environment']:
        raise ContractError('Missing preparation environment')
    return value


def runtime_rows(manifest, cache):
    root = Path(cache).resolve(strict=True)
    result = []
    for row in manifest['samples']:
        data = row['input']
        descriptor = dict(data)
        if data['status'] == 'prepared':
            descriptor = dict(kind='ordered-rgb-frames-v1', cache_root=str(root),
                              index_path=str(media_path(root, data['index_path'])),
                              index_sha256=data['index_sha256'], frames=data['frames'])
        result.append(dict(row, input=descriptor))
    return result


def coverage(manifest, split):
    rows = [r for r in manifest['samples'] if r['split'] == split]
    usable = [r for r in rows if r['input']['status'] == 'prepared']
    return dict(total=len(rows), usable=len(usable), rejected=len(rows) - len(usable),
                usable_frames=sum(r['input']['frames'] for r in usable),
                ids_sha256=digest(sorted(r['id'] for r in usable)))
