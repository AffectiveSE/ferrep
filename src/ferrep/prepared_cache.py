"""Verification of prepared frame indices and images."""
import hashlib
import math
import time
from pathlib import Path
from .contracts import validate_manifest
from .frame_backend import clip_key, image_info, source_id
from .media import fingerprint, media_path, sha256_string
from .preparation import validate_plan, validate_receipt
from .resources import require_preparation, require_profile
from .storage import ContractError, digest, file_hash, integer, keys, read, unseal


def tick(deadline):
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError('Preparation time budget exhausted')


def verify_clip(root, row, plan, *, deadline=None, decode_images=True):
    tick(deadline)
    root = Path(root)
    key = clip_key(row)
    relative = f'clips/{key}/index.json'
    path = media_path(root, relative)
    index = unseal(read(path))
    keys(index, ['schema', 'id', 'source_id', 'plan_id', 'frames'], 'frame index')
    if (index['schema'] != 'ferrep.frame-index.v1' or index['id'] != row['id']
            or index['source_id'] != source_id(row) or index['plan_id'] != digest(plan)):
        raise ContractError('Frame index belongs to different source or plan')
    if not isinstance(index['frames'], list) or not 0 < len(index['frames']) <= 10000:
        raise ContractError('Invalid frame index length')
    previous = -1
    last_time = -math.inf
    seen = set()
    usable = 0
    output_hash = hashlib.sha256()
    source_hash = hashlib.sha256()
    is_video = plan['source_kind'] == 'video-file-v1'
    for position, frame in enumerate(index['frames']):
        tick(deadline)
        keys(frame, ['source_ordinal', 'timestamp', 'source_sha256',
             'status', 'reason', 'detector', 'output'], 'frame record')
        ordinal = frame['source_ordinal']
        integer(ordinal, 0, 'source ordinal')
        if ordinal <= previous or (is_video and ordinal != position):
            raise ContractError('Invalid source frame order')
        previous = ordinal
        stamp = frame['timestamp']
        if is_video:
            if type(stamp) not in (int, float) or not math.isfinite(stamp) or stamp < last_time:
                raise ContractError('Invalid timestamp order')
            last_time = stamp
        elif stamp is not None:
            raise ContractError('Provided frames have no measured video timestamps')
        sha256_string(frame['source_sha256'])
        source_hash.update(bytes.fromhex(frame['source_sha256']))
        if not isinstance(frame['detector'], str) or not frame['detector']:
            raise ContractError('Missing detector provenance')
        if frame['status'] == 'no_face':
            if (not is_video or frame['output'] is not None
                    or not isinstance(frame['reason'], str) or not frame['reason']):
                raise ContractError('Invalid no-face record')
            continue
        if frame['status'] != 'ok' or frame['reason'] is not None:
            raise ContractError('Invalid prepared frame status')
        data = frame['output']
        keys(data, ['path', 'bytes', 'sha256', 'width', 'height', 'color_space'], 'frame output')
        if not data['path'].startswith(f'clips/{key}/') or data['path'] in seen:
            raise ContractError('Invalid/repeated output path')
        seen.add(data['path'])
        image_path = media_path(root, data['path'])
        if decode_images:
            actual = image_info(image_path)
        else:
            if (data['width'], data['height'], data['color_space']) not in ((224, 224, 'RGB'), (256, 256, 'RGB')):
                raise ContractError('Invalid committed image shape')
            actual = dict(width=data['width'], height=data['height'], color_space='RGB', **fingerprint(image_path))
        if actual != {k: v for k, v in data.items() if k != 'path'}:
            raise ContractError('Prepared JPEG bytes or dimensions changed')
        if is_video and (actual['width'], actual['height']) != (224, 224):
            raise ContractError('Wrong face chip dimensions')
        if not is_video and data['sha256'] != frame['source_sha256']:
            raise ContractError('Provided JPEG was transformed')
        usable += 1
        output_hash.update(bytes.fromhex(data['sha256']))
    if not is_video:
        if len(index['frames']) != row['input']['frames']:
            raise ContractError('Missing provided frames')
        known = row['input']['content_sha256']
        if known is not None and source_hash.hexdigest() != known:
            raise ContractError('Changed known source sequence')
    token = dict(id=row['id'], path=relative, sha256=file_hash(path))
    sample = {k: row[k] for k in ('id', 'split', 'label', 'group')}
    if usable:
        sample.update(status='prepared', reason=None,
                      output=dict(index_path=relative, index_sha256=token['sha256'], frames=usable,
                                  color_space='RGB', source_order_preserved=True))
    else:
        sample.update(status='rejected', reason='all_frames_no_face', output=None)
    return dict(token=token, sample=sample, frames=usable, source_frames=len(index['frames']),
                source_content_sha256=source_hash.hexdigest(),
                content_sha256=output_hash.hexdigest() if usable else None)


def verify_indices(root, manifest, plan, *, allow_partial=False, deadline=None, decode_images=True):
    manifest = validate_manifest(manifest)
    validate_plan(plan, manifest)
    infos = []
    content = {}
    source = {}
    for row in manifest['samples']:
        tick(deadline)
        path = Path(root) / 'clips' / clip_key(row) / 'index.json'
        if allow_partial and not path.exists():
            continue
        info = verify_clip(root, row, plan, deadline=deadline, decode_images=decode_images)
        for table, value in ((content, info['content_sha256']), (source, info['source_content_sha256'])):
            if value is not None and table.setdefault(value, row['split']) != row['split']:
                raise ContractError('Exact sequence content crosses prepared splits')
        infos.append(info)
    return infos


def verify_cache(output, *, decode_images=True, resource_profile=None, preparation_mode=False):
    if preparation_mode:
        require_preparation()
    else:
        require_profile(resource_profile)
    started = time.monotonic()
    root = Path(output).resolve(strict=True)
    job = unseal(read(media_path(root, 'job.json')))
    complete = unseal(read(media_path(root, 'cache.json')))
    receipt = read(media_path(root, 'receipt.json'))
    validate_receipt(receipt, job['plan'], job['manifest'])
    if complete['job_id'] != job['job_id'] or complete['receipt_sha256'] != file_hash(root / 'receipt.json'):
        raise ContractError('Cache receipt identity mismatch')
    infos = verify_indices(root, job['manifest'], job['plan'], decode_images=decode_images)
    tokens = [v['token'] for v in infos]
    if complete['clip_indices'] != tokens or receipt['samples'] != [v['sample'] for v in infos]:
        raise ContractError('Cache inventory/sample receipt mismatch')
    identity = dict(source_data_id=job['plan']['source_data_id'], plan_id=digest(job['plan']), clip_indices=tokens)
    if complete['cache_id'] != digest(identity):
        raise ContractError('Cache identity mismatch')
    return dict(status='cache_verified', cache_id=complete['cache_id'], clips=len(infos),
                usable_frames=sum(i['frames'] for i in infos), source_frames=sum(i['source_frames'] for i in infos),
                rejected_clips=sum(i['sample']['status'] == 'rejected' for i in infos),
                charged_preparation_seconds=receipt['charged_seconds'], verification_seconds=time.monotonic() - started,
                all_prepared_files_verified=True, images_decoded_this_check=decode_images,
                model_execution_performed=False)
