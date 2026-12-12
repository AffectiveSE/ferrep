"""DFEW fold 1 importer; reads the original archives without extracting them."""
import csv
import hashlib
import io
import json
import math
import random
import re
import stat
import time
from collections import defaultdict
from importlib.resources import files
from pathlib import Path
from zipfile import ZipFile
from . import __version__
from .media import fingerprint, media_path, relative_path
from .resources import require_preparation, snapshot
from .sequences import sequence_identity, sequence_summary, validate_sequences
from .storage import ContractError, digest, file_hash, seal, write


def builtin_profile():
    return json.loads(files('ferrep').joinpath('profiles/dfew-benchmark24.json').read_text())


def inspect_zip(archive):
    seen = set()
    if len(archive.infolist()) > 250000:
        raise ContractError('Archive member-count limit exceeded')
    for item in archive.infolist():
        relative_path(item.filename[:-1] if item.is_dir() else item.filename)
        if item.filename in seen or stat.S_ISLNK(item.external_attr >> 16):
            raise ContractError('Duplicate or symlink ZIP member')
        seen.add(item.filename)
        if not item.is_dir() and not 0 < item.file_size <= 8 * 1024 ** 2:
            raise ContractError('ZIP member empty or exceeds 8 MiB limit')


def split_rows(root, password, profile):
    official = {}
    for split in ('train', 'test'):
        name = f'{split}(single-labeled)'
        path = media_path(root, f'EmoLabel_DataSplit/{name}.zip')
        with ZipFile(path) as archive:
            inspect_zip(archive)
            content = archive.read(f'{name}/set_{profile["fold"]}.csv', pwd=password)
        reader = csv.DictReader(io.StringIO(content.decode('utf-8-sig')))
        if reader.fieldnames != ['video_name', 'label']:
            raise ContractError('Unexpected DFEW CSV schema')
        pairs = []
        for row in reader:
            if set(row) != {'video_name', 'label'} or None in row.values():
                raise ContractError('Malformed DFEW CSV row')
            ident, label = int(row['video_name']), profile['label_map'][row['label']]
            if not 1 <= ident <= 99999:
                raise ContractError('Invalid DFEW ID')
            pairs.append((ident, label))
        if len(dict(pairs)) != len(pairs):
            raise ContractError('Duplicate DFEW ID in split')
        official[split] = dict(pairs)
    if set(official['train']) & set(official['test']):
        raise ContractError('Official split overlap')
    validation = set()
    for label in range(len(profile['classes'])):
        ids = sorted(i for i, y in official['train'].items() if y == label)
        if len(ids) < 2 or label not in official['test'].values():
            raise ContractError('Missing class')
        random.Random(f'{profile["seed"]}:DFEW:{profile["fold"]}:{label}').shuffle(ids)
        n = max(1, min(len(ids) - 1, math.floor(len(ids) * profile['validation_fraction'] + .5)))
        validation.update(ids[:n])
    return {i: dict(id=f'DFEW:{i:05d}', label=y, group=None,
                    split='validation' if part == 'train' and i in validation else part)
            for part, labels in official.items() for i, y in labels.items()}


def frame_groups(archive, top):
    inspect_zip(archive)
    groups = defaultdict(list)
    for item in archive.infolist():
        if item.is_dir():
            if item.filename.split('/')[0] != top:
                raise ContractError('Unexpected ZIP directory')
            continue
        match = re.fullmatch(re.escape(top) + r'/(\d{5})/\1_(\d+)\.jpg', item.filename)
        if not match:
            raise ContractError('Unexpected DFEW frame path')
        ident, ordinal = map(int, match.groups())
        groups[ident].append((ordinal, item.filename, item.file_size, item.CRC))
    for members in groups.values():
        members.sort()
        ordinals = [m[0] for m in members]
        if len(set(ordinals)) != len(ordinals):
            raise ContractError('Duplicate frame ordinals')
    if not groups:
        raise ContractError('Empty frame archive')
    return groups


def content_hash(archive, members, password):
    h = hashlib.sha256()
    for _, name, size, _ in members:
        frame = hashlib.sha256()
        count = 0
        with archive.open(name, pwd=password) as stream:
            for block in iter(lambda: stream.read(65536), b''):
                count += len(block)
                if count > size:
                    raise ContractError('Expanded ZIP member exceeds declared size')
                frame.update(block)
        if count != size:
            raise ContractError('ZIP size mismatch')
        h.update(frame.digest())
    return h.hexdigest()


def import_dfew(root, output, *, password, progress=None):
    require_preparation()
    started = time.monotonic()
    root, output = Path(root).resolve(strict=True), Path(output).resolve()
    if not root.is_dir() or output.is_relative_to(root) or root.is_relative_to(output):
        raise ContractError('Use separate input/output directories')
    if not isinstance(password, bytes) or not password:
        raise ContractError('DFEW password required')
    profile = builtin_profile()
    output.mkdir(parents=True, exist_ok=False)
    try:
        archives = {}
        for index, (relative, wanted) in enumerate(profile['archive_sha256'].items(), 1):
            info = fingerprint(media_path(root, relative))
            if info['sha256'] != wanted:
                raise ContractError('Pinned DFEW archive hash mismatch: ' + relative)
            archives[relative] = dict(path=relative, **info)
            if progress:
                progress(index, len(profile['archive_sha256']))
        rows = split_rows(root, password, profile)
        if len(rows) != profile['expected_clips']:
            raise ContractError('Unexpected official cohort size')
        indices, candidates, ignored, gaps = {}, defaultdict(list), [], []
        for number in range(1, 12):
            top = f'clip_224x224_part_{number}'
            relative = f'Clip/{top}.zip'
            with ZipFile(media_path(root, relative)) as archive:
                groups = frame_groups(archive, top)
                for ident, members in groups.items():
                    if ident not in rows:
                        ignored.append(ident)
                        continue
                    if ident in indices:
                        raise ContractError('Clip occurs in multiple archives')
                    if members[-1][0] - members[0][0] + 1 != len(members):
                        gaps.append(dict(id=rows[ident]['id'], first_ordinal=members[0][0],
                                         last_ordinal=members[-1][0], frames=len(members)))
                    indices[ident] = dict(archive=relative, directory=f'{top}/{ident:05d}', frames=len(members),
                                          index_sha256=digest(members), content_sha256=None)
                    candidates[digest([(m[2], m[3]) for m in members])].append(ident)
            del groups
            if progress:
                progress(number, 11)
        if set(indices) != set(rows):
            raise ContractError('Missing official frame sequences')
        candidate_ids = {i for ids in candidates.values() if len(ids) > 1 for i in ids}
        # Equal CRCs are only a hint, so compare the actual frame bytes.
        checked_frames = 0
        for relative in sorted({indices[i]['archive'] for i in candidate_ids}):
            top = Path(relative).stem
            with ZipFile(media_path(root, relative)) as archive:
                groups = frame_groups(archive, top)
                for ident in sorted(candidate_ids & groups.keys()):
                    indices[ident]['content_sha256'] = content_hash(archive, groups[ident], password)
                    checked_frames += len(groups[ident])
            del groups
        excluded = []
        for exclusion in profile['duplicate_exclusions']:
            ident, ref = exclusion['id'], exclusion['reference_id']
            if (rows[ident]['split'] != exclusion['original_partition']
                    or rows[ref]['split'] != exclusion['reference_partition']):
                raise ContractError('Duplicate exclusion partition mismatch')
            for i in (ident, ref):
                if (indices[i]['frames'] != exclusion['frames']
                        or indices[i]['content_sha256'] != exclusion['content_sha256']):
                    raise ContractError('Duplicate exclusion content mismatch')
            excluded.append(dict(rows[ident], input=indices[ident], reason=exclusion['reason']))
        excluded_ids = {r['id'] for r in excluded}
        samples = [dict(row, input=indices[i]) for i, row in sorted(rows.items()) if row['id'] not in excluded_ids]
        manifest = validate_sequences(dict(schema='ferrep.dataset.v3', name=profile['id'],
                                           input_kind='aligned-jpeg-zip-v1', classes=profile['classes'],
                                           group_semantics='actor_movie_unknown', archives=archives, samples=samples))
        duplicates = defaultdict(list)
        for i in sorted(candidate_ids):
            duplicates[indices[i]['content_sha256']].append(rows[i]['id'])
        receipt = dict(schema='ferrep.import-receipt.v1', status='imported', dataset='DFEW', profile=profile,
                       profile_id=digest(profile), data_id=digest(sequence_identity(manifest)),
                       manifest_sha256=digest(manifest),
                       importer=dict(version=__version__, source_sha256=file_hash(__file__)),
                       summary=sequence_summary(manifest), excluded=excluded,
                       ignored_unlabeled_clip_ids=sorted(ignored), source_ordinal_gaps=gaps,
                       byte_identical_sequence_groups=[v for v in duplicates.values() if len(v) > 1],
                       duplicate_candidate_frames_hashed=checked_frames, all_archives_hash_verified=True,
                       full_decode_checked=False, jpeg_payloads_checked='duplicate_candidates_only',
                       actor_movie_disjointness_verified=False, audio_used=False, training_ready=False,
                       elapsed_seconds=time.monotonic() - started, resources=snapshot(),
                       cost_note='Import and candidate duplicate audit only; '
                                 'extraction/image decode/model preparation not performed')
        write(output / 'manifest.json', manifest)
        write(output / 'receipt.json', seal(receipt))
        write(output / 'status.json', dict(status='imported', clips=len(manifest['samples']), training_ready=False))
        return receipt
    except Exception:
        # The error text may contain the password, so it is not saved.
        write(output / 'status.json', dict(status='failed', elapsed_seconds=time.monotonic() - started), replace=True)
        raise


def verify_archives(manifest, root, *, progress=None):
    require_preparation()
    manifest = validate_sequences(manifest)
    started = time.monotonic()
    for index, archive in enumerate(manifest['archives'].values(), 1):
        if fingerprint(media_path(root, archive['path'])) != {k: archive[k] for k in ('bytes', 'sha256')}:
            raise ContractError('Archive bytes changed: ' + archive['path'])
        if progress:
            progress(index, len(manifest['archives']))
    return dict(status='archives_verified', data_id=digest(sequence_identity(manifest)),
                archive_files_verified=True, sequence_indices_recomputed=False, full_decode_checked=False,
                elapsed_seconds=time.monotonic() - started, **sequence_summary(manifest))
