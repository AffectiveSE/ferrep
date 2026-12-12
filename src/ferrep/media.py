"""Raw-video manifests and file integrity verification."""
import hashlib
import json
import os
import stat
import subprocess
import time
from collections import defaultdict
from pathlib import Path, PurePosixPath
from .resources import require_preparation
from .storage import ContractError, digest, integer, keys


def sha256_string(value):
    if not isinstance(value, str) or len(value) != 64 or any(c not in '0123456789abcdef' for c in value):
        raise ContractError('Expected lowercase SHA256 digest')


def relative_path(value):
    if (not isinstance(value, str) or not value or '\\' in value or ':' in value or '\x00' in value
            or value.startswith('/') or any(p in ('', '.', '..') for p in value.split('/'))):
        raise ContractError('Media path must be a normalized relative POSIX path')
    return PurePosixPath(value)


def media_path(root, relative):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise ContractError('Media root must be a directory')
    current = root
    for component in relative_path(relative).parts:
        current = current / component
        if current.is_symlink():
            raise ContractError('Media symlinks are not supported: ' + relative)
    resolved = current.resolve(strict=True)
    if not resolved.is_relative_to(root) or not resolved.is_file():
        raise ContractError('Media path escapes root or is not a regular file: ' + relative)
    return resolved


def fingerprint(path):
    h = hashlib.sha256()
    size = 0
    with Path(path).open('rb') as stream:
        before = os.fstat(stream.fileno())
        if not stat.S_ISREG(before.st_mode):
            raise ContractError('Expected regular media file')
        for block in iter(lambda: stream.read(65536), b''):
            h.update(block)
            size += len(block)
        after = os.fstat(stream.fileno())
        if ((before.st_size, before.st_mtime_ns, before.st_ino) != (after.st_size, after.st_mtime_ns, after.st_ino)
                or size != before.st_size):
            raise ContractError('Media changed during hashing: ' + str(path))
        if hasattr(os, 'posix_fadvise'):
            try:
                os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            except OSError:
                pass  # Cache hint only.
    if size == 0:
        raise ContractError('Empty media file: ' + str(path))
    return dict(sha256=h.hexdigest(), bytes=size)


def video_manifest_identity(manifest):
    # File paths are not part of the data identity.
    return dict(manifest, samples=[dict(r, input={k: v for k, v in r['input'].items() if k != 'path'})
                                   for r in sorted(manifest['samples'], key=lambda r: r['id'])])


def validate_video_manifest(value):
    keys(value, ['schema', 'name', 'input_kind', 'classes', 'samples'], 'video manifest')
    if value['schema'] != 'ferrep.dataset.v2' or value['input_kind'] != 'video-file-v1':
        raise ContractError('Unsupported video manifest version or input kind')
    if not isinstance(value['name'], str) or not value['name']:
        raise ContractError('Dataset name required')
    classes = value['classes']
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes)):
        raise ContractError('Invalid class map')
    if not isinstance(value['samples'], list) or not value['samples']:
        raise ContractError('Empty video manifest')
    ids, paths, groups, contents = set(), set(), {}, {}
    support = {s: set() for s in ('train', 'validation', 'test')}
    for row in value['samples']:
        keys(row, ['id', 'split', 'label', 'group', 'input'], 'video sample')
        if not isinstance(row['id'], str) or not row['id'] or row['id'] in ids:
            raise ContractError('Missing or duplicate video ID')
        ids.add(row['id'])
        if row['split'] not in support:
            raise ContractError('Invalid split')
        integer(row['label'], 0, 'label')
        if row['label'] >= len(classes):
            raise ContractError('Label outside class map')
        support[row['split']].add(row['label'])
        if not isinstance(row['group'], str) or not row['group']:
            raise ContractError('This video manifest version requires explicit group IDs')
        data = row['input']
        keys(data, ['path', 'sha256', 'bytes', 'media_type'], 'video input')
        relative_path(data['path'])
        if data['path'] in paths:
            raise ContractError('Multiple samples reference the same media path')
        paths.add(data['path'])
        sha256_string(data['sha256'])
        integer(data['bytes'], 1, 'media bytes')
        if (data['media_type'], PurePosixPath(data['path']).suffix.lower()) not in (
                ('video/mp4', '.mp4'), ('video/x-flv', '.flv')):
            raise ContractError('Video encoding requires matching MP4 or FLV media type')
        for table, token in ((groups, row['group']), (contents, data['sha256'])):
            if table.setdefault(token, row['split']) != row['split']:
                raise ContractError('Group or identical file content crosses splits')
    if any(v != set(range(len(classes))) for v in support.values()):
        raise ContractError('Every class must occur in each split')
    return dict(value, samples=sorted(value['samples'], key=lambda r: r['id']))


def summary(manifest):
    result = {}
    for split in ('train', 'validation', 'test'):
        rows = [r for r in manifest['samples'] if r['split'] == split]
        result[split] = dict(clips=len(rows), groups=len({r['group'] for r in rows}),
                             classes={c: sum(r['label'] == i for r in rows) for i, c in enumerate(manifest['classes'])})
    contents = defaultdict(list)
    for row in manifest['samples']:
        contents[row['input']['sha256']].append(row['id'])
    return dict(partitions=result, clips=len(manifest['samples']),
                bytes=sum(r['input']['bytes'] for r in manifest['samples']),
                identical_file_groups=[v for v in contents.values() if len(v) > 1])


def probe_video(path, executable):
    try:
        proc = subprocess.run([str(executable), '-v', 'error', '-threads', '1',
                               '-select_streams', 'v:0', '-show_entries',
                               'stream=codec_name,width,height,avg_frame_rate,duration,nb_frames',
                               '-of', 'json', str(path)],
                              stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=15, check=True)
        streams = json.loads(proc.stdout)['streams']
    except (OSError, ValueError, KeyError, subprocess.SubprocessError) as error:
        raise ContractError('Video metadata probe failed for ' + str(path)) from error
    if len(streams) != 1 or any(type(streams[0].get(k)) is not int or streams[0][k] <= 0 for k in ('width', 'height')):
        raise ContractError('Missing or invalid video stream: ' + str(path))
    return streams[0]


def verify_files(manifest, root, *, ffprobe=None, progress=None):
    require_preparation()
    started = time.monotonic()
    manifest = validate_video_manifest(manifest)
    probes = {}
    for index, row in enumerate(manifest['samples'], 1):
        data = row['input']
        path = media_path(root, data['path'])
        info = fingerprint(path)
        if info != {k: data[k] for k in ('sha256', 'bytes')}:
            raise ContractError('Media size/hash mismatch: ' + row['id'])
        if ffprobe:
            probes[row['id']] = probe_video(path, ffprobe)
        if progress:
            progress(index, len(manifest['samples']))
    return dict(status='files_verified', data_id=digest(video_manifest_identity(manifest)),
                manifest_sha256=digest(manifest), **summary(manifest), elapsed_seconds=time.monotonic() - started,
                video_metadata_checked=bool(ffprobe), full_decode_checked=False, probes=probes)
