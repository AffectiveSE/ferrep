"""Manifests of ordered JPEG sequences stored in ZIP archives."""
from collections import Counter
from .media import relative_path, sha256_string
from .storage import ContractError, integer, keys


def sequence_identity(value):
    # Archive paths are not part of the data identity.
    archives = {k: {f: v for f, v in a.items() if f != 'path'} for k, a in value['archives'].items()}
    return dict(value, archives=archives, samples=sorted(value['samples'], key=lambda r: r['id']))


def validate_sequences(value):
    keys(value, ['schema', 'name', 'input_kind', 'classes', 'group_semantics', 'archives', 'samples'],
         'sequence manifest')
    if (value['schema'] != 'ferrep.dataset.v3' or value['input_kind'] != 'aligned-jpeg-zip-v1'
            or value['group_semantics'] != 'actor_movie_unknown'):
        raise ContractError('Unsupported sequence manifest/group semantics')
    if not isinstance(value['name'], str) or not value['name']:
        raise ContractError('Dataset name required')
    classes = value['classes']
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(c, str) or not c for c in classes) or len(set(classes)) != len(classes)):
        raise ContractError('Invalid classes')
    archives = value['archives']
    if not isinstance(archives, dict) or not archives:
        raise ContractError('Archive inventory required')
    paths = set()
    for key, archive in archives.items():
        if not isinstance(key, str) or not key:
            raise ContractError('Invalid archive ID')
        keys(archive, ['path', 'sha256', 'bytes'], 'archive')
        relative_path(archive['path'])
        sha256_string(archive['sha256'])
        integer(archive['bytes'], 1, 'archive bytes')
        if archive['path'] in paths:
            raise ContractError('Repeated archive path')
        paths.add(archive['path'])
    if not isinstance(value['samples'], list) or not value['samples']:
        raise ContractError('Empty sequences')
    ids, locations, contents = set(), set(), {}
    support = {s: set() for s in ('train', 'validation', 'test')}
    for row in value['samples']:
        keys(row, ['id', 'split', 'label', 'group', 'input'], 'sequence sample')
        if not isinstance(row['id'], str) or not row['id'] or row['id'] in ids:
            raise ContractError('Invalid or duplicate ID')
        ids.add(row['id'])
        if row['split'] not in support or row['group'] is not None:
            raise ContractError('Unknown actor/movie identity must be null; split must be explicit')
        integer(row['label'], 0, 'label')
        if row['label'] >= len(classes):
            raise ContractError('Label outside classes')
        support[row['split']].add(row['label'])
        data = row['input']
        keys(data, ['archive', 'directory', 'frames', 'index_sha256', 'content_sha256'], 'sequence input')
        if data['archive'] not in archives:
            raise ContractError('Unknown archive')
        relative_path(data['directory'])
        integer(data['frames'], 1, 'frames')
        sha256_string(data['index_sha256'])
        location = (data['archive'], data['directory'])
        if location in locations:
            raise ContractError('Duplicate sequence directory')
        locations.add(location)
        if data['content_sha256'] is not None:
            sha256_string(data['content_sha256'])
            if contents.setdefault(data['content_sha256'], row['split']) != row['split']:
                raise ContractError('Verified identical sequence crosses splits')
    if any(v != set(range(len(classes))) for v in support.values()):
        raise ContractError('Every class must occur in every split')
    return dict(value, samples=sorted(value['samples'], key=lambda r: r['id']))


def sequence_summary(value):
    return dict(clips=len(value['samples']), frames=sum(r['input']['frames'] for r in value['samples']),
                partitions=dict(Counter(r['split'] for r in value['samples'])),
                actor_movie_disjointness_verified=False, archive_count=len(value['archives']))
