"""CREMA-D importer with explicit sentence and actor selection."""
import json
import os
import re
import time
from collections import Counter
from importlib.resources import files
from pathlib import Path
from . import __version__
from .media import fingerprint, media_path, probe_video, summary, validate_video_manifest, video_manifest_identity
from .resources import require_preparation, snapshot
from .storage import ContractError, digest, file_hash, integer, keys, seal, write

EMOTIONS = {'NEU': 'neutral', 'HAP': 'happy', 'SAD': 'sad', 'ANG': 'angry', 'FEA': 'fear', 'DIS': 'disgust'}
SENTENCES = {'IEO', 'TIE', 'IOM', 'IWW', 'TAI', 'MTI', 'IWL', 'ITH', 'DFA', 'ITS', 'TSI', 'WSI'}


def builtin_profile():
    return json.loads(files('ferrep').joinpath('profiles/cremad-benchmark24.json').read_text())


def validate_profile(p):
    keys(p, ['schema', 'id', 'classes', 'emotion_to_label', 'sentences', 'intensity', 'actors', 'origin'],
         'CREMA-D profile')
    if p['schema'] != 'ferrep.cremad-profile.v1' or not isinstance(p['id'], str) or not p['id']:
        raise ContractError('Invalid CREMA-D profile')
    if p['intensity'] != 'XX':
        raise ContractError('This importer supports the explicit XX cohort only')
    if (not isinstance(p['sentences'], list) or not p['sentences']
            or len(set(p['sentences'])) != len(p['sentences']) or not set(p['sentences']) <= SENTENCES):
        raise ContractError('Invalid sentence selection')
    classes, mapping = p['classes'], p['emotion_to_label']
    if (not isinstance(classes, list) or len(classes) < 2 or len(set(classes)) != len(classes)
            or not isinstance(mapping, dict) or len(mapping) != len(classes)):
        raise ContractError('Invalid class map')
    for code, label in mapping.items():
        integer(label, 0, 'label')
        if code not in EMOTIONS or label >= len(classes) or classes[label] != EMOTIONS[code]:
            raise ContractError('Emotion code/label/name mismatch')
    if set(mapping.values()) != set(range(len(classes))):
        raise ContractError('Class coverage mismatch')
    keys(p['actors'], ['train', 'validation', 'test'], 'actor split')
    seen = set()
    for actors in p['actors'].values():
        if not isinstance(actors, list) or not actors:
            raise ContractError('Each split needs actors')
        for actor in actors:
            integer(actor, 1001, 'actor')
            if actor > 1091 or actor in seen:
                raise ContractError('Invalid or overlapping actors')
            seen.add(actor)
    if not isinstance(p['origin'], dict):
        raise ContractError('Invalid profile origin')
    if p['id'] == 'benchmark24-cremad6' and p != builtin_profile():
        raise ContractError('Changed profile requires a new name')
    return p


def parse_filename(name):
    match = re.fullmatch(r'(\d{4})_([A-Z]{3})_([A-Z]{3})_(XX|LO|MD|HI)\.flv', name)
    if not match:
        raise ContractError('Invalid CREMA-D filename: ' + name)
    actor, sentence, emotion, intensity = match.groups()
    if not 1001 <= int(actor) <= 1091 or sentence not in SENTENCES or emotion not in EMOTIONS:
        raise ContractError('Invalid CREMA-D filename fields: ' + name)
    return dict(actor=int(actor), sentence=sentence, emotion=emotion, intensity=intensity)


def expected_samples(profile):
    validate_profile(profile)
    return {f'{actor}_{sentence}_{emotion}_XX.flv': dict(
        id=f'CREMA-D:{actor}_{sentence}_{emotion}_XX', split=split, label=label, group=f'CREMA-D:{actor}')
        for split, actors in profile['actors'].items() for actor in actors
        for sentence in profile['sentences'] for emotion, label in profile['emotion_to_label'].items()}


def import_cremad(root, output, *, profile=None, ffprobe=None, progress=None):
    require_preparation()
    started = time.monotonic()
    root, output = Path(root).resolve(strict=True), Path(output).resolve()
    if not root.is_dir() or output.is_relative_to(root) or root.is_relative_to(output):
        raise ContractError('Use separate input and output directories')
    profile = validate_profile(profile if profile is not None else builtin_profile())
    expected = expected_samples(profile)
    output.mkdir(parents=True, exist_ok=False)
    try:
        found, excluded = {}, []
        for folder, dirs, names in os.walk(root, followlinks=False):
            dirs.sort()
            for name in sorted(dirs + names):
                if (Path(folder) / name).is_symlink():
                    raise ContractError('Media symlinks are not supported')
            for name in sorted(names):
                relative = (Path(folder) / name).relative_to(root).as_posix()
                if Path(name).suffix.lower() != '.flv':
                    excluded.append(dict(path=relative, reason='not_flv'))
                    continue
                parsed = parse_filename(name)
                if name not in expected:
                    if parsed['intensity'] != profile['intensity']:
                        reason = 'intensity_not_selected'
                    elif parsed['sentence'] not in profile['sentences']:
                        reason = 'sentence_not_selected'
                    elif parsed['emotion'] not in profile['emotion_to_label']:
                        reason = 'emotion_not_selected'
                    else:
                        reason = 'actor_not_selected'
                    excluded.append(dict(path=relative, reason=reason))
                    continue
                if name in found:
                    raise ContractError('Duplicate CREMA-D recording filename: ' + name)
                found[name] = relative
        missing = sorted(set(expected) - set(found))
        if missing:
            raise ContractError(f'Missing {len(missing)} required recordings; first: {missing[:5]}')
        rows, probes = [], {}
        for index, name in enumerate(sorted(expected), 1):
            path = media_path(root, found[name])
            with path.open('rb') as stream:
                if stream.read(80).startswith(b'version https://git-lfs.github.com/spec/'):
                    raise ContractError('Git LFS pointer is not a video: ' + found[name])
            info = fingerprint(path)
            row = dict(expected[name], input=dict(path=found[name], media_type='video/x-flv', **info))
            rows.append(row)
            if ffprobe:
                probes[row['id']] = probe_video(path, ffprobe)
            if progress:
                progress(index, len(expected))
        manifest = validate_video_manifest(dict(schema='ferrep.dataset.v2', name=profile['id'],
                                                input_kind='video-file-v1', classes=profile['classes'], samples=rows))
        receipt = dict(schema='ferrep.import-receipt.v1', status='imported', dataset='CREMA-D',
                       profile=profile, profile_id=digest(profile), data_id=digest(video_manifest_identity(manifest)),
                       manifest_sha256=digest(manifest),
                       importer=dict(version=__version__, source_sha256=file_hash(__file__)),
                       summary=summary(manifest), excluded=excluded,
                       excluded_counts=dict(Counter(r['reason'] for r in excluded)),
                       video_metadata_checked=bool(ffprobe), probes=probes, full_decode_checked=False,
                       face_preparation_performed=False, audio_used=False, training_ready=False,
                       elapsed_seconds=time.monotonic() - started, resources=snapshot(),
                       cost_note='Import only; not full preparation or training cost')
        write(output / 'manifest.json', manifest)
        write(output / 'receipt.json', seal(receipt))
        write(output / 'status.json', dict(status='imported', clips=len(rows), training_ready=False))
        return receipt
    except Exception as error:
        write(output / 'status.json', dict(status='failed', error=str(error),
                                           elapsed_seconds=time.monotonic() - started), replace=True)
        raise
