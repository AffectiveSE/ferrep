"""RAVDESS speech importer with explicit actor splits."""
import json
import os
import re
import subprocess
import time
from collections import Counter
from importlib.resources import files
from pathlib import Path
from . import __version__
from .media import fingerprint, media_path, probe_video, summary, validate_video_manifest, video_manifest_identity
from .resources import require_preparation, snapshot
from .storage import ContractError, digest, file_hash, integer, keys, seal, write

EMOTIONS = {'01': 'neutral', '02': 'calm', '03': 'happy', '04': 'sad', '05': 'angry',
            '06': 'fear', '07': 'disgust', '08': 'surprise'}
PARTITIONS = ('train', 'validation', 'test')


def builtin_profile():
    return json.loads(files('ferrep').joinpath('profiles/ravdess-benchmark24.json').read_text(encoding='utf-8'))


def validate_profile(profile):
    keys(profile, ['schema', 'id', 'modality', 'vocal_channel', 'classes', 'emotion_to_label', 'actors', 'origin'],
         'RAVDESS profile')
    if profile['schema'] != 'ferrep.ravdess-profile.v1' or not isinstance(profile['id'], str) or not profile['id']:
        raise ContractError('Invalid RAVDESS profile')
    if profile['modality'] not in ('01', '02') or profile['vocal_channel'] != '01':
        raise ContractError('RAVDESS importer supports one explicit AV/VO speech modality')
    classes, mapping = profile['classes'], profile['emotion_to_label']
    if (not isinstance(classes, list) or len(classes) < 2
            or any(not isinstance(c, str) for c in classes) or len(set(classes)) != len(classes)):
        raise ContractError('Invalid RAVDESS class map')
    if not isinstance(mapping, dict) or len(mapping) != len(classes):
        raise ContractError('Invalid emotion map')
    for code, label in mapping.items():
        integer(label, 0, 'emotion label')
        if code not in EMOTIONS or label >= len(classes) or classes[label] != EMOTIONS[code]:
            raise ContractError('Emotion code/label/name mismatch')
    if set(mapping.values()) != set(range(len(classes))):
        raise ContractError('Emotion map must cover each class exactly once')
    keys(profile['actors'], PARTITIONS, 'actor split')
    seen = set()
    for split in PARTITIONS:
        actors = profile['actors'][split]
        if not isinstance(actors, list) or not actors:
            raise ContractError('Each split needs an explicit actor list')
        for actor in actors:
            integer(actor, 1, 'actor')
            if actor > 24 or actor in seen:
                raise ContractError('Invalid, repeated or overlapping actor')
            seen.add(actor)
    if not isinstance(profile['origin'], dict):
        raise ContractError('Profile origin must be a JSON object')
    if profile['id'] == 'benchmark24-ravdess6' and profile != builtin_profile():
        raise ContractError('Modified profile must use a new name, not benchmark24-ravdess6')
    return profile


def parse_filename(filename):
    match = re.fullmatch(r'(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})-(\d{2})\.mp4', filename)
    if not match:
        raise ContractError('Invalid RAVDESS video filename: ' + filename)
    modality, channel, emotion, intensity, statement, repetition, actor = match.groups()
    if (modality not in ('01', '02') or channel not in ('01', '02') or emotion not in EMOTIONS
            or intensity not in ('01', '02') or statement not in ('01', '02')
            or repetition not in ('01', '02') or not 1 <= int(actor) <= 24
            or (emotion == '01' and intensity != '01')):
        raise ContractError('Invalid RAVDESS filename fields: ' + filename)
    return dict(modality=modality, channel=channel, emotion=emotion, intensity=intensity,
                statement=statement, repetition=repetition, actor=int(actor))


def expected_samples(profile):
    validate_profile(profile)
    expected = {}
    for split, actors in profile['actors'].items():
        for actor in actors:
            for emotion, label in profile['emotion_to_label'].items():
                for intensity in (('01',) if emotion == '01' else ('01', '02')):
                    for statement in ('01', '02'):
                        for repetition in ('01', '02'):
                            stem = '-'.join((profile['modality'], '01', emotion, intensity,
                                             statement, repetition, f'{actor:02d}'))
                            expected[stem + '.mp4'] = dict(id='RAVDESS:' + stem, split=split,
                                                           label=label, group=f'RAVDESS:{actor:02d}')
    return expected


def import_ravdess(root, output, *, profile=None, ffprobe=None, progress=None):
    require_preparation()
    started = time.monotonic()
    root, output = Path(root).resolve(strict=True), Path(output).resolve()
    if not root.is_dir() or output == root or output.is_relative_to(root) or root.is_relative_to(output):
        raise ContractError('Use a data directory and a separate output directory outside it')
    profile = validate_profile(profile if profile is not None else builtin_profile())
    expected = expected_samples(profile)
    output.mkdir(parents=True, exist_ok=False)
    try:
        found, excluded = {}, []
        for folder, directories, filenames in os.walk(root, followlinks=False):
            directories.sort()
            for name in sorted(directories + filenames):
                path = Path(folder) / name
                if path.is_symlink():
                    raise ContractError('Symlink found in dataset: ' + str(path.relative_to(root)))
            for filename in sorted(filenames):
                relative = (Path(folder) / filename).relative_to(root).as_posix()
                if Path(filename).suffix.lower() != '.mp4':
                    excluded.append(dict(path=relative, reason='not_mp4'))
                    continue
                parsed = parse_filename(filename)
                for component in Path(relative).parts[:-1]:
                    if re.fullmatch(r'Actor_\d{2}', component) and int(component[6:]) != parsed['actor']:
                        raise ContractError('Actor directory disagrees with filename: ' + relative)
                if filename not in expected:
                    if parsed['channel'] != '01':
                        reason = 'song_not_selected'
                    elif parsed['modality'] != profile['modality']:
                        reason = 'other_modality'
                    elif parsed['emotion'] not in profile['emotion_to_label']:
                        reason = 'emotion_not_selected'
                    else:
                        reason = 'actor_not_selected'
                    excluded.append(dict(path=relative, reason=reason))
                    continue
                if filename in found:
                    raise ContractError('Duplicate RAVDESS recording filename: ' + filename)
                found[filename] = relative
        missing = sorted(set(expected) - set(found))
        if missing:
            raise ContractError(f'Missing {len(missing)} required recordings; first: {missing[:5]}')
        samples, probes = [], {}
        for index, filename in enumerate(sorted(expected), 1):
            row = expected[filename]
            path = media_path(root, found[filename])
            info = fingerprint(path)
            samples.append(dict(row, input=dict(path=found[filename], media_type='video/mp4', **info)))
            if ffprobe:
                probes[row['id']] = probe_video(path, ffprobe)
            if progress:
                progress(index, len(expected))
        manifest = validate_video_manifest(dict(schema='ferrep.dataset.v2', name=profile['id'],
                                                input_kind='video-file-v1', classes=profile['classes'],
                                                samples=samples))
        version = None
        if ffprobe:
            try:
                proc = subprocess.run([str(ffprobe), '-version'], capture_output=True,
                                      text=True, check=True, timeout=15)
                version = proc.stdout.splitlines()[0]
            except (OSError, IndexError, subprocess.SubprocessError) as error:
                raise ContractError('Cannot record ffprobe version') from error
        sources = (Path(__file__), Path(__file__).with_name('media.py'))
        receipt = dict(schema='ferrep.import-receipt.v1', status='imported', dataset='RAVDESS',
                       profile=profile, profile_id=digest(profile), data_id=digest(video_manifest_identity(manifest)),
                       manifest_sha256=digest(manifest),
                       importer=dict(version=__version__, source_sha256={p.name: file_hash(p) for p in sources}),
                       summary=summary(manifest), excluded=excluded,
                       excluded_counts=dict(Counter(r['reason'] for r in excluded)),
                       video_metadata_checked=bool(ffprobe), ffprobe_version=version, probes=probes,
                       full_decode_checked=False, face_preparation_performed=False, audio_used=False,
                       training_ready=False, elapsed_seconds=time.monotonic() - started, resources=snapshot(),
                       identity_note='File-byte hashes, not decoded visual-sequence hashes; '
                                     'no claim of publisher authenticity.',
                       cost_note='Import measurement only; not a training protocol '
                                 'or the full Benchmark24 preparation cost.')
        write(output / 'manifest.json', manifest)
        write(output / 'receipt.json', seal(receipt))
        write(output / 'status.json', dict(status='imported', data_id=receipt['data_id'],
                                           clips=len(samples), training_ready=False))
        return receipt
    except Exception as error:
        write(output / 'status.json', dict(status='failed', error=str(error),
                                           elapsed_seconds=time.monotonic() - started), replace=True)
        raise
