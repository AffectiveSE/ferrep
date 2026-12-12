"""Frame extraction and face alignment for a single clip."""
import hashlib
import json
import math
import os
import shutil
import subprocess
from pathlib import Path
from zipfile import ZipFile
from .contracts import dataset_id
from .media import fingerprint, media_path
from .preparation import validate_plan
from .resources import require_preparation
from .runner import core_identity
from .storage import ContractError, digest, file_hash, read, seal, unseal, write

DETECTORS = ('shape_predictor_5_face_landmarks.dat', 'mmod_human_face_detector.dat')
VIDEO = 'fan-native-jpeg-photometric-v3-passthrough'
DFEW = 'provided-aligned-jpeg-preserved-v1'


def dependencies(kind):
    import PIL
    result = dict(pillow=PIL.__version__)
    if kind == 'video-file-v1':
        import cv2
        import dlib
        import numpy
        result.update(opencv=cv2.__version__, dlib=dlib.__version__, numpy=numpy.__version__)
    return result


def make_plan(manifest, *, ffmpeg=None, ffprobe=None, detectors=None):
    kind = manifest['input_kind']
    artifacts = {}
    if kind == 'video-file-v1':
        if not ffmpeg or not ffprobe or not detectors:
            raise ContractError('Video requires ffmpeg, ffprobe and detector directory')
        tools = [('ffmpeg', ffmpeg), ('ffprobe', ffprobe)] + [(n, media_path(detectors, n)) for n in DETECTORS]
        for name, path in tools:
            artifacts[name] = file_hash(Path(path).resolve(strict=True))
        name = VIDEO
    elif kind == 'aligned-jpeg-zip-v1':
        name = DFEW
    else:
        raise ContractError('Unsupported preparation source')
    video = name == VIDEO
    parameters = dict(dependencies=dependencies(kind), frame_limit_per_clip=10000,
                      maximum_source_pixels=8000000, frame_order='native_source_order',
                      resize='dlib_face_chip_224_padding_0.25' if video else 'none_preserve_224_or_256',
                      photometry='historical_passthrough' if video else 'none',
                      decode='ffmpeg_vsync_0_default_jpeg' if video else 'Pillow_full_RGB_JPEG_load',
                      rejection='skip_no_face_record_all_ordinals; reject_clip_if_all_frames_fail',
                      face_selection='first_detected' if video else 'author_aligned')
    step = dict(name=name, version='1', implementation_sha256=core_identity()['source_sha256'],
                parameters=parameters, artifacts=artifacts)
    return validate_plan(dict(schema='ferrep.preparation-plan.v1', source_data_id=dataset_id(manifest),
                              source_kind=kind, pipeline=[step], output_kind='ordered-rgb-frames-v1', audio_used=False,
                              sample_policy='preserve_all_ids_labels_splits_groups',
                              failure_policy='record_rejection_no_silent_drop',
                              cost_scope='local_sources_to_prepared_inputs',
                              shared_cost_policy='charge_full_to_each_method'), manifest)


def image_info(path):
    from PIL import Image
    with Image.open(path) as im:
        if im.format != 'JPEG' or im.mode != 'RGB' or im.size not in ((224, 224), (256, 256)):
            raise ContractError('Expected prepared RGB JPEG at 224 or 256 pixels')
        im.load()
        return dict(width=im.width, height=im.height, color_space='RGB', **fingerprint(path))


def clip_key(row):
    return digest(row['id'])


def source_id(row):
    # The file path is not part of the clip identity.
    return digest(dict(row, input={k: v for k, v in row['input'].items() if k != 'path'}))


def prepare_clip(row, manifest, plan, root, output, *, ffmpeg=None, ffprobe=None, detectors=None, password=None):
    require_preparation()
    output = Path(output)
    key = clip_key(row)
    final = output / 'clips' / key
    if final.exists():
        raise ContractError('Worker cannot overwrite committed clip')
    stage = output / 'staging' / key
    if stage.is_symlink():
        raise ContractError('Unsafe staging symlink')
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    records = []
    try:
        if manifest['input_kind'] == 'video-file-v1':
            import cv2
            import dlib
            from .native_face import align_bgr
            cv2.setNumThreads(1)
            source = media_path(root, row['input']['path'])
            if fingerprint(source) != {k: row['input'][k] for k in ('sha256', 'bytes')}:
                raise ContractError('Changed video source')
            probe = subprocess.run([str(ffprobe), '-v', 'error', '-threads', '1', '-select_streams', 'v:0',
                                    '-show_entries', 'stream=width,height:frame=best_effort_timestamp_time',
                                    '-of', 'json', str(source)],
                                   capture_output=True, text=True, check=True)
            meta = json.loads(probe.stdout)
            streams = meta['streams']
            if len(streams) != 1 or not 0 < streams[0]['width'] * streams[0]['height'] <= 8000000:
                raise ContractError('Video dimensions exceed supported bound')
            times = [float(f['best_effort_timestamp_time']) for f in meta['frames']]
            if not 0 < len(times) <= 10000 or any(not math.isfinite(t) for t in times) or times != sorted(times):
                raise ContractError('Invalid native video timestamps/count')
            decoded = stage / 'decoded'
            decoded.mkdir()
            subprocess.run([str(ffmpeg), '-nostdin', '-v', 'error', '-threads', '1', '-filter_threads', '1',
                            '-i', str(source), '-map', '0:v:0', '-an', '-sn', '-dn', '-threads', '1', '-vsync', '0',
                            '-f', 'image2', str(decoded / '%07d.jpg')], check=True, stdout=subprocess.DEVNULL)
            paths = sorted(decoded.glob('*.jpg'))
            if len(paths) != len(times):
                raise ContractError('Decode count differs from timestamp probe')
            hog = dlib.get_frontal_face_detector()
            predictor = dlib.shape_predictor(str(media_path(detectors, DETECTORS[0])))
            cnn_model = None

            def cnn(image):
                nonlocal cnn_model
                if cnn_model is None:
                    cnn_model = dlib.cnn_face_detection_model_v1(str(media_path(detectors, DETECTORS[1])))
                return [d.rect for d in cnn_model(image, 1)]

            for ordinal, (path, timestamp) in enumerate(zip(paths, times)):
                image = cv2.imread(str(path))
                if image is None:
                    raise ContractError('Cannot decode intermediate JPEG')
                face, detector, reason = align_bgr(image, hog, cnn, predictor)
                record = dict(source_ordinal=ordinal, timestamp=timestamp, source_sha256=file_hash(path),
                              status='no_face' if face is None else 'ok', reason=reason, detector=detector, output=None)
                if face is not None:
                    dest = stage / path.name
                    if not cv2.imwrite(str(dest), face):
                        raise OSError('Cannot write face JPEG')
                    record['output'] = dict(path=f'clips/{key}/{dest.name}', **image_info(dest))
                records.append(record)
            shutil.rmtree(decoded)
        else:
            from .dfew import frame_groups
            data = row['input']
            container = manifest['archives'][data['archive']]
            with ZipFile(media_path(root, container['path'])) as archive:
                groups = frame_groups(archive, Path(data['directory']).parts[0])
                ident = int(Path(data['directory']).name)
                members = groups.get(ident)
                if members is None or digest(members) != data['index_sha256'] or len(members) != data['frames']:
                    raise ContractError('Changed archive sequence index')
                if len(members) > 10000:
                    raise ContractError('Sequence frame bound exceeded')
                h = hashlib.sha256()
                for ordinal, name, size, _ in members:
                    dest = stage / f'{ordinal:07d}.jpg'
                    count = 0
                    with archive.open(name, pwd=password) as src, dest.open('xb') as target:
                        for block in iter(lambda: src.read(65536), b''):
                            count += len(block)
                            if count > size:
                                raise ContractError('ZIP member exceeded declared size')
                            target.write(block)
                    if count != size:
                        raise ContractError('Incomplete JPEG member')
                    info = image_info(dest)
                    h.update(bytes.fromhex(info['sha256']))
                    records.append(dict(source_ordinal=ordinal, timestamp=None, source_sha256=info['sha256'],
                                        status='ok', reason=None, detector='provided_alignment',
                                        output=dict(path=f'clips/{key}/{dest.name}', **info)))
                if data['content_sha256'] is not None and h.hexdigest() != data['content_sha256']:
                    raise ContractError('Changed known sequence payload hash')
        index = dict(schema='ferrep.frame-index.v1', id=row['id'], source_id=source_id(row),
                     plan_id=digest(plan), frames=records)
        write(stage / 'index.json', seal(index))
        final.parent.mkdir(exist_ok=True)
        stage.rename(final)
    except BaseException:
        if stage.exists():
            shutil.rmtree(stage)
        raise


def worker(args):
    job = unseal(read(Path(args.output) / 'job.json'))
    row = next(r for r in job['manifest']['samples'] if r['id'] == args.clip)
    password = None
    if args.password_fd is not None:
        with os.fdopen(args.password_fd, 'rb') as stream:
            password = stream.read(4096)
    prepare_clip(row, job['manifest'], job['plan'], args.root, args.output, ffmpeg=args.ffmpeg,
                 ffprobe=args.ffprobe, detectors=args.detectors, password=password)
