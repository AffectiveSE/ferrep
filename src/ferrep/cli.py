"""Small CLI: import, validate or prepare dataset, execute selected adapter, audit or compare JSON."""
import argparse
import getpass
import json
import sys
from pathlib import Path
from .contracts import bind, dataset_id, validate_manifest
from .results import audit_result, compare
from .storage import ContractError, digest, read, seal, write


def progress(done, total):
    if done % 100 == 0 or done == total:
        print(f'CHECKED {done}/{total}', file=sys.stderr, flush=True)


def read_password(path):
    if path:
        return Path(path).read_bytes().rstrip(b'\r\n')
    return getpass.getpass('DFEW password: ').encode()


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ferrep')
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate-dataset')
    validate.add_argument('manifest')
    validate.add_argument('--protocol')
    validate.add_argument('--root', help='Verify every video file against this local data root')
    validate.add_argument('--ffprobe', help='Also probe video stream metadata using this executable')
    validate.add_argument('--report', help='Write a verification receipt to a new JSON file')
    for name, media in (('import-ravdess', 'RAVDESS MP4'), ('import-cremad', 'CREMA-D FLV')):
        importer = commands.add_parser(name)
        importer.add_argument('--root', required=True, help=f'Directory containing extracted {media} files')
        importer.add_argument('--output', required=True, help='New output directory outside the dataset')
        importer.add_argument('--profile', help='Optional explicit JSON selection/split profile')
        importer.add_argument('--ffprobe', help='Optional ffprobe executable for video stream inspection')
    dfew = commands.add_parser('import-dfew')
    dfew.add_argument('--root', required=True, help='Directory containing the original DFEW ZIP archives')
    dfew.add_argument('--output', required=True, help='New output directory outside the dataset')
    dfew.add_argument('--password-file', help='Private text file; otherwise read password interactively')
    prep = commands.add_parser('validate-preparation')
    prep.add_argument('--manifest', required=True)
    prep.add_argument('--plan', required=True)
    prep.add_argument('--receipt')
    plan_prep = commands.add_parser('plan-preparation')
    plan_prep.add_argument('--manifest', required=True)
    plan_prep.add_argument('--output', required=True)
    prepare = commands.add_parser('prepare')
    for argument in ('manifest', 'plan', 'root', 'output', 'import-receipt'):
        prepare.add_argument('--' + argument, required=True)
    prepare.add_argument('--prior-import-attempt', action='append', default=[],
                         help='Status file of a failed import; its time is charged too')
    prepare.add_argument('--password-file', help='DFEW password file; otherwise read password interactively')
    prepare.add_argument('--max-seconds', type=int, default=84600)
    prepare.add_argument('--max-clips', type=int, help='Pause after this many newly prepared clips')
    prepare.add_argument('--resume', action='store_true')
    verify = commands.add_parser('verify-cache')
    verify.add_argument('--output', required=True)
    prepare_worker = commands.add_parser('_prepare-worker', help=argparse.SUPPRESS)
    for argument in ('output', 'root', 'clip'):
        prepare_worker.add_argument('--' + argument, required=True)
    prepare_worker.add_argument('--password-fd', type=int)
    for command in (plan_prep, prepare, prepare_worker):
        for argument in ('ffmpeg', 'ffprobe', 'detectors'):
            command.add_argument('--' + argument)
    run = commands.add_parser('run')
    for argument in ('manifest', 'protocol', 'adapter', 'name', 'output'):
        run.add_argument('--' + argument, required=True)
    run.add_argument('--config')
    run.add_argument('--resume', action='store_true')
    run.add_argument('--max-epochs', type=int)
    check = commands.add_parser('audit')
    check.add_argument('result')
    comparison = commands.add_parser('compare')
    comparison.add_argument('results', nargs='+')
    comparison.add_argument('--output')
    worker = commands.add_parser('_worker', help=argparse.SUPPRESS)
    worker.add_argument('output')
    worker.add_argument('--max-epochs', type=int)
    args = parser.parse_args(argv)
    try:
        exit_code = 0

        if args.command == 'validate-dataset':
            data = validate_manifest(read(args.manifest))
            if args.protocol:
                bind(data, read(args.protocol))
            result = dict(status='manifest_valid', data_id=dataset_id(data), samples=len(data['samples']),
                          files_verified=False, video_metadata_checked=False)
            if args.ffprobe and not args.root:
                raise ContractError('--ffprobe requires --root')
            if args.root:
                if data['input_kind'] not in ('video-file-v1', 'aligned-jpeg-zip-v1'):
                    raise ContractError('--root requires a real-media manifest')
                if args.report and Path(args.report).resolve().is_relative_to(Path(args.root).resolve()):
                    raise ContractError('Write verification reports outside the read-only media root')
                if data['input_kind'] == 'aligned-jpeg-zip-v1':
                    from .dfew import verify_archives
                    if args.ffprobe:
                        raise ContractError('ffprobe is for video files, not DFEW ZIPs')
                    result = verify_archives(data, args.root, progress=progress)
                else:
                    from .media import verify_files
                    result = verify_files(data, args.root, ffprobe=args.ffprobe, progress=progress)
                result['files_verified'] = True
            if args.report:
                write(args.report, seal(result))
            result.pop('probes', None)  # Available in the report.

        elif args.command in ('import-ravdess', 'import-cremad'):
            if args.command == 'import-ravdess':
                from .ravdess import import_ravdess as import_dataset
            else:
                from .cremad import import_cremad as import_dataset
            receipt = import_dataset(args.root, args.output, profile=read(args.profile) if args.profile else None,
                                     ffprobe=args.ffprobe, progress=progress)
            result = {k: receipt[k] for k in ('status', 'data_id', 'manifest_sha256', 'summary', 'full_decode_checked',
                                              'training_ready', 'elapsed_seconds', 'video_metadata_checked')}
            result['output'] = args.output

        elif args.command == 'import-dfew':
            from .dfew import import_dfew
            receipt = import_dfew(args.root, args.output, password=read_password(args.password_file),
                                  progress=progress)
            result = {k: receipt[k] for k in ('status', 'data_id', 'manifest_sha256', 'summary', 'full_decode_checked',
                                              'training_ready', 'elapsed_seconds')}
            result.update(video_metadata_checked=False, output=args.output)

        elif args.command == 'validate-preparation':
            from .preparation import validate_plan, validate_receipt
            manifest, plan = read(args.manifest), read(args.plan)
            validate_plan(plan, manifest)
            if args.receipt:
                validate_receipt(read(args.receipt), plan, manifest)
            result = dict(status='preparation_contract_valid', plan_id=digest(plan),
                          receipt_checked=bool(args.receipt), prepared_files_verified=False, execution_performed=False)

        elif args.command == 'plan-preparation':
            from .frame_backend import make_plan
            from .resources import require_local
            require_local()
            plan = make_plan(validate_manifest(read(args.manifest)), ffmpeg=args.ffmpeg, ffprobe=args.ffprobe,
                             detectors=args.detectors)
            write(args.output, plan)
            result = dict(status='plan_created', plan_id=digest(plan), output=args.output)

        elif args.command == 'prepare':
            from .prepare_executor import prepare
            dfew = read(args.manifest)['input_kind'] == 'aligned-jpeg-zip-v1'
            result = prepare(manifest_path=args.manifest, plan_path=args.plan, root=args.root, output=args.output,
                             import_receipt=args.import_receipt, previous_imports=args.prior_import_attempt,
                             ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, detectors=args.detectors,
                             password=read_password(args.password_file) if dfew else None,
                             max_seconds=args.max_seconds, max_clips=args.max_clips, resume=args.resume)
            exit_code = 0 if result['status'] in ('complete', 'paused', 'reused_verified_cache') else 2

        elif args.command == 'verify-cache':
            from .prepared_cache import verify_cache
            result = verify_cache(args.output)

        elif args.command == '_prepare-worker':
            from .frame_backend import worker
            worker(args)
            result = dict(status='clip_prepared')

        elif args.command == 'run':
            from .runner import run as execute
            if ':' not in args.adapter:
                raise ContractError('Expected --adapter /path/to/file.py:ClassName')
            path, class_name = args.adapter.rsplit(':', 1)
            result = execute(manifest_path=args.manifest, protocol_path=args.protocol,
                             adapter_path=path, adapter_class=class_name, name=args.name,
                             config=read(args.config) if args.config else {}, output=args.output,
                             resume=args.resume, max_epochs=args.max_epochs)
            exit_code = 0 if result['status'] in ('complete', 'paused') else 2

        elif args.command == 'audit':
            value = audit_result(args.result)
            result = dict(status='valid', run_id=value['run_id'], protocol_id=value['protocol_id'],
                          metrics=value['metrics'])

        elif args.command == 'compare':
            result = compare(args.results)
            if args.output:
                write(args.output, result)
            exit_code = 0 if result['status'] == 'compatible' else 2

        else:
            from .worker import execute
            execute(args.output, args.max_epochs)
            result = dict(status='worker_finished')

        print(json.dumps(result, indent=2, allow_nan=False))
        return sys.exit(exit_code)
    except (ContractError, OSError, ValueError, TypeError, KeyError, AttributeError, ImportError) as error:
        print(json.dumps(dict(status='error', message=str(error))), file=sys.stderr)
        sys.exit(2)
