"""Small CLI: import or validate dataset, execute selected adapter, audit or compare JSON."""
import argparse
import json
import sys
from pathlib import Path
from .contracts import bind, dataset_id, validate_manifest
from .results import audit_result, compare
from .storage import ContractError, read, seal, write


def progress(done, total):
    if done % 100 == 0 or done == total:
        print(f'CHECKED {done}/{total}', file=sys.stderr, flush=True)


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
                from .media import verify_files
                if data['input_kind'] != 'video-file-v1':
                    raise ContractError('--root requires a real-media manifest')
                if args.report and Path(args.report).resolve().is_relative_to(Path(args.root).resolve()):
                    raise ContractError('Write verification reports outside the read-only media root')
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
