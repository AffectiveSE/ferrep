"""Small CLI: validate dataset, execute selected adapter, audit or compare JSON."""
import argparse
import json
import sys
from .contracts import bind, dataset_id, validate_manifest
from .results import audit_result, compare
from .storage import ContractError, read, write


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ferrep')
    commands = parser.add_subparsers(dest='command', required=True)
    validate = commands.add_parser('validate-dataset')
    validate.add_argument('manifest')
    validate.add_argument('--protocol')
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
            result = dict(status='manifest_valid', data_id=dataset_id(data), samples=len(data['samples']))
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
