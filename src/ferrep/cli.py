"""Small CLI: import, validate or prepare dataset, execute selected adapter, audit or compare JSON."""
import argparse
import getpass
import json
import sys
from pathlib import Path
from .contracts import bind, dataset_id, make_protocol, validate_manifest
from .results import audit_result, compare
from .storage import ContractError, digest, read, seal, unseal, write


def progress(done, total):
    if done % 100 == 0 or done == total:
        print(f'CHECKED {done}/{total}', file=sys.stderr, flush=True)


def read_password(path):
    if path:
        return Path(path).read_bytes().rstrip(b'\r\n')
    return getpass.getpass('DFEW password: ').encode()


def check_tools(args):
    """Report a missing ffmpeg or ffprobe before the command starts."""
    if args.handler is handle_doctor:
        return
    for name in ('ffmpeg', 'ffprobe'):
        path = getattr(args, name, None)
        if path and not Path(path).is_file():
            raise ContractError(f'{name} not found: {path}')


def handle_doctor(args):
    from .installation import doctor
    result = doctor(args.component, resource_profile=read(args.resource_profile) if args.resource_profile else None,
                    check_resources=args.check_resources, tool_paths=dict(ffmpeg=args.ffmpeg, ffprobe=args.ffprobe))
    exit_code = 0 if result['status'] == 'PASS' else 2
    return result, exit_code


def handle_bounded(args):
    from .installation import bounded
    sys.exit(bounded(args.profile, args.argv[1:] if args.argv[:1] == ['--'] else args.argv, args.unit))


def handle_validate_dataset(args):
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
    return result, 0


def handle_import_media(args):
    if args.command == 'import-ravdess':
        from .ravdess import import_ravdess as import_dataset
    else:
        from .cremad import import_cremad as import_dataset
    receipt = import_dataset(args.root, args.output, profile=read(args.profile) if args.profile else None,
                             ffprobe=args.ffprobe, progress=progress)
    result = {k: receipt[k] for k in ('status', 'data_id', 'manifest_sha256', 'summary', 'full_decode_checked',
                                      'training_ready', 'elapsed_seconds', 'video_metadata_checked')}
    result['output'] = args.output
    return result, 0


def handle_import_dfew(args):
    from .dfew import import_dfew
    receipt = import_dfew(args.root, args.output, password=read_password(args.password_file), progress=progress)
    result = {k: receipt[k] for k in ('status', 'data_id', 'manifest_sha256', 'summary', 'full_decode_checked',
                                      'training_ready', 'elapsed_seconds')}
    result.update(video_metadata_checked=False, output=args.output)
    return result, 0


def handle_validate_preparation(args):
    from .preparation import validate_plan, validate_receipt
    manifest, plan = read(args.manifest), read(args.plan)
    validate_plan(plan, manifest)
    if args.receipt:
        validate_receipt(read(args.receipt), plan, manifest)
    result = dict(status='preparation_contract_valid', plan_id=digest(plan),
                  receipt_checked=bool(args.receipt), prepared_files_verified=False, execution_performed=False)
    return result, 0


def handle_plan_preparation(args):
    from .frame_backend import make_plan
    from .resources import require_preparation
    require_preparation()
    plan = make_plan(validate_manifest(read(args.manifest)), ffmpeg=args.ffmpeg, ffprobe=args.ffprobe,
                     detectors=args.detectors)
    write(args.output, plan)
    result = dict(status='plan_created', plan_id=digest(plan), output=args.output)
    return result, 0


def handle_prepare(args):
    from .prepare_executor import prepare
    dfew = read(args.manifest)['input_kind'] == 'aligned-jpeg-zip-v1'
    result = prepare(manifest_path=args.manifest, plan_path=args.plan, root=args.root, output=args.output,
                     import_receipt=args.import_receipt, previous_imports=args.prior_import_attempt,
                     ffmpeg=args.ffmpeg, ffprobe=args.ffprobe, detectors=args.detectors,
                     password=read_password(args.password_file) if dfew else None,
                     max_seconds=args.max_seconds, max_clips=args.max_clips, resume=args.resume,
                     selected_ids=read(args.selected_ids) if args.selected_ids else None)
    exit_code = 0 if result['status'] in ('complete', 'paused', 'reused_verified_cache') else 2
    return result, exit_code


def handle_verify_cache(args):
    from .prepared_cache import verify_cache
    result = verify_cache(args.output, preparation_mode=args.preparation_mode,
                          resource_profile=read(args.resource_profile) if args.resource_profile else None)
    return result, 0


def handle_prepare_worker(args):
    from .frame_backend import worker
    worker(args)
    return dict(status='clip_prepared'), 0


def handle_plan_prepared_run(args):
    from .prepared_inputs import load_metadata
    if Path(args.output).resolve().is_relative_to(Path(args.cache).resolve()):
        raise ContractError('Write protocol outside read-only cache')
    manifest, proof = load_metadata(args.cache)
    protocol = make_protocol(manifest, mode=args.mode, epochs=args.epochs, seed=args.seed,
                             max_seconds=args.max_seconds, purpose=args.purpose,
                             evaluation_policy=read(args.evaluation_policy) if args.evaluation_policy else None)
    write(args.output, protocol)
    result = dict(status='protocol_created', protocol_id=digest(protocol), output=args.output,
                  charged_preparation_seconds=proof['charged_seconds'], image_bytes_verified=False)
    return result, 0


def handle_run(args):
    from .runner import run as execute
    if ':' not in args.adapter:
        raise ContractError('Expected --adapter /path/to/file.py:ClassName')
    path, class_name = args.adapter.rsplit(':', 1)
    result = execute(manifest_path=args.manifest, protocol_path=args.protocol,
                     adapter_path=path, adapter_class=class_name, name=args.name,
                     config=read(args.config) if args.config else {}, output=args.output,
                     resume=args.resume, max_epochs=args.max_epochs, cache_path=args.cache,
                     api_version=args.api_version, asset_records=read(args.assets) if args.assets else None,
                     resource_profile=read(args.resource_profile) if args.resource_profile else None)
    exit_code = 0 if result['status'] in ('complete', 'paused') else 2
    return result, exit_code


def handle_run_suite(args):
    from .suite import execute
    if ':' not in args.adapter:
        raise ContractError('Expected --adapter /path/to/file.py:ClassName')
    path, class_name = args.adapter.rsplit(':', 1)
    result = execute(spec_path=args.spec, adapter_path=path, adapter_class=class_name, name=args.name,
                     config=read(args.config) if args.config else {}, output=args.output,
                     api_version=args.api_version, asset_records=read(args.assets) if args.assets else None,
                     resource_profile=read(args.resource_profile) if args.resource_profile else None,
                     resume=args.resume, max_epochs=args.max_epochs, prior_costs=args.prior_cost,
                     prior_calibrations=args.prior_calibration)
    exit_code = 0 if result['status'] in ('complete', 'paused') else 2
    return result, exit_code


def handle_calibrate(args):
    from .calibration import execute
    if ':' not in args.adapter:
        raise ContractError('Expected --adapter /path/to/file.py:ClassName')
    path, class_name = args.adapter.rsplit(':', 1)
    result = execute(cache_path=args.cache, protocol_path=args.protocol, adapter_path=path,
                     adapter_class=class_name, name=args.name, config=read(args.config) if args.config else {},
                     output=args.output, api_version=args.api_version,
                     asset_records=read(args.assets) if args.assets else None,
                     resource_profile=read(args.resource_profile) if args.resource_profile else None,
                     max_seconds=args.max_seconds, resume=args.resume)
    exit_code = 0 if result['status'] == 'complete' else 2
    return result, exit_code


def handle_audit_calibration(args):
    from .calibration import audit_receipt
    value = audit_receipt(unseal(read(args.receipt)))
    return dict(status='valid', calibration_status=value['status'], charged_seconds=value['charged_seconds']), 0


def handle_calibrate_worker(args):
    from .calibration import worker
    worker(args.output)
    return dict(status='worker_finished'), 0


def handle_allocate_budget(args):
    from .allocation import create
    result = create(spec_path=args.spec, bounds_path=args.bounds, calibration_paths=args.calibration,
                    check_paths=args.check, output=args.output,
                    resource_profile=read(args.resource_profile) if args.resource_profile else None)
    exit_code = 0 if result['status'] == 'feasible' else 2
    return result, exit_code


def handle_audit_allocation(args):
    from .allocation import audit
    value = audit(unseal(read(args.allocation)))
    return dict(status='valid', decision=value['decision']), 0


def handle_run_phased_suite(args):
    from .phased_suite import execute
    if ':' not in args.adapter:
        raise ContractError('Expected --adapter /path/to/file.py:ClassName')
    path, class_name = args.adapter.rsplit(':', 1)
    result = execute(spec_path=args.spec, allocation_path=args.allocation, adapter_path=path,
                     adapter_class=class_name, name=args.name, config=read(args.config) if args.config else {},
                     output=args.output, api_version=args.api_version,
                     asset_records=read(args.assets) if args.assets else None,
                     resource_profile=read(args.resource_profile) if args.resource_profile else None,
                     resume=args.resume, max_epochs=args.max_epochs)
    exit_code = 0 if result['status'] in ('complete', 'paused') else 2
    return result, exit_code


def handle_audit_suite(args):
    from .suite import audit_suite
    value = audit_suite(args.result)
    return dict(status='valid', run_id=value['run_id'], cost=value['cost']), 0


def handle_compare_suites(args):
    from .suite import compare_suites
    result = compare_suites(args.results)
    if args.output:
        write(args.output, result)
    exit_code = 0 if result['status'] == 'compatible' else 2
    return result, exit_code


def handle_measure_cost(args):
    from .prior_cost import measure
    if any('=' not in item for item in args.evidence):
        raise ContractError('Evidence must be kind=path')
    command = args.argv[1:] if args.argv[:1] == ['--'] else args.argv
    result = measure(output=args.output, group=args.group, purpose=args.purpose, command=command,
                     evidence=[tuple(item.split('=', 1)) for item in args.evidence], maximum=args.max_seconds,
                     prior_paths=args.prior_cost, resume=args.resume,
                     resource_profile=read(args.resource_profile) if args.resource_profile else None)
    exit_code = 0 if result['status'] == 'complete' else 2
    return result, exit_code


def handle_audit_cost(args):
    from .prior_cost import audit, total
    value = audit(unseal(read(args.receipt)))
    return dict(status='valid', last_state=value['sessions'][-1]['state'], charged_seconds=total(value)), 0


def handle_import_preparation_cost(args):
    from .prior_cost import import_preparation
    return import_preparation(reference=args.reference, output=args.output), 0


def handle_plan_final(args):
    from .final_budget import create
    result = create(spec_path=args.spec, bounds_path=args.bounds, check_paths=args.check,
                    calibration_paths=args.calibration, shared_cost_path=args.shared_cost,
                    method_cost_path=args.method_cost, output=args.output,
                    resource_profile=read(args.resource_profile) if args.resource_profile else None)
    exit_code = 0 if result['status'] == 'feasible' else 2
    return result, exit_code


def handle_audit_final_plan(args):
    from .final_budget import audit_plan
    value = audit_plan(unseal(read(args.plan)))
    return dict(status='valid', decision=value['decision']), 0


def handle_run_final(args):
    from .final_run import execute
    if ':' not in args.adapter:
        raise ContractError('Expected --adapter /path/to/file.py:ClassName')
    path, class_name = args.adapter.rsplit(':', 1)
    result = execute(spec_path=args.spec, plan_path=args.plan, adapter_path=path, adapter_class=class_name,
                     output=args.output, asset_records=read(args.assets) if args.assets else None,
                     resource_profile=read(args.resource_profile) if args.resource_profile else None,
                     resume=args.resume, max_epochs=args.max_epochs)
    exit_code = 0 if result['status'] in ('complete', 'paused') else 2
    return result, exit_code


def handle_audit_final(args):
    from .final_report import audit, summary
    return summary(audit(args.result)), 0


def handle_compare_finals(args):
    from .final_report import compare as compare_finals
    result = compare_finals(args.results)
    if args.output:
        write(args.output, result)
    exit_code = 0 if result['status'] == 'compatible' else 2
    return result, exit_code


def is_final_report(path):
    return read(path).get('schema') in ('ferrep.final-benchmark.v1', 'ferrep.final-benchmark.v2')


def handle_audit(args):
    if is_final_report(args.result):
        return handle_audit_final(args)
    value = audit_result(args.result)
    result = dict(status='valid', run_id=value['run_id'], protocol_id=value['protocol_id'],
                  metrics=value['metrics'])
    return result, 0


def handle_compare(args):
    final = [is_final_report(p) for p in args.results]
    if any(final):
        if not all(final):
            raise ContractError('Do not mix aggregate and per-dataset reports')
        return handle_compare_finals(args)
    result = compare(args.results)
    if args.output:
        write(args.output, result)
    exit_code = 0 if result['status'] == 'compatible' else 2
    return result, exit_code


def handle_worker(args):
    from .worker import execute
    execute(args.output, args.max_epochs, phase=args.phase, test_gate=args.test_gate,
            epoch_seconds=args.epoch_seconds, phase_seconds=args.phase_seconds)
    return dict(status='worker_finished'), 0


def main(argv=None):
    parser = argparse.ArgumentParser(prog='ferrep')
    commands = parser.add_subparsers(dest='command', required=True)

    diagnostic = commands.add_parser('doctor', help='Check the packages and tools without loading a model')
    diagnostic.add_argument('--component', choices=('core', 'images', 'video', 'fan', 'svfap'), default='core')
    diagnostic.add_argument('--resource-profile', help='JSON resource profile; also check the memory limits')
    diagnostic.add_argument('--check-resources', action='store_true', help='Also check the memory limits')
    diagnostic.add_argument('--ffmpeg')
    diagnostic.add_argument('--ffprobe')
    diagnostic.set_defaults(handler=handle_doctor)

    bounded = commands.add_parser('bounded', help='Run a command with the memory limits from a profile')
    bounded.add_argument('--profile', required=True)
    bounded.add_argument('--unit', help='Run in the background as this user service; output goes to the journal')
    bounded.add_argument('argv', nargs=argparse.REMAINDER)
    bounded.set_defaults(handler=handle_bounded)

    validate = commands.add_parser('validate-dataset')
    validate.add_argument('manifest')
    validate.add_argument('--protocol')
    validate.add_argument('--root', help='Verify every video file against this local data root')
    validate.add_argument('--ffprobe', help='Also probe video stream metadata using this executable')
    validate.add_argument('--report', help='Write a verification receipt to a new JSON file')
    validate.set_defaults(handler=handle_validate_dataset)

    for name, media in (('import-ravdess', 'RAVDESS MP4'), ('import-cremad', 'CREMA-D FLV')):
        importer = commands.add_parser(name)
        importer.add_argument('--root', required=True, help=f'Directory containing extracted {media} files')
        importer.add_argument('--output', required=True, help='New output directory outside the dataset')
        importer.add_argument('--profile', help='Optional explicit JSON selection/split profile')
        importer.add_argument('--ffprobe', help='Optional ffprobe executable for video stream inspection')
        importer.set_defaults(handler=handle_import_media)

    dfew = commands.add_parser('import-dfew')
    dfew.add_argument('--root', required=True, help='Directory containing the original DFEW ZIP archives')
    dfew.add_argument('--output', required=True, help='New output directory outside the dataset')
    dfew.add_argument('--password-file', help='Private text file; otherwise read password interactively')
    dfew.set_defaults(handler=handle_import_dfew)

    prep = commands.add_parser('validate-preparation')
    prep.add_argument('--manifest', required=True)
    prep.add_argument('--plan', required=True)
    prep.add_argument('--receipt')
    prep.set_defaults(handler=handle_validate_preparation)

    plan_prep = commands.add_parser('plan-preparation')
    plan_prep.add_argument('--manifest', required=True)
    plan_prep.add_argument('--output', required=True)
    plan_prep.set_defaults(handler=handle_plan_preparation)

    prepare = commands.add_parser('prepare')
    for argument in ('manifest', 'plan', 'root', 'output', 'import-receipt'):
        prepare.add_argument('--' + argument, required=True)
    prepare.add_argument('--prior-import-attempt', action='append', default=[],
                         help='Status file of a failed import; its time is charged too')
    prepare.add_argument('--password-file', help='DFEW password file; otherwise read password interactively')
    prepare.add_argument('--max-seconds', type=int, default=84600)
    prepare.add_argument('--max-clips', type=int, help='Pause after this many newly prepared clips')
    prepare.add_argument('--selected-ids', help='JSON list of training clips to prepare as a probe')
    prepare.add_argument('--resume', action='store_true')
    prepare.set_defaults(handler=handle_prepare)

    verify = commands.add_parser('verify-cache')
    verify.add_argument('--output', required=True)
    limits = verify.add_mutually_exclusive_group()
    limits.add_argument('--resource-profile', help='JSON resource profile used for running methods')
    limits.add_argument('--preparation-mode', action='store_true',
                        help='Use the profile from FERREP_PREPARATION_PROFILE, as in prepare')
    verify.set_defaults(handler=handle_verify_cache)

    prepare_worker = commands.add_parser('_prepare-worker', help=argparse.SUPPRESS)
    for argument in ('output', 'root', 'clip'):
        prepare_worker.add_argument('--' + argument, required=True)
    prepare_worker.add_argument('--password-fd', type=int)
    prepare_worker.set_defaults(handler=handle_prepare_worker)

    for command in (plan_prep, prepare, prepare_worker):
        for argument in ('ffmpeg', 'ffprobe', 'detectors'):
            command.add_argument('--' + argument)

    plan_run = commands.add_parser('plan-prepared-run')
    plan_run.add_argument('--cache', required=True)
    plan_run.add_argument('--output', required=True)
    plan_run.add_argument('--mode', choices=('train_eval', 'inference_only'), default='train_eval')
    plan_run.add_argument('--epochs', type=int, default=2)
    plan_run.add_argument('--seed', type=int, default=20261103)
    plan_run.add_argument('--max-seconds', type=int, default=86400)
    plan_run.add_argument('--purpose', choices=('diagnostic', 'benchmark'), default='diagnostic')
    plan_run.add_argument('--evaluation-policy', help='JSON evaluation policy; creates a v3 protocol')
    plan_run.set_defaults(handler=handle_plan_prepared_run)

    run = commands.add_parser('run')
    inputs = run.add_mutually_exclusive_group(required=True)
    inputs.add_argument('--manifest')
    inputs.add_argument('--cache', help='Complete prepared cache')
    for argument in ('protocol', 'adapter', 'name', 'output'):
        run.add_argument('--' + argument, required=True)
    run.add_argument('--config')
    run.add_argument('--resume', action='store_true')
    run.add_argument('--max-epochs', type=int)
    run.add_argument('--api-version', type=int, choices=(1, 2, 3))
    run.add_argument('--assets', help='JSON file with paths and SHA256 of model files')
    run.add_argument('--resource-profile', help='JSON resource profile for a GPU server')
    run.set_defaults(handler=handle_run)

    suite = commands.add_parser('run-suite')
    for argument in ('spec', 'adapter', 'name', 'output'):
        suite.add_argument('--' + argument, required=True)
    suite.add_argument('--config')
    suite.add_argument('--resume', action='store_true')
    suite.add_argument('--max-epochs', type=int)
    suite.add_argument('--api-version', type=int, choices=(2, 3), default=3)
    suite.add_argument('--assets', help='JSON file with paths and SHA256 of model files')
    suite.add_argument('--resource-profile', help='JSON resource profile for a GPU server')
    suite.add_argument('--prior-cost', action='append', default=[],
                       help='Receipt of an earlier method check; its time is charged too')
    suite.add_argument('--prior-calibration', action='append', default=[],
                       help='Calibration receipt; its time is charged too')
    suite.set_defaults(handler=handle_run_suite)

    calibration = commands.add_parser('calibrate', help='Time one training epoch and validation, without the test')
    for argument in ('cache', 'protocol', 'adapter', 'name', 'output'):
        calibration.add_argument('--' + argument, required=True)
    calibration.add_argument('--config')
    calibration.add_argument('--assets', help='JSON file with paths and SHA256 of model files')
    calibration.add_argument('--resource-profile', help='JSON resource profile for a GPU server')
    calibration.add_argument('--api-version', type=int, choices=(2, 3), default=3)
    calibration.add_argument('--max-seconds', type=int, default=3600)
    calibration.add_argument('--resume', action='store_true', help='Repeat a failed calibration from the beginning')
    calibration.set_defaults(handler=handle_calibrate)

    calibration_check = commands.add_parser('audit-calibration')
    calibration_check.add_argument('receipt')
    calibration_check.set_defaults(handler=handle_audit_calibration)

    calibrate_worker = commands.add_parser('_calibrate-worker', help=argparse.SUPPRESS)
    calibrate_worker.add_argument('output')
    calibrate_worker.set_defaults(handler=handle_calibrate_worker)

    allocation = commands.add_parser('allocate-budget', help='Choose the numbers of epochs from the measured costs')
    for argument in ('spec', 'bounds', 'output'):
        allocation.add_argument('--' + argument, required=True)
    allocation.add_argument('--calibration', action='append', required=True)
    allocation.add_argument('--check', action='append', required=True)
    allocation.add_argument('--resource-profile', help='JSON resource profile for a GPU server')
    allocation.set_defaults(handler=handle_allocate_budget)

    allocation_check = commands.add_parser('audit-allocation')
    allocation_check.add_argument('allocation')
    allocation_check.set_defaults(handler=handle_audit_allocation)

    phased = commands.add_parser('run-phased-suite', help='Train on all datasets before the first test')
    for argument in ('spec', 'allocation', 'adapter', 'name', 'output'):
        phased.add_argument('--' + argument, required=True)
    phased.add_argument('--config')
    phased.add_argument('--resume', action='store_true')
    phased.add_argument('--max-epochs', type=int)
    phased.add_argument('--api-version', type=int, choices=(2, 3), default=3)
    phased.add_argument('--assets', help='JSON file with paths and SHA256 of model files')
    phased.add_argument('--resource-profile', help='JSON resource profile for a GPU server')
    phased.set_defaults(handler=handle_run_phased_suite)

    suite_check = commands.add_parser('audit-suite')
    suite_check.add_argument('result')
    suite_check.set_defaults(handler=handle_audit_suite)

    suite_comparison = commands.add_parser('compare-suites')
    suite_comparison.add_argument('results', nargs='+')
    suite_comparison.add_argument('--output')
    suite_comparison.set_defaults(handler=handle_compare_suites)

    cost = commands.add_parser('measure-cost', help='Run a command and save its time, also if it fails')
    for argument in ('output', 'group', 'purpose'):
        cost.add_argument('--' + argument, required=True)
    cost.add_argument('--max-seconds', type=int, default=84600)
    cost.add_argument('--prior-cost', action='append', default=[])
    cost.add_argument('--evidence', action='append', default=[],
                      help='preparation=cache, check=receipt or calibration=receipt created by the command')
    cost.add_argument('--resume', action='store_true')
    cost.add_argument('--resource-profile', help='JSON resource profile for a GPU server')
    cost.add_argument('argv', nargs=argparse.REMAINDER)
    cost.set_defaults(handler=handle_measure_cost)

    cost_check = commands.add_parser('audit-cost')
    cost_check.add_argument('receipt')
    cost_check.set_defaults(handler=handle_audit_cost)

    cost_import = commands.add_parser('import-preparation-cost',
                                      help='Use the preparation cost from a finished final benchmark')
    cost_import.add_argument('--reference', required=True)
    cost_import.add_argument('--output', required=True)
    cost_import.set_defaults(handler=handle_import_preparation_cost)

    final_plan = commands.add_parser('plan-final', help='Choose the numbers of epochs for the final benchmark')
    for argument in ('spec', 'bounds', 'shared-cost', 'method-cost', 'output'):
        final_plan.add_argument('--' + argument, required=True)
    final_plan.add_argument('--check', action='append', required=True)
    final_plan.add_argument('--calibration', action='append', required=True)
    final_plan.add_argument('--resource-profile', help='JSON resource profile for a GPU server')
    final_plan.set_defaults(handler=handle_plan_final)

    final_plan_check = commands.add_parser('audit-final-plan')
    final_plan_check.add_argument('plan')
    final_plan_check.set_defaults(handler=handle_audit_final_plan)

    final = commands.add_parser('run-final', help='Run the final benchmark')
    for argument in ('spec', 'plan', 'adapter', 'output'):
        final.add_argument('--' + argument, required=True)
    final.add_argument('--assets', help='JSON file with paths and SHA256 of model files')
    final.add_argument('--resource-profile', help='JSON resource profile for a GPU server')
    final.add_argument('--resume', action='store_true')
    final.add_argument('--max-epochs', type=int)
    final.set_defaults(handler=handle_run_final)

    final_check = commands.add_parser('audit-final')
    final_check.add_argument('result')
    final_check.set_defaults(handler=handle_audit_final)

    final_comparison = commands.add_parser('compare-finals')
    final_comparison.add_argument('results', nargs='+')
    final_comparison.add_argument('--output')
    final_comparison.set_defaults(handler=handle_compare_finals)

    check = commands.add_parser('audit')
    check.add_argument('result')
    check.set_defaults(handler=handle_audit)

    comparison = commands.add_parser('compare')
    comparison.add_argument('results', nargs='+')
    comparison.add_argument('--output')
    comparison.set_defaults(handler=handle_compare)

    worker = commands.add_parser('_worker', help=argparse.SUPPRESS)
    worker.add_argument('output')
    worker.add_argument('--max-epochs', type=int)
    worker.add_argument('--phase', choices=('all', 'train', 'test'), default='all')
    worker.add_argument('--test-gate')
    worker.add_argument('--epoch-seconds', type=float)
    worker.add_argument('--phase-seconds', type=float)
    worker.set_defaults(handler=handle_worker)

    args = parser.parse_args(argv)
    try:
        check_tools(args)
        result, exit_code = args.handler(args)
        print(json.dumps(result, indent=2, allow_nan=False))
        return sys.exit(exit_code)
    except (ContractError, OSError, ValueError, TypeError, KeyError, AttributeError, ImportError) as error:
        print(json.dumps(dict(status='error', message=str(error))), file=sys.stderr)
        sys.exit(2)
