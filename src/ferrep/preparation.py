"""Contracts for dataset preparation plans and receipts."""
import math
from .contracts import dataset_id, validate_manifest
from .media import relative_path, sha256_string
from .storage import ContractError, digest, integer, keys


def finite_seconds(value):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0:
        raise ContractError('Expected finite nonnegative elapsed seconds')


def validate_plan(plan, manifest):
    manifest = validate_manifest(manifest)
    keys(plan, ['schema', 'source_data_id', 'source_kind', 'pipeline', 'output_kind', 'audio_used',
                'sample_policy', 'failure_policy', 'cost_scope', 'shared_cost_policy'], 'preparation plan')
    if plan['schema'] != 'ferrep.preparation-plan.v1':
        raise ContractError('Unsupported preparation plan')
    if manifest['input_kind'] not in ('video-file-v1', 'aligned-jpeg-zip-v1'):
        raise ContractError('Preparation contract requires real media')
    if plan['source_data_id'] != dataset_id(manifest) or plan['source_kind'] != manifest['input_kind']:
        raise ContractError('Preparation plan belongs to different data')
    required = dict(output_kind='ordered-rgb-frames-v1', audio_used=False,
                    sample_policy='preserve_all_ids_labels_splits_groups',
                    failure_policy='record_rejection_no_silent_drop',
                    cost_scope='local_sources_to_prepared_inputs', shared_cost_policy='charge_full_to_each_method')
    if any(plan[k] != v for k, v in required.items()) or plan['audio_used'] is not False:
        raise ContractError('Unsupported preparation/output/accounting policy')
    if not isinstance(plan['pipeline'], list) or not plan['pipeline']:
        raise ContractError('Explicit pipeline required')
    names = set()
    for step in plan['pipeline']:
        keys(step, ['name', 'version', 'implementation_sha256', 'parameters', 'artifacts'], 'preparation step')
        if any(not isinstance(step[k], str) or not step[k] for k in ('name', 'version')) or step['name'] in names:
            raise ContractError('Unique named, versioned steps required')
        names.add(step['name'])
        sha256_string(step['implementation_sha256'])
        if not isinstance(step['parameters'], dict) or not isinstance(step['artifacts'], dict):
            raise ContractError('Step parameters/artifact hashes must be objects')
        for name, value in step['artifacts'].items():
            if not isinstance(name, str) or not name:
                raise ContractError('Invalid artifact name')
            sha256_string(value)
    digest(plan)
    return plan


def validate_receipt(receipt, plan, manifest):
    validate_plan(plan, manifest)
    keys(receipt, ['schema', 'plan_id', 'source_data_id', 'samples', 'attempts', 'charged_seconds',
                   'actual_reuse_seconds', 'environment'], 'preparation receipt')
    if (receipt['schema'] != 'ferrep.preparation-receipt.v1' or receipt['plan_id'] != digest(plan)
            or receipt['source_data_id'] != dataset_id(manifest)):
        raise ContractError('Preparation receipt identity mismatch')
    expected = {r['id']: r for r in manifest['samples']}
    seen = set()
    if not isinstance(receipt['samples'], list):
        raise ContractError('Expected preparation sample records')
    for row in receipt['samples']:
        keys(row, ['id', 'split', 'label', 'group', 'status', 'output', 'reason'], 'prepared sample')
        if row['id'] not in expected or row['id'] in seen:
            raise ContractError('Unknown or repeated prepared sample')
        seen.add(row['id'])
        if any(row[k] != expected[row['id']][k] for k in ('split', 'label', 'group')):
            raise ContractError('Preparation changed label/split/group')
        if row['status'] == 'rejected':
            if row['output'] is not None or not isinstance(row['reason'], str) or not row['reason']:
                raise ContractError('Rejected sample needs reason and no output')
        elif row['status'] == 'prepared':
            if row['reason'] is not None:
                raise ContractError('Prepared sample cannot have rejection reason')
            data = row['output']
            keys(data, ['index_path', 'index_sha256', 'frames', 'color_space', 'source_order_preserved'],
                 'prepared output')
            relative_path(data['index_path'])
            sha256_string(data['index_sha256'])
            integer(data['frames'], 1, 'frames')
            if data['color_space'] != 'RGB' or data['source_order_preserved'] is not True:
                raise ContractError('Expected RGB frames in source order')
        else:
            raise ContractError('Unknown preparation status')
    if seen != set(expected):
        raise ContractError('Preparation silently dropped samples')
    attempts = receipt['attempts']
    if not isinstance(attempts, list) or not attempts:
        raise ContractError('Complete attempt ledger required')
    attempt_ids = set()
    for attempt in attempts:
        keys(attempt, ['id', 'status', 'elapsed_seconds'], 'preparation attempt')
        if not isinstance(attempt['id'], str) or not attempt['id'] or attempt['id'] in attempt_ids:
            raise ContractError('Invalid or repeated attempt ID')
        attempt_ids.add(attempt['id'])
        if attempt['status'] not in ('failed', 'interrupted', 'complete'):
            raise ContractError('Unknown/unclosed attempt cannot be claimed complete')
        finite_seconds(attempt['elapsed_seconds'])
    if attempts[-1]['status'] != 'complete':
        raise ContractError('Final attempt must be complete')
    finite_seconds(receipt['charged_seconds'])
    finite_seconds(receipt['actual_reuse_seconds'])
    total = sum(a['elapsed_seconds'] for a in attempts)
    if not math.isclose(receipt['charged_seconds'], total, rel_tol=0, abs_tol=1e-6):
        raise ContractError('Charge every preparation attempt, including failures')
    if not isinstance(receipt['environment'], dict) or not receipt['environment']:
        raise ContractError('Preparation environment required')
    return receipt
