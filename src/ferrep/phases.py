"""Selected checkpoints and permission to start the test."""
from fractions import Fraction
from pathlib import Path
from .storage import ContractError, digest, file_hash, read, unseal


def training_selection(job, state, checkpoint_sha256):
    p = job['protocol']
    if state['job_id'] != digest(job) or state['next_epoch'] != p['epochs'] or p['mode'] != 'train_eval':
        raise ContractError('Training is not complete')
    if [r['epoch'] for r in state['history']] != list(range(1, p['epochs'] + 1)):
        raise ContractError('Incomplete training history')
    best = max(state['history'], key=lambda r: Fraction(r['validation']['uar_fraction']))
    selected = dict(epoch=best['epoch'], uar_fraction=best['validation']['uar_fraction'])
    if state['best'] is None or any(state['best'][k] != v for k, v in selected.items()):
        raise ContractError('Invalid best checkpoint')
    return dict(schema='ferrep.training-selection.v1', job_id=digest(job), protocol_id=digest(p),
                checkpoint_sha256=checkpoint_sha256, selected=selected, best_state=state['best']['model'],
                history_sha256=digest(state['history']))


def read_selection(out):
    out = Path(out)
    job = unseal(read(out / 'job.json'))
    state = unseal(read(out / 'checkpoint.json'))
    expected = training_selection(job, state, file_hash(out / 'checkpoint.json'))
    value = unseal(read(out / 'selection.json'))
    if value != expected:
        raise ContractError('Frozen training selection changed')
    return value


def authorize_test(out, gate_path):
    if gate_path is None:
        raise ContractError('Test requires the all-dataset training barrier')
    out = Path(out).resolve()
    gate_path = Path(gate_path).resolve()
    root = gate_path.parent
    gate = unseal(read(gate_path))
    parent = unseal(read(root / 'job.json'))
    if gate['suite_job_id'] != digest(parent) or gate['schema'] != 'ferrep.test-barrier.v1':
        raise ContractError('Wrong test barrier')
    expected_names = [e['name'] for e in parent['protocol']['datasets']]
    if [e['name'] for e in gate['selections']] != expected_names:
        raise ContractError('Incomplete training barrier')
    authorized = None
    for item in gate['selections']:
        child = root / 'datasets' / item['name']
        selection = read_selection(child)
        if item['selection'] != selection:
            raise ContractError('Barrier selection changed')
        if child.resolve() == out:
            authorized = selection
    if authorized is None:
        raise ContractError('Child outside test barrier')
    return authorized
