"""Selected adapter execution in a supervised subprocess."""
import json
from fractions import Fraction
from pathlib import Path
from . import adapter
from .contracts import bind, evaluation_rows
from .metrics import score
from .resources import require_local
from .storage import ContractError, canonical, digest, file_hash, read, seal, unseal, write


def execute(out, max_epochs=None):
    out = Path(out)
    job = unseal(read(out / 'job.json'))
    protocol = job['protocol']
    require_local()
    manifest = bind(job['manifest'], protocol)
    if file_hash(out / 'method.py') != job['method']['source_sha256']:
        raise ContractError('Adapter snapshot changed')
    job_id = digest(job)
    evaluated = out / 'evaluation.json'
    if evaluated.exists():
        if unseal(read(evaluated))['job_id'] != job_id:
            raise ContractError('Evaluation identity mismatch')
        return
    model = adapter.load(out / 'method.py', job['method']['adapter_class'],
                         config=job['method']['config'], classes=protocol['classes'],
                         seed=protocol['seed'], mode=protocol['mode'])
    checkpoint = out / 'checkpoint.json'
    if checkpoint.exists():
        state = unseal(read(checkpoint))
        if state['job_id'] != job_id:
            raise ContractError('Checkpoint identity mismatch')
        model.load_state_dict(state['model'])
    else:
        state = dict(job_id=job_id, next_epoch=0, model=model.state_dict(), best=None, history=[])
    rows = {split: [r for r in manifest['samples'] if r['split'] == split]
            for split in ('train', 'validation', 'test')}
    stop = protocol['epochs']
    if max_epochs is not None:
        stop = min(stop, state['next_epoch'] + max_epochs)
    for index in range(state['next_epoch'], stop):
        write(out / 'progress.json', dict(state='training', epoch=index + 1), replace=True)
        training = json.loads(canonical([dict(id=r['id'], input=r['input'], label=r['label']) for r in rows['train']]))
        model.train_epoch(training, epoch=index + 1)
        metrics = score(rows['validation'], adapter.predict(model, rows['validation']), protocol['classes'])
        model_state = json.loads(canonical(model.state_dict()))
        state['history'].append(dict(epoch=index + 1, validation=metrics))
        if state['best'] is None or Fraction(metrics['uar_fraction']) > Fraction(state['best']['uar_fraction']):
            state['best'] = dict(epoch=index + 1, uar_fraction=metrics['uar_fraction'], model=model_state)
        state['model'] = model_state
        state['next_epoch'] = index + 1
        write(checkpoint, seal(state), replace=True)
    if state['next_epoch'] < protocol['epochs']:
        write(out / 'progress.json', dict(state='paused', next_epoch=state['next_epoch']), replace=True)
        return
    if protocol['mode'] == 'train_eval':
        model.load_state_dict(state['best']['model'])
    write(out / 'progress.json', dict(state='testing'), replace=True)
    predictions = adapter.predict(model, rows['test'])
    metrics = score(rows['test'], predictions, protocol['classes'])
    selected = None if state['best'] is None else {k: v for k, v in state['best'].items() if k != 'model'}
    write(evaluated, seal(dict(job_id=job_id, selected=selected, history=state['history'],
                               test=evaluation_rows(manifest), predictions=sorted(predictions, key=lambda r: r['id']),
                               metrics=metrics)))
