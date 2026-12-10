"""Selected adapter execution in a supervised subprocess."""
import json
import time
from fractions import Fraction
from pathlib import Path
from . import adapter, binary_state
from .contracts import bind, evaluation_rows
from .metrics import score
from .phases import authorize_test, training_selection
from .prepared_cache import verify_cache
from .prepared_inputs import load_metadata, runtime_rows
from .resources import require_profile
from .storage import ContractError, canonical, digest, file_hash, read, seal, unseal, write


def check_cache(cache, manifest, preparation, resource_profile):
    verify_cache(cache, decode_images=False, resource_profile=resource_profile)
    if load_metadata(cache) != (manifest, preparation):
        raise ContractError('Prepared cache or recorded cost changed')


def check_assets(paths, expected):
    actual, _ = binary_state.assets({k: dict(path=v, sha256=expected[k]['sha256']) for k, v in paths.items()})
    if actual != expected:
        raise ContractError('Model assets changed')


def execute(out, max_epochs=None, phase='all', test_gate=None, epoch_seconds=None, phase_seconds=None):
    started = time.monotonic()
    out = Path(out)
    job = unseal(read(out / 'job.json'))
    protocol = job['protocol']
    if ('execution_policy' in job) != (phase != 'all'):
        raise ContractError('Execution phase differs from frozen job')
    authorized = authorize_test(out, test_gate) if phase == 'test' else None
    resource_profile = job.get('resource_profile')
    require_profile(resource_profile)
    manifest = bind(job['manifest'], protocol)
    prepared = manifest['input_kind'] == 'prepared-rgb-frames-v1'
    if prepared:
        cache = read(out / 'runtime.json')['cache_root']
        check_cache(cache, manifest, job['preparation'], resource_profile)
    if file_hash(out / 'method.py') != job['method']['source_sha256']:
        raise ContractError('Adapter snapshot changed')
    job_id = digest(job)
    evaluated = out / 'evaluation.json'
    if evaluated.exists():
        if unseal(read(evaluated))['job_id'] != job_id:
            raise ContractError('Evaluation identity mismatch')
        return
    binary = job['method']['api_version'] == 3
    asset_paths = read(out / 'runtime.json')['assets'] if binary else {}

    def check_inputs():
        if prepared:
            check_cache(cache, manifest, job['preparation'], resource_profile)
        if binary:
            check_assets(asset_paths, job['method']['assets'])

    if binary:
        check_assets(asset_paths, job['method']['assets'])
    model = adapter.load(out / 'method.py', job['method']['adapter_class'],
                         config=job['method']['config'], classes=protocol['classes'],
                         seed=protocol['seed'], mode=protocol['mode'], api_version=job['method']['api_version'],
                         assets=asset_paths)

    def restore(value):
        if binary:
            binary_state.load(model, out, value)
        else:
            model.load_state_dict(value)

    def capture():
        return binary_state.save(model, out) if binary else json.loads(canonical(model.state_dict()))

    checkpoint = out / 'checkpoint.json'
    if checkpoint.exists():
        state = unseal(read(checkpoint))
        if state['job_id'] != job_id:
            raise ContractError('Checkpoint identity mismatch')
        if phase != 'test':
            restore(state['model'])
    else:
        state = dict(job_id=job_id, next_epoch=0, model=None if binary else model.state_dict(), best=None, history=[])
    visible = manifest
    if phase != 'all':
        visible = dict(manifest, samples=[r for r in manifest['samples']
                                          if (r['split'] == 'test') == (phase == 'test')])
    inputs = runtime_rows(visible, cache) if prepared else visible['samples']
    rejected = {r['id'] for r in manifest['samples'] if prepared and r['input']['status'] == 'rejected'}
    rows = {split: [r for r in inputs if r['split'] == split]
            for split in ('train', 'validation', 'test')}

    def predict(selected):
        usable = [r for r in selected if r['id'] not in rejected]
        predictions = adapter.predict(model, usable) if usable else []
        return predictions + [dict(id=r['id'], probabilities=None) for r in selected if r['id'] in rejected]

    stop = protocol['epochs']
    if phase == 'test':
        if training_selection(job, state, file_hash(checkpoint)) != authorized:
            raise ContractError('Test checkpoint differs from barrier')
        stop = state['next_epoch']
    if max_epochs is not None:
        stop = min(stop, state['next_epoch'] + max_epochs)
    for index in range(state['next_epoch'], stop):
        if phase == 'train' and epoch_seconds is not None:
            available = phase_seconds - (time.monotonic() - started)
            if (protocol['epochs'] - index) * epoch_seconds >= available:
                write(out / 'progress.json', dict(state='budget_exhausted', next_epoch=state['next_epoch']),
                      replace=True)
                return
        write(out / 'progress.json', dict(state='training', epoch=index + 1), replace=True)
        training = json.loads(canonical([dict(id=r['id'], input=r['input'], label=r['label'])
                                         for r in rows['train'] if r['id'] not in rejected]))
        if not training:
            raise ContractError('No usable training clips')
        model.train_epoch(training, epoch=index + 1)
        metrics = score(rows['validation'], predict(rows['validation']), protocol['classes'])
        model_state = capture()
        state['history'].append(dict(epoch=index + 1, validation=metrics))
        if state['best'] is None or Fraction(metrics['uar_fraction']) > Fraction(state['best']['uar_fraction']):
            state['best'] = dict(epoch=index + 1, uar_fraction=metrics['uar_fraction'], model=model_state)
        state['model'] = model_state
        state['next_epoch'] = index + 1
        write(checkpoint, seal(state), replace=True)
        if binary:
            binary_state.prune(out, [state['model'], state['best']['model']])
    if state['next_epoch'] < protocol['epochs']:
        check_inputs()
        write(out / 'progress.json', dict(state='paused', next_epoch=state['next_epoch']), replace=True)
        return
    if phase == 'train':
        check_inputs()
        selection = training_selection(job, state, file_hash(checkpoint))
        if not (out / 'selection.json').exists():
            write(out / 'selection.json', seal(selection))
        elif unseal(read(out / 'selection.json')) != selection:
            raise ContractError('Selection changed')
        write(out / 'progress.json', dict(state='training_complete'), replace=True)
        return
    if protocol['mode'] == 'train_eval':
        restore(state['best']['model'])
    write(out / 'progress.json', dict(state='testing'), replace=True)
    predictions = predict(rows['test'])
    metrics = score(rows['test'], predictions, protocol['classes'])
    selected = None if state['best'] is None else {k: v for k, v in state['best'].items() if k != 'model'}
    check_inputs()
    write(evaluated, seal(dict(job_id=job_id, selected=selected, history=state['history'],
                               test=evaluation_rows(manifest), predictions=sorted(predictions, key=lambda r: r['id']),
                               metrics=metrics)))
