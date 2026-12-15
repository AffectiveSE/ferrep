"""Check training and resuming of the SVFAP adapter on two training clips."""
import argparse
import gc
import importlib.util
import json
import time
from pathlib import Path
from ferrep.binary_state import assets, load, save
from ferrep.prepared_cache import verify_cache
from ferrep.prepared_inputs import load_metadata, runtime_rows
from ferrep.resources import environment, require_profile, snapshot
from ferrep.runner import core_identity
from ferrep.storage import file_hash, read, seal, write


def qualification_config(full_shape, device='cuda'):
    if full_shape and device != 'cuda':
        raise ValueError('Full shape requires GPU')
    return dict(device=device, microbatch=16 if full_shape else 2, accumulation=6 if full_shape else 2,
                diagnostic_updates=1, schedule_epochs=100 if full_shape else 2)


def main():
    parser = argparse.ArgumentParser()
    for opt in ('cache', 'assets', 'output'):
        parser.add_argument('--' + opt, required=True, type=Path)
    parser.add_argument('--adapter', type=Path, default=Path(__file__).with_name('adapter.py'))
    parser.add_argument('--device', choices=('cuda',), default='cuda')
    parser.add_argument('--resource-profile', type=Path)
    parser.add_argument('--full-shape', action='store_true', help='Use the full training batch, still with two updates')
    args = parser.parse_args()
    profile = read(args.resource_profile) if args.resource_profile else None
    require_profile(profile)
    if (args.device == 'cuda') != (profile is not None):
        raise ValueError('CUDA check requires explicit remote profile; CPU uses local cap')
    start = time.monotonic()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    report = dict(schema='ferrep.method-startup-failure.v1', status='FAIL',
                  method_source_sha256=file_hash(args.adapter), assets={}, core=core_identity(),
                  environment=None, charged_seconds=None, details={})
    phase = 'assets'
    try:
        identity, paths = assets(read(args.assets))
        report['assets'] = identity
        phase = 'environment'
        env = environment(profile)
        report.update(schema='ferrep.method-check.v1', environment=env)
        phase = 'cache_verification'
        verify_cache(args.cache, decode_images=False, resource_profile=profile)
        manifest, _ = load_metadata(args.cache)
        selected = [r for r in runtime_rows(manifest, args.cache)
                    if r['split'] == 'train' and r['input'].get('kind') == 'ordered-rgb-frames-v1'][:2]
        if len(selected) != 2:
            raise ValueError('Two usable training clips required')
        samples = [{k: r[k] for k in ('id', 'label', 'input')} for r in selected]
        sources = [dict(id=r['id'], split='train', original_index_sha256=r['input']['index_sha256'],
                        frames=r['input']['frames']) for r in selected]
        phase = 'model'
        import torch
        spec = importlib.util.spec_from_file_location('external_svfap', args.adapter)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        config = qualification_config(args.full_shape, args.device)

        def create():
            return module.SVFAPAdapter(config=config, classes=manifest['classes'], seed=20261117, assets=paths)

        model = create()
        before = model.encoder_fingerprint()
        model.train_epoch(samples, epoch=1)
        updated = before != model.encoder_fingerprint()
        first = model.state_fingerprint()
        checkpoint = save(model, out)
        model.train_epoch(samples, epoch=2)
        expected = model.state_fingerprint()
        input_only = [{k: r[k] for k in ('id', 'input')} for r in samples]
        predictions = model.predict(input_only)
        if model.state_fingerprint() != expected:
            raise ValueError('Prediction changed state')
        del model
        gc.collect()
        if args.device == 'cuda':
            torch.cuda.empty_cache()
        model = create()
        load(model, out, checkpoint)
        if model.state_fingerprint() != first:
            raise ValueError('Checkpoint restoration differs')
        model.train_epoch(samples, epoch=2)
        resumed = model.state_fingerprint()
        if resumed != expected or model.predict(input_only) != predictions or not updated:
            raise ValueError('Exact resume/encoder update diagnostic failed')
        peak = torch.cuda.max_memory_allocated() if args.device == 'cuda' else None
        report['status'] = 'PASS'
        report['details'] = dict(exact_resume=True, encoder_updated=True,
                                 validation_data_used=False, test_data_used=False, quality_metrics_computed=False,
                                 training_sources=sources, config=config, full_shape=args.full_shape,
                                 classes=manifest['classes'],
                                 full_recipe_config=dict(config, diagnostic_updates=None) if args.full_shape else None,
                                 state_sha256=resumed, torch=str(torch.__version__),
                                 cuda=torch.version.cuda, packages=model.packages, loading=model.loading,
                                 resources=snapshot(), gpu_peak_allocated=peak,
                                 note='Two short epochs, one update each; replay second epoch. '
                                      'Two training clips only, real augmentation, mixup/cutmix and declared '
                                      'accumulation. Diagnostic epoch size, not a full-epoch benchmark.')
    except Exception as error:
        report['details'] = dict(error=f'{type(error).__name__}: {error}', resources=snapshot(), phase=phase,
                                 model_loaded=phase == 'model')
        raise
    finally:
        report['charged_seconds'] = time.monotonic() - start + 1.
        write(out / 'result.json', seal(report))
        print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
