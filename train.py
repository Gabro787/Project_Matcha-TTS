"""Entraînement mono-GPU/CPU, validation et reprise au batch suivant."""
import argparse
from pathlib import Path
import json
import math
import time

import torch
from torch.utils.data import DataLoader, Subset

from data.dataset import LJSpeechDataset, collate_batch, read_filelist, validate_splits
from models.matcha import build_model
from runtime import (atomic_save, audio_config, load_config, move_batch, restore_rng,
                     rng_state, seed_everything, seed_worker, training_signature, synchronize)


def make_loader(dataset, config, epoch=0, start_batch=0, shuffle=False):
    settings = config['train']
    generator = torch.Generator().manual_seed(config['seed'] + epoch)
    indices = torch.randperm(len(dataset), generator=generator).tolist() if shuffle else list(range(len(dataset)))
    indices = indices[start_batch * settings['batch_size']:]
    # Générateur indépendant : créer un DataLoader ne doit pas consommer le RNG modèle.
    return DataLoader(Subset(dataset, indices), batch_size=settings['batch_size'],
                      num_workers=settings.get('num_workers', 0), collate_fn=collate_batch,
                      worker_init_fn=seed_worker, generator=generator,
                      pin_memory=settings.get('device', 'cpu').startswith('cuda'))


@torch.no_grad()
def validate(model, loader, device):
    state = rng_state()
    was_training = model.training
    model.eval()
    totals, count = {}, 0
    try:
        # Même bruit à chaque validation, sans modifier la suite de l'entraînement.
        seed_everything(12345)
        for batch in loader:
            batch = move_batch(batch, device)
            losses = model(batch['x'], batch['x_lengths'], batch['y'], batch['y_lengths'])
            size = batch['x'].shape[0]
            count += size
            for name, value in losses.items():
                totals[name] = totals.get(name, 0.0) + float(value) * size
        if not count:
            raise ValueError('Validation vide.')
        values = {k: v / count for k, v in totals.items()}
        if not all(math.isfinite(v) for v in values.values()):
            raise FloatingPointError('Pertes de validation non finies.')
        return values
    finally:
        restore_rng(state)
        model.train(was_training)


def run_training(config, resume=None, model=None):
    settings = config['train']
    if settings['batch_size'] <= 0 or settings['max_updates'] <= 0:
        raise ValueError('batch_size et max_updates doivent être positifs.')
    if settings['validate_every'] <= 0 or settings['checkpoint_every'] <= 0:
        raise ValueError('Les intervalles doivent être positifs.')
    device = torch.device(settings['device'])
    seed_everything(config['seed'])
    if settings.get('deterministic', False):
        torch.use_deterministic_algorithms(True)
    splits = {name: read_filelist(config['data'][name], config['data']['root'])
              for name in ('train', 'val', 'test')}
    validate_splits(splits)
    datasets = {name: LJSpeechDataset(records, audio_config(config), config['data'].get('cache_dir'))
                for name, records in splits.items() if name != 'test'}
    model = (model if model is not None else build_model(config['model'])).to(device)
    optimizer = torch.optim.Adam(model.parameters(), **config['optimizer'])
    use_amp = settings.get('amp', False) and device.type == 'cuda'
    scaler = torch.amp.GradScaler('cuda', enabled=use_amp)
    epoch, next_batch, step, best = 0, 0, 0, float('inf')
    train_peak = 0
    signature = training_signature(config)
    if resume:
        state = torch.load(resume, map_location='cpu', weights_only=False)
        if state['signature'] != signature:
            raise ValueError('Reprise refusée : configuration ou partitions différentes.')
        if state.get('amp_enabled') != use_amp:
            raise ValueError('Reprise refusée : mode AMP différent du checkpoint.')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        scaler.load_state_dict(state['scaler'])
        epoch, next_batch, step, best = (state[k] for k in ('epoch', 'next_batch', 'step', 'best'))
        train_peak = state.get('train_peak_allocated_bytes') or 0
        restore_rng(state['rng'])
    output = Path(settings['output_dir'])
    if not resume and (output / 'last.pt').exists():
        raise FileExistsError(f'{output}/last.pt existe : utiliser --resume ou un autre output_dir.')
    output.mkdir(parents=True, exist_ok=True)
    if step >= settings['max_updates']:
        return Path(resume)
    (output / 'config.json').write_text(json.dumps(config, indent=2), encoding='utf-8')
    batches_per_epoch = math.ceil(len(datasets['train']) / settings['batch_size'])
    val_loader = make_loader(datasets['val'], config)
    if device.type == 'cuda':
        torch.cuda.reset_peak_memory_stats(device)

    def save(name):
        atomic_save({'format_version': 1, 'config': config, 'signature': signature,
                     'model': model.state_dict(), 'optimizer': optimizer.state_dict(),
                     'scaler': scaler.state_dict(), 'amp_enabled': use_amp,
                     'epoch': epoch, 'next_batch': next_batch, 'step': step,
                     'best': best, 'rng': rng_state(), 'torch_version': str(torch.__version__),
                     'train_peak_allocated_bytes': train_peak if device.type == 'cuda' else None},
                    output / name)

    model.train()
    consecutive_overflows = 0
    while step < settings['max_updates']:
        if next_batch >= batches_per_epoch:
            epoch, next_batch = epoch + 1, 0
        loader = make_loader(datasets['train'], config, epoch, next_batch, shuffle=True)
        for batch in loader:
            if device.type == 'cuda':
                torch.cuda.reset_peak_memory_stats(device)
            synchronize(device)
            started = time.perf_counter()
            batch = move_batch(batch, device)
            optimizer.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, enabled=use_amp, dtype=torch.float16):
                losses = model(batch['x'], batch['x_lengths'], batch['y'], batch['y_lengths'])
            if not torch.isfinite(losses['loss']):
                raise FloatingPointError(f'Perte non finie à la mise à jour {step}.')
            scaler.scale(losses['loss']).backward()
            scaler.unscale_(optimizer)
            norm = torch.nn.utils.clip_grad_norm_(model.parameters(), settings.get('grad_clip', 5.0))
            if not use_amp and not torch.isfinite(norm):
                raise FloatingPointError(f'Gradient non fini à la mise à jour {step}.')
            old_scale = scaler.get_scale()
            scaler.step(optimizer)
            scaler.update()
            if device.type == 'cuda':
                train_peak = max(train_peak, torch.cuda.max_memory_allocated(device))
            next_batch += 1
            # Un overflow AMP consomme le batch, pas une mise à jour optimiseur.
            if scaler.get_scale() < old_scale:
                consecutive_overflows += 1
                if consecutive_overflows >= 100:
                    raise FloatingPointError('100 overflows AMP consécutifs ; vérifier les données et le modèle.')
                continue
            consecutive_overflows = 0
            step += 1
            synchronize(device)
            row = {'kind': 'train', 'step': step, 'epoch': epoch,
                   'update_seconds': time.perf_counter() - started,
                   **{k: float(v.detach()) for k, v in losses.items()}}
            if step % settings['validate_every'] == 0 or step == settings['max_updates']:
                metrics = validate(model, val_loader, device)
                row['val'] = metrics
                if metrics['loss'] < best:
                    best = metrics['loss']
                    save('best.pt')
            with open(output / 'metrics.jsonl', 'a', encoding='utf-8') as stream:
                stream.write(json.dumps(row) + '\n')
            if step % settings.get('log_every', 10) == 0 or step == settings['max_updates']:
                print(json.dumps(row), flush=True)
            if step % settings['checkpoint_every'] == 0 or step == settings['max_updates']:
                save('last.pt')
            if step >= settings['max_updates']:
                break
    return output / 'last.pt'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', default='configs/ljspeech.yaml')
    parser.add_argument('--resume', help='Checkpoint local de confiance.')
    args = parser.parse_args()
    run_training(load_config(args.config), args.resume)


if __name__ == '__main__':
    main()
