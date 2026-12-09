"""Configuration, reproductibilité et checkpoints du lot 3."""
from dataclasses import fields
from hashlib import sha256
from pathlib import Path
import json
import os
import random
import tempfile

import numpy as np
import torch
import yaml

from data.processing import AudioConfig


def load_config(path):
    config = yaml.safe_load(Path(path).read_text(encoding='utf-8'))
    audio_config(config)  # échouer immédiatement sur une clé audio inconnue
    return config


def audio_config(config):
    audio = config['audio']
    unknown = set(audio) - {f.name for f in fields(AudioConfig)}
    if unknown:
        raise ValueError(f'Clés audio inconnues : {unknown}')
    return AudioConfig(**audio)


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def seed_worker(worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def rng_state():
    return {'python': random.getstate(), 'numpy': np.random.get_state(),
            'torch': torch.get_rng_state(),
            'cuda': torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None}


def restore_rng(state):
    random.setstate(state['python'])
    np.random.set_state(state['numpy'])
    torch.set_rng_state(state['torch'].cpu())
    if state['cuda'] is not None and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state['cuda']])


def atomic_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, temp = tempfile.mkstemp(dir=path.parent, suffix='.tmp')
    os.close(fd)
    try:
        torch.save(payload, temp)
        os.replace(temp, path)
    finally:
        Path(temp).unlink(missing_ok=True)


def file_hash(path):
    digest = sha256()
    with open(path, 'rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def training_signature(config):
    """Interdit une reprise silencieuse avec d'autres données/hyperparamètres."""
    selected = {k: config[k] for k in ('seed', 'audio', 'model', 'optimizer')}
    selected['batch_size'] = config['train']['batch_size']
    selected['amp'] = config['train'].get('amp', False)
    selected['grad_clip'] = config['train'].get('grad_clip', 5.0)
    selected['splits'] = {name: file_hash(config['data'][name]) for name in ('train', 'val', 'test')}
    return sha256(json.dumps(selected, sort_keys=True).encode()).hexdigest()


def move_batch(batch, device):
    return {k: v.to(device) if torch.is_tensor(v) else v for k, v in batch.items()}


def load_trained_model(checkpoint_path, device):
    from models.matcha import build_model
    # Checkpoints locaux de confiance : contiennent aussi RNG/optimiseur NumPy.
    checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=False)
    model = build_model(checkpoint['config']['model']).to(device)
    model.load_state_dict(checkpoint['model'])
    model.eval()
    return model, checkpoint['config']


def synchronize(device):
    if torch.device(device).type == 'cuda':
        torch.cuda.synchronize(device)
    elif torch.device(device).type == 'mps':
        torch.mps.synchronize()
