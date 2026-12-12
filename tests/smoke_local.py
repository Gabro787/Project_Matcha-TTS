"""Essai CPU explicite : python -m pytest -qs tests/smoke_local.py."""
import torch

from runtime import load_trained_model
from train import run_training


def test_full(corpus):
    """Entraîne sur des WAV artificiels, reprend à 5 et synthétise à 10 updates."""
    corpus['train'].update(max_updates=5, validate_every=5, checkpoint_every=5)
    path = run_training(corpus)
    corpus['train']['max_updates'] = 10
    run_training(corpus, resume=path)
    assert torch.load(path, map_location='cpu', weights_only=False)['step'] == 10
    model, _ = load_trained_model(path, 'cpu')
    print('Paramètres acoustiques :', sum(p.numel() for p in model.parameters()))
    for n in (2, 4, 10):
        y = model.synthesize(torch.tensor([[0, 15, 0, 9, 0]]), torch.tensor([5]), n_steps=n)
        print(n, y['mel'].shape)
        assert torch.isfinite(y['mel']).all()
