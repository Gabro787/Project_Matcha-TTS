from copy import deepcopy
from pathlib import Path
import random

import numpy as np
import pytest
import torch

from runtime import (atomic_save, restore_rng, rng_state, seed_everything,
                     training_signature)
from train import make_loader, run_training, validate


class TinyTrainingModel(torch.nn.Module):
    """Double de test uniquement : aucune synthèse réaliste revendiquée."""
    def __init__(self):
        super().__init__()
        self.conv = torch.nn.Conv1d(80, 80, 1)
        self.dropout = torch.nn.Dropout(.2)

    def forward(self, x, x_lengths, y, y_lengths):
        error = (self.dropout(self.conv(y)) - torch.randn_like(y)).square()
        mask = torch.arange(y.shape[-1])[None].to(y.device) < y_lengths[:, None]
        loss = (error * mask[:, None]).sum() / (80 * mask.sum())
        return {'loss': loss, 'cfm_loss': loss}


def new_model():
    seed_everything(18)
    return TinyTrainingModel()


def test_rng_roundtrip():
    seed_everything(12)
    state = rng_state()
    expected = (random.random(), np.random.rand(), torch.rand(3))
    restore_rng(state)
    assert random.random() == expected[0]
    assert np.random.rand() == expected[1]
    torch.testing.assert_close(torch.rand(3), expected[2], rtol=0, atol=0)


def test_resume_matches_uninterrupted_across_epoch(corpus, tmp_path):
    full = deepcopy(corpus)
    full['train'].update(max_updates=6, output_dir=str(tmp_path / 'full'))
    run_training(full, model=new_model())
    resumed = deepcopy(corpus)
    resumed['train'].update(max_updates=2, output_dir=str(tmp_path / 'resumed'))
    checkpoint = run_training(resumed, model=new_model())
    saved = torch.load(checkpoint, weights_only=False)
    assert saved['step'] == 2 and saved['next_batch'] == 2
    resumed['train']['max_updates'] = 6
    run_training(resumed, resume=checkpoint, model=new_model())
    expected = torch.load(tmp_path / 'full' / 'last.pt', weights_only=False)
    actual = torch.load(checkpoint, weights_only=False)
    assert actual['step'] == 6
    assert actual['epoch'] == expected['epoch']
    assert actual['next_batch'] == expected['next_batch']
    for key in expected['model']:
        torch.testing.assert_close(actual['model'][key], expected['model'][key], rtol=0, atol=0)
    for key in expected['optimizer']['state']:
        for field in ('step', 'exp_avg', 'exp_avg_sq'):
            torch.testing.assert_close(actual['optimizer']['state'][key][field],
                                       expected['optimizer']['state'][key][field], rtol=0, atol=0)


def test_resume_rejects_changed_optimizer(corpus):
    checkpoint = run_training(corpus, model=new_model())
    corpus['optimizer']['lr'] *= 10
    with pytest.raises(ValueError, match='configuration'):
        run_training(corpus, resume=checkpoint, model=new_model())


def test_existing_run_requires_resume(corpus):
    run_training(corpus, model=new_model())
    with pytest.raises(FileExistsError, match='resume'):
        run_training(corpus, model=new_model())


def test_resume_at_budget_returns_existing_checkpoint(corpus):
    checkpoint = run_training(corpus, model=new_model())
    assert run_training(corpus, resume=checkpoint, model=new_model()) == checkpoint


def test_validation_restores_rng_and_mode():
    model = new_model()
    model.train()
    batch = {'x': torch.ones(1, 2, dtype=torch.long), 'x_lengths': torch.tensor([2]),
             'y': torch.ones(1, 80, 8), 'y_lengths': torch.tensor([8])}
    state = rng_state()
    first = validate(model, [batch], 'cpu')
    assert model.training
    torch.testing.assert_close(rng_state()['torch'], state['torch'], rtol=0, atol=0)
    assert first == validate(model, [batch], 'cpu')


def test_missing_dependencies_are_explicit(corpus):
    from models.matcha import build_model
    corpus['model']['decoder']['target'] = 'models.decoder:MissingDecoder'
    with pytest.raises(RuntimeError, match='Décodeur'):
        build_model(corpus['model'])
