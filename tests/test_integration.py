"""Intégration des trois lots avec le modèle configuré pour LJ Speech."""
import torch

from models.matcha import build_model


def test_three_losses_backward_and_synthesis(corpus):
    """Teste le vrai U-Net avec deux séquences de longueurs différentes."""
    torch.manual_seed(1234)
    model = build_model(corpus['model'])
    encoder = model.encoder
    x = torch.tensor([[2, 3, 4], [4, 2, 0]])
    x_lengths = torch.tensor([3, 2])
    y = torch.randn(2, 80, 12)
    y[1, :, 8:] = 0
    losses = model(x, x_lengths, y, torch.tensor([12, 8]))
    assert set(losses) == {'loss', 'duration_loss', 'prior_loss', 'cfm_loss'}
    assert all(torch.isfinite(v) for v in losses.values())
    losses['loss'].backward()
    for component in (encoder.embedding, encoder.duration_predictor, model.decoder):
        assert any(p.grad is not None and p.grad.abs().sum() > 0 for p in component.parameters())
    model.eval()
    generated = model.synthesize(x, x_lengths, n_steps=2)
    assert generated['mel'].shape[0:2] == (2, 80)
    assert generated['mel'].shape[-1] % 4 == 0

    assert torch.isfinite(generated['mel']).all()
    for mel, length in zip(generated['mel'], generated['lengths']):
        assert not mel[:, length:].count_nonzero()
