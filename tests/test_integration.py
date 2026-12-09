"""S'active après fusion des lots 1 et 2 ; utilise leurs vraies interfaces."""
import pytest
import torch

pytest.importorskip('models.text_encoder', reason='Lot 1 à fusionner.')
pytest.importorskip('models.alignment', reason='Lot 1 à fusionner.')
pytest.importorskip('models.flow_matching', reason='Lot 2 à fusionner.')

from models.text_encoder import TextEncoder
from models.matcha import MatchaTTS


class TestVelocity(torch.nn.Module):
    # Double de test pour le U-Net manquant. Ne fait pas partie du modèle livré.
    __test__ = False
    def __init__(self):
        super().__init__()
        self.proj = torch.nn.Conv1d(160, 80, 1)

    def forward(self, x, t, mu, mask):
        return self.proj(torch.cat([x, mu], dim=1)) * mask


def test_three_losses_backward_and_synthesis():
    encoder = TextEncoder(178, 16, 80, 32, 2, 1, 3, 0., 16, 3, 0.)
    model = MatchaTTS(encoder, TestVelocity())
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
