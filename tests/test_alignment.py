"""Contrôle du chemin MAS et des pertes sur un cas calculable à la main."""
import math

import torch

from models.alignment import align_for_training, maximum_path


def test_known_alignment_and_losses():
    """Les six trames doivent suivre les durées [2, 1, 3]."""
    mu = torch.tensor([[[1., 5., 9., 0.]]], requires_grad=True)
    mask = torch.tensor([[[1., 1., 1., 0.]]])
    mel = torch.tensor([[[1., 1., 5., 9., 9., 9., 100.]]])
    log_d = torch.tensor([[[2., 1., 3., 1.]]]).log().requires_grad_()
    out = align_for_training(mu, log_d, mask, torch.tensor([3]), mel, torch.tensor([6]))
    assert out['target_durations'].tolist() == [[[2, 1, 3, 0]]]
    torch.testing.assert_close(out['mu'], mel * out['mel_mask'])
    assert out['duration_loss'].item() < 1e-10
    assert abs(out['prior_loss'].item() - math.log(2 * math.pi) / 2) < 1e-6
    assert not out['alignment'].requires_grad
    out['mu'].sum().backward()
    torch.testing.assert_close(mu.grad, out['target_durations'])


def test_mas_chooses_global_path():
    """Avancer trop tôt rapporte 1 mais fait perdre le score 10 suivant."""
    scores = torch.tensor([[[0., 0., 10., 0.], [0., 1., 0., 0.]]])
    path = maximum_path(scores, torch.tensor([2]), torch.tensor([4]))
    assert path.argmax(dim=1).tolist() == [[0, 0, 0, 1]]
