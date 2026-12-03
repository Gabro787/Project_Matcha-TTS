import torch

from models.text_encoder import TextEncoder, RotaryPositionalEmbedding


def has_gradient(module):
    """Indique si au moins un paramètre possède un gradient non nul."""
    return any(
        parameter.grad is not None
        and parameter.grad.abs().sum().item() > 0
        for parameter in module.parameters()
    )


def test_text_encoder():
    """Vérifie les formes, le padding et le trajet des gradients."""
    torch.manual_seed(42)

    # Dimensions de la configuration officielle de l'encodeur.
    model = TextEncoder(
        vocab_size=178,
        channels=192,
        n_mels=80,
        filter_channels=768,
        num_heads=2,
        num_layers=6,
        kernel_size=3,
        dropout=0.1,
        duration_filter_channels=256,
        duration_kernel_size=3,
        duration_dropout=0.1,
        use_prenet=True,
    )

    # Désactive le dropout pour comparer des résultats déterministes.
    # Cela ne désactive pas le calcul des gradients.
    model.eval()

    phoneme_ids = torch.tensor([
        [4, 12, 7, 9, 3],
        [9,  3, 6, 0, 0],
    ], dtype=torch.long)
    lengths = torch.tensor([5, 3])

    mu, log_durations, mask = model(phoneme_ids, lengths)

    assert mu.shape == (2, 80, 5)
    assert log_durations.shape == (2, 1, 5)
    assert mask.shape == (2, 1, 5)
    assert torch.isfinite(mu).all()
    assert torch.isfinite(log_durations).all()

    expected_mask = torch.tensor([
        [[1, 1, 1, 1, 1]],
        [[1, 1, 1, 0, 0]],
    ], dtype=mask.dtype)

    assert torch.equal(mask, expected_mask)
    assert torch.count_nonzero(mu[1, :, 3:]).item() == 0
    assert torch.count_nonzero(log_durations[1, :, 3:]).item() == 0
    print("OK : dimensions, valeurs finies et masque.")

    # Modifier les identifiants du padding ne doit pas changer les sorties.
    changed_ids = phoneme_ids.clone()
    changed_ids[1, 3:] = torch.tensor([15, 21])

    with torch.no_grad():
        changed_mu, changed_durations, _ = model(changed_ids, lengths)

    torch.testing.assert_close(mu.detach(), changed_mu)
    torch.testing.assert_close(log_durations.detach(), changed_durations)
    print("OK : les identifiants du padding n'influencent pas les sorties.")

    # Loss artificielle : sert seulement à vérifier le détachement.
    model.zero_grad(set_to_none=True)
    duration_loss = (
        (log_durations - 1.0).square() * mask
    ).sum() / mask.sum()
    duration_loss.backward()

    assert has_gradient(model.duration_predictor)

    for name, parameter in model.named_parameters():
        if not name.startswith("duration_predictor."):
            assert parameter.grad is None, (
                f"Gradient inattendu depuis la loss de durée : {name}"
            )

    print("OK : la loss de durée atteint uniquement son prédicteur.")

    # Nouveau passage pour tester la branche acoustique séparément.
    model.zero_grad(set_to_none=True)
    mu, _, mask = model(phoneme_ids, lengths)

    acoustic_loss = (mu.square() * mask).sum() / (
        mask.sum() * mu.size(1)
    )
    acoustic_loss.backward()

    assert has_gradient(model.acoustic_projection)
    assert has_gradient(model.encoder)
    assert has_gradient(model.prenet)
    assert has_gradient(model.embedding)
    assert all(
        parameter.grad is None
        for parameter in model.duration_predictor.parameters()
    )

    print("OK : la loss acoustique remonte jusqu'aux embeddings.")


def test_rope_cache():
    """Vérifie la réutilisation et l'agrandissement du cache RoPE."""
    rope = RotaryPositionalEmbedding(rotary_dim=4)

    x = torch.randn(2, 2, 5, 8)
    output = rope(x)

    cached_cos = rope.cos_cache
    cached_sin = rope.sin_cache

    shorter_output = rope(x[:, :, :3, :])

    assert rope.cos_cache is cached_cos
    assert rope.sin_cache is cached_sin
    torch.testing.assert_close(
        shorter_output, output[:, :, :3, :]
    )

    longer_x = torch.randn(2, 2, 7, 8)
    longer_output = rope(longer_x)

    assert rope.cos_cache.size(2) == 7
    assert rope.sin_cache.size(2) == 7

    # Compare le cache agrandi à un calcul avec un module neuf.
    fresh_rope = RotaryPositionalEmbedding(rotary_dim=4)
    torch.testing.assert_close(longer_output, fresh_rope(longer_x))

    # Les composantes hors rotation doivent rester identiques.
    torch.testing.assert_close(longer_output[..., 4:], longer_x[..., 4:])
    print("OK : réutilisation et agrandissement du cache RoPE.")


if __name__ == "__main__":
    test_text_encoder()
    test_rope_cache()
    print("\nTous les tests sont passés.")