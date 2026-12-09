import torch
import pytest

from models.cfm import ConditionalFlowMatching


def create_model():
    return ConditionalFlowMatching(
        mel_dim=80,
        channels=(32, 64, 64),
        time_dim=128,
        num_heads=2
    )


def create_data():
    B, M, T = 2, 80, 32

    x1 = torch.randn(B, M, T)
    mu = torch.randn_like(x1)
    mask = torch.ones(B, 1, T)

    return x1, mu, mask


def test_cfm_loss_scalar():
    model = create_model()

    x1, mu, mask = create_data()

    loss = model(x1, mu, mask)

    assert loss.ndim == 0


def test_cfm_loss_finite():
    model = create_model()

    x1, mu, mask = create_data()

    loss = model(x1, mu, mask)

    assert torch.isfinite(loss)
    assert loss.item() >= 0


def test_cfm_backward():
    model = create_model()

    x1, mu, mask = create_data()

    loss = model(x1, mu, mask)

    loss.backward()

    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_cfm_optimizer_step():
    model = create_model()

    x1, mu, mask = create_data()

    optimizer = torch.optim.Adam(
        model.parameters(), lr=1e-4
    )

    # Save the initial parameters
    initial_params = [
        p.detach().clone()
        for p in model.parameters()
    ]

    optimizer.zero_grad()

    loss = model(x1, mu, mask)

    loss.backward()

    optimizer.step()

    # Check that at least one parameter changed
    updated = any(
        not torch.equal(before, after.detach())
        for before, after in zip(
            initial_params,
            model.parameters()
        )
    )

    assert updated


def test_cfm_generation_shape():
    model = create_model()
    model.eval()

    _, mu, mask = create_data()

    output = model.generate(
        mu, mask, n_steps=4
    )

    assert output.shape == mu.shape


def test_cfm_generation_finite():
    model = create_model()
    model.eval()

    _, mu, mask = create_data()

    output = model.generate(
        mu, mask, n_steps=4
    )

    assert torch.isfinite(output).all()


def test_cfm_generation_padding():
    model = create_model()
    model.eval()

    _, mu, mask = create_data()

    mask[:, :, 20:] = 0

    output = model.generate(
        mu, mask, n_steps=4
    )

    assert torch.count_nonzero(
        output[:, :, 20:]
    ).item() == 0


def test_cfm_generation_no_grad():
    model = create_model()
    model.eval()

    _, mu, mask = create_data()

    output = model.generate(
        mu, mask, n_steps=4
    )

    assert not output.requires_grad


def test_cfm_generation_odd_length():
    model = create_model()
    model.eval()

    mu = torch.randn(2, 80, 35)
    mask = torch.ones(2, 1, 35)

    output = model.generate(
        mu, mask, n_steps=4
    )

    assert output.shape == mu.shape


def test_cfm_generation_reproducibility():
    model = create_model()
    model.eval()

    _, mu, mask = create_data()

    torch.manual_seed(42)

    output1 = model.generate(
        mu, mask, n_steps=4
    )

    torch.manual_seed(42)

    output2 = model.generate(
        mu, mask, n_steps=4
    )

    assert torch.allclose(
        output1, output2, atol=1e-5
    )


def test_cfm_invalid_steps():
    model = create_model()
    model.eval()

    _, mu, mask = create_data()

    with pytest.raises(ValueError):
        model.generate(mu, mask, n_steps=0)


def test_cfm_invalid_temperature():
    model = create_model()
    model.eval()

    _, mu, mask = create_data()

    with pytest.raises(ValueError):
        model.generate(
            mu, mask, temperature=-1
        )