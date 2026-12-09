import torch

from models.decoder import (
    Downsample,
    Upsample,
    Decoder
)


def create_decoder():
    return Decoder(
        mel_dim=80,
        channels=(32, 64, 64),
        time_dim=128,
        num_heads=2
    )


def test_downsample_shape():
    x = torch.randn(2, 32, 64)
    mask = torch.ones(2, 1, 64)

    model = Downsample(32, 64)

    output, new_mask = model(x, mask)

    assert output.shape == (2, 64, 32)
    assert new_mask.shape == (2, 1, 32)


def test_downsample_mask():
    x = torch.randn(2, 32, 64)

    mask = torch.ones(2, 1, 64)
    mask[:, :, 40:] = 0

    model = Downsample(32, 64)

    output, new_mask = model(x, mask)

    assert torch.count_nonzero(
        output[:, :, 20:]
    ).item() == 0

    assert new_mask.sum().item() == 40


def test_downsample_odd_length():
    x = torch.randn(2, 32, 65)
    mask = torch.ones(2, 1, 65)

    model = Downsample(32, 64)

    output, new_mask = model(x, mask)

    assert output.shape == (2, 64, 33)
    assert new_mask.shape == (2, 1, 33)


def test_upsample_shape():
    x = torch.randn(2, 64, 32)
    mask = torch.ones(2, 1, 32)

    model = Upsample(64, 32)

    output = model(x, mask, 64)

    assert output.shape == (2, 32, 64)


def test_upsample_odd_length():
    x = torch.randn(2, 64, 33)
    mask = torch.ones(2, 1, 33)

    model = Upsample(64, 32)

    output = model(x, mask, 65)

    assert output.shape == (2, 32, 65)


def test_decoder_output_shape():
    x = torch.randn(2, 80, 32)
    mu = torch.randn_like(x)
    t = torch.rand(2)
    mask = torch.ones(2, 1, 32)

    model = create_decoder()

    output = model(x, t, mu, mask)

    assert output.shape == x.shape


def test_decoder_odd_length():
    x = torch.randn(2, 80, 35)
    mu = torch.randn_like(x)
    t = torch.rand(2)
    mask = torch.ones(2, 1, 35)

    model = create_decoder()

    output = model(x, t, mu, mask)

    assert output.shape == x.shape


def test_decoder_padding():
    x = torch.randn(2, 80, 32)
    mu = torch.randn_like(x)
    t = torch.rand(2)

    mask = torch.ones(2, 1, 32)
    mask[:, :, 20:] = 0

    model = create_decoder()

    output = model(x, t, mu, mask)

    assert torch.count_nonzero(
        output[:, :, 20:]
    ).item() == 0


def test_decoder_padding_invariance():
    x = torch.randn(2, 80, 32)
    mu = torch.randn_like(x)
    t = torch.rand(2)

    mask = torch.ones(2, 1, 32)
    mask[:, :, 20:] = 0

    model = create_decoder()
    model.eval()

    x_modified = x.clone()
    mu_modified = mu.clone()

    x_modified[:, :, 20:] = 100
    mu_modified[:, :, 20:] = 100

    output1 = model(x, t, mu, mask)

    output2 = model(
        x_modified, t, mu_modified, mask
    )

    assert torch.allclose(
        output1, output2, atol=1e-5
    )


def test_decoder_time_conditioning():
    x = torch.randn(2, 80, 32)
    mu = torch.randn_like(x)
    mask = torch.ones(2, 1, 32)

    model = create_decoder()
    model.eval()

    output1 = model(
        x, torch.zeros(2), mu, mask
    )

    output2 = model(
        x, torch.ones(2), mu, mask
    )

    assert not torch.allclose(output1, output2)


def test_decoder_text_conditioning():
    x = torch.randn(2, 80, 32)
    t = torch.rand(2)
    mask = torch.ones(2, 1, 32)

    model = create_decoder()
    model.eval()

    output1 = model(
        x, t, torch.zeros_like(x), mask
    )

    output2 = model(
        x, t, torch.ones_like(x), mask
    )

    assert not torch.allclose(output1, output2)


def test_decoder_gradients():
    x = torch.randn(
        2, 80, 32, requires_grad=True
    )

    mu = torch.randn_like(x)
    t = torch.rand(2)
    mask = torch.ones(2, 1, 32)

    model = create_decoder()

    output = model(x, t, mu, mask)

    loss = output.square().mean()
    loss.backward()

    assert x.grad is not None
    assert torch.isfinite(x.grad).all()

    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()


def test_decoder_finite_output():
    x = torch.randn(2, 80, 32)
    mu = torch.randn_like(x)
    t = torch.rand(2)
    mask = torch.ones(2, 1, 32)

    model = create_decoder()

    output = model(x, t, mu, mask)

    assert torch.isfinite(output).all()