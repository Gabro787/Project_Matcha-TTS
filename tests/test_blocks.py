import torch

from models.blocks import (
    SinusoidalTimeEmbedding,
    TimeEmbedding,
    SnakeBeta,
    ConvBlock,
    ResidualBlock,
    SelfAttention,
    TransformerBlock
)


def test_sinusoidal_embedding_shape():
    t = torch.rand(4)

    model = SinusoidalTimeEmbedding(128)
    output = model(t)

    assert output.shape == (4, 128)


def test_sinusoidal_embedding_at_zero():
    t = torch.zeros(2)

    model = SinusoidalTimeEmbedding(128)
    output = model(t)

    assert torch.allclose(
        output[:, :64],
        torch.zeros(2, 64)
    )

    assert torch.allclose(
        output[:, 64:],
        torch.ones(2, 64)
    )


def test_time_embedding_shape():
    t = torch.rand(4)

    model = TimeEmbedding(128, 256)
    output = model(t)

    assert output.shape == (4, 256)


def test_snake_beta_shape():
    x = torch.randn(4, 64, 32)

    model = SnakeBeta(64)
    output = model(x)

    assert output.shape == x.shape


def test_snake_beta_value():
    x = torch.randn(2, 16, 32)

    model = SnakeBeta(16)
    output = model(x)

    expected = x + torch.sin(x)**2

    assert torch.allclose(
        output, expected, atol=1e-6
    )


def test_snake_beta_gradients():
    x = torch.randn(2, 16, 32, requires_grad=True)

    model = SnakeBeta(16)

    loss = model(x).square().mean()
    loss.backward()

    assert x.grad is not None
    assert model.alpha.grad is not None
    assert model.beta.grad is not None


def test_conv_block_shape():
    x = torch.randn(4, 80, 32)
    mask = torch.ones(4, 1, 32)

    model = ConvBlock(80, 128)
    output = model(x, mask)

    assert output.shape == (4, 128, 32)


def test_conv_block_padding():
    x = torch.randn(2, 80, 32)

    mask = torch.ones(2, 1, 32)
    mask[:, :, 20:] = 0

    model = ConvBlock(80, 128)
    output = model(x, mask)

    assert torch.count_nonzero(
        output[:, :, 20:]
    ).item() == 0


def test_residual_block_shape():
    x = torch.randn(4, 80, 32)
    t = torch.randn(4, 256)
    mask = torch.ones(4, 1, 32)

    model = ResidualBlock(80, 128, 256)
    output = model(x, t, mask)

    assert output.shape == (4, 128, 32)


def test_residual_block_time_conditioning():
    x = torch.randn(2, 64, 32)
    mask = torch.ones(2, 1, 32)

    t1 = torch.zeros(2, 128)
    t2 = torch.ones(2, 128)

    model = ResidualBlock(64, 64, 128)

    output1 = model(x, t1, mask)
    output2 = model(x, t2, mask)

    assert not torch.allclose(output1, output2)


def test_attention_shape():
    x = torch.randn(4, 128, 32)
    mask = torch.ones(4, 1, 32)

    model = SelfAttention(128, num_heads=2)
    output = model(x, mask)

    assert output.shape == x.shape


def test_attention_padding():
    x = torch.randn(2, 64, 32)

    mask = torch.ones(2, 1, 32)
    mask[:, :, 20:] = 0

    model = SelfAttention(64)
    output = model(x, mask)

    assert torch.count_nonzero(
        output[:, :, 20:]
    ).item() == 0


def test_attention_padding_invariance():
    x = torch.randn(2, 64, 32)

    mask = torch.ones(2, 1, 32)
    mask[:, :, 20:] = 0

    model = SelfAttention(64)
    model.eval()

    x_modified = x.clone()
    x_modified[:, :, 20:] = 100

    output1 = model(x, mask)
    output2 = model(x_modified, mask)

    assert torch.allclose(
        output1[:, :, :20],
        output2[:, :, :20],
        atol=1e-5
    )


def test_transformer_shape():
    x = torch.randn(4, 128, 32)
    mask = torch.ones(4, 1, 32)

    model = TransformerBlock(128)
    output = model(x, mask)

    assert output.shape == x.shape


def test_transformer_padding():
    x = torch.randn(2, 64, 32)

    mask = torch.ones(2, 1, 32)
    mask[:, :, 20:] = 0

    model = TransformerBlock(64)
    output = model(x, mask)

    assert torch.count_nonzero(
        output[:, :, 20:]
    ).item() == 0


def test_transformer_gradients():
    x = torch.randn(
        2, 64, 32, requires_grad=True
    )

    mask = torch.ones(2, 1, 32)

    model = TransformerBlock(64)

    output = model(x, mask)
    loss = output.square().mean()

    loss.backward()

    assert x.grad is not None

    for param in model.parameters():
        assert param.grad is not None
        assert torch.isfinite(param.grad).all()