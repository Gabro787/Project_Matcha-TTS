import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Create sinusoidal embeddings for flow matching time."""

    def __init__(self, dim):
        super().__init__()

        if dim < 4 or dim % 2 != 0:
            raise ValueError("dim must be even and at least 4")

        self.dim = dim

    def forward(self, t):
        half_dim = self.dim // 2

        frequencies = torch.exp(
            -math.log(10000)
            * torch.arange(
                half_dim, device=t.device, dtype=t.dtype
            )
            / (half_dim - 1)
        )

        angles = 1000 * t.unsqueeze(1) * frequencies

        return torch.cat(
            [angles.sin(), angles.cos()], dim=-1
        )


class TimeEmbedding(nn.Module):
    """Project the sinusoidal time embedding."""

    def __init__(self, dim, output_dim):
        super().__init__()

        self.embedding = SinusoidalTimeEmbedding(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim)
        )

    def forward(self, t):
        return self.mlp(self.embedding(t))


class SnakeBeta(nn.Module):
    """Periodic activation with trainable parameters."""

    def __init__(self, channels):
        super().__init__()

        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        alpha = self.alpha.exp().reshape(1, -1, 1)
        beta = self.beta.exp().reshape(1, -1, 1)

        return x + torch.sin(alpha * x)**2 / (beta + 1e-9)


class ConvBlock(nn.Module):
    """Masked one-dimensional convolution block."""

    def __init__(self, in_channels, out_channels, groups=8):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            padding=1
        )

        self.norm = nn.GroupNorm(groups, out_channels)
        self.activation = nn.Mish()

    def forward(self, x, mask):
        x = self.conv(x * mask)
        x = self.norm(x)
        x = self.activation(x)

        return x * mask


class ResidualBlock(nn.Module):
    """Residual convolution block with time conditioning."""

    def __init__(
        self,
        in_channels,
        out_channels,
        time_dim,
        groups=8
    ):
        super().__init__()

        self.block1 = ConvBlock(
            in_channels, out_channels, groups
        )

        self.block2 = ConvBlock(
            out_channels, out_channels, groups
        )

        self.time_projection = nn.Sequential(
            nn.Mish(),
            nn.Linear(time_dim, out_channels)
        )

        if in_channels != out_channels:
            self.residual = nn.Conv1d(
                in_channels, out_channels, kernel_size=1
            )
        else:
            self.residual = nn.Identity()

    def forward(self, x, time_embedding, mask):
        residual = self.residual(x * mask)

        h = self.block1(x, mask)

        time_features = self.time_projection(time_embedding)
        h = h + time_features.unsqueeze(-1)

        h = self.block2(h, mask)

        return (h + residual) * mask


class SelfAttention(nn.Module):
    """Multi-head self-attention over audio frames."""

    def __init__(self, channels, num_heads=2):
        super().__init__()

        self.attention = nn.MultiheadAttention(
            embed_dim=channels,
            num_heads=num_heads,
            batch_first=True
        )

    def forward(self, x, mask):
        # Convert (B, C, T) to (B, T, C)
        h = x.transpose(1, 2)

        # True values indicate padding
        padding_mask = ~mask.squeeze(1).bool()

        # Avoid fully masked attention rows
        safe_mask = padding_mask.clone()
        safe_mask[:, 0] = (
            safe_mask[:, 0] & ~padding_mask.all(dim=1)
        )

        h, _ = self.attention(
            h, h, h,
            key_padding_mask=safe_mask,
            need_weights=False
        )

        # Convert back to (B, C, T)
        return h.transpose(1, 2) * mask


class TransformerBlock(nn.Module):
    """Transformer block without positional embeddings."""

    def __init__(
        self,
        channels,
        num_heads=2,
        expansion=4,
        dropout=0.0
    ):
        super().__init__()

        hidden_dim = channels * expansion

        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

        self.attention = SelfAttention(
            channels, num_heads
        )

        self.feed_forward = nn.Sequential(
            nn.Conv1d(channels, hidden_dim, 1),
            SnakeBeta(hidden_dim),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, channels, 1)
        )

    def forward(self, x, mask):
        # Attention with residual connection
        h = self.norm1(x.transpose(1, 2))
        h = h.transpose(1, 2)

        x = (x + self.attention(h, mask)) * mask

        # Feed-forward network with residual connection
        h = self.norm2(x.transpose(1, 2))
        h = h.transpose(1, 2)

        h = self.feed_forward(h * mask)

        return (x + h) * mask