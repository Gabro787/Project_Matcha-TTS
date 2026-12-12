import math
import torch
import torch.nn as nn


class SinusoidalTimeEmbedding(nn.Module):
    """Create sinusoidal embeddings for flow matching time."""

    def __init__(self, dim):
        """Vérifie que la dimension permet des paires sinus et cosinus."""
        super().__init__()

        if dim < 4 or dim % 2 != 0:
            raise ValueError("dim must be even and at least 4")

        self.dim = dim

    def forward(self, t):
        """Transforme les temps [B] en vecteurs sinusoïdaux [B, dim]."""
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
        """Crée la projection temporelle à deux couches."""
        super().__init__()

        self.embedding = SinusoidalTimeEmbedding(dim)

        self.mlp = nn.Sequential(
            nn.Linear(dim, output_dim),
            nn.SiLU(),
            nn.Linear(output_dim, output_dim)
        )

    def forward(self, t):
        """Projette le temps dans la dimension des blocs résiduels."""
        return self.mlp(self.embedding(t))


class SnakeBeta(nn.Module):
    """Periodic activation with trainable parameters."""

    def __init__(self, channels):
        """Initialise une fréquence et une amplitude apprises par canal."""
        super().__init__()

        self.alpha = nn.Parameter(torch.zeros(channels))
        self.beta = nn.Parameter(torch.zeros(channels))

    def forward(self, x):
        """Applique la transformation périodique sur [B, C, T]."""
        alpha = self.alpha.exp().reshape(1, -1, 1)
        beta = self.beta.exp().reshape(1, -1, 1)

        return x + torch.sin(alpha * x)**2 / (beta + 1e-9)


class ConvBlock(nn.Module):
    """Masked one-dimensional convolution block."""

    def __init__(self, in_channels, out_channels, groups=8):
        """Associe convolution, normalisation de groupe et activation Mish."""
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
        """Masque les trames de padding avant et après le bloc."""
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
        """Crée les deux convolutions et les projections temporelle et résiduelle."""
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

        # La branche résiduelle reste apprise même à largeur constante.
        self.residual = nn.Conv1d(in_channels, out_channels, 1)

    def forward(self, x, time_embedding, mask):
        """Injecte le temps entre les convolutions et ajoute le résidu."""
        residual = self.residual(x * mask)

        h = self.block1(x, mask)

        time_features = self.time_projection(time_embedding)
        h = h + time_features.unsqueeze(-1)

        h = self.block2(h, mask)

        return (h + residual) * mask


class SelfAttention(nn.Module):
    """Multi-head self-attention over audio frames."""

    def __init__(self, channels, num_heads=2, head_dim=64, dropout=0.05):
        """Projette les canaux vers des têtes de largeur indépendante."""
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        width = num_heads * head_dim
        self.qkv = nn.Linear(channels, 3 * width, bias=False)
        self.output = nn.Sequential(nn.Linear(width, channels), nn.Dropout(dropout))

    def forward(self, x, mask):
        """Calcule l'attention entre trames valides et conserve [B, C, T]."""
        batch, _, frames = x.shape
        projected = self.qkv(x.transpose(1, 2))
        heads = projected.reshape(batch, frames, 3, self.num_heads, self.head_dim)
        q, k, v = heads.permute(2, 0, 3, 1, 4).unbind(0)
        valid = mask.unsqueeze(2).bool()
        attended = torch.nn.functional.scaled_dot_product_attention(
            q, k, v, attn_mask=valid
        )
        merged = attended.transpose(1, 2).reshape(batch, frames, -1)
        return self.output(merged).transpose(1, 2) * mask


class TransformerBlock(nn.Module):
    """Transformer block without positional embeddings."""

    def __init__(
        self,
        channels,
        num_heads=2,
        expansion=4,
        dropout=0.05,
        head_dim=64
    ):
        """Initialise attention et feed-forward avec activation SnakeBeta."""
        super().__init__()

        hidden_dim = channels * expansion

        self.norm1 = nn.LayerNorm(channels)
        self.norm2 = nn.LayerNorm(channels)

        self.attention = SelfAttention(
            channels, num_heads, head_dim, dropout
        )

        self.feed_forward = nn.Sequential(
            nn.Conv1d(channels, hidden_dim, 1),
            SnakeBeta(hidden_dim),
            nn.Dropout(dropout),
            nn.Conv1d(hidden_dim, channels, 1)
        )

    def forward(self, x, mask):
        # Attention with residual connection
        """Applique les deux sous-blocs avec normalisation et résidu."""
        h = self.norm1(x.transpose(1, 2))
        h = h.transpose(1, 2)

        x = (x + self.attention(h, mask)) * mask

        # Feed-forward network with residual connection
        h = self.norm2(x.transpose(1, 2))
        h = h.transpose(1, 2)

        h = self.feed_forward(h * mask)

        return (x + h) * mask
