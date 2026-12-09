import torch
import torch.nn as nn
import torch.nn.functional as F

from models.blocks import (
    TimeEmbedding,
    ResidualBlock,
    TransformerBlock,
    ConvBlock
)


class Downsample(nn.Module):
    """Reduce the temporal resolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.Conv1d(
            in_channels,
            out_channels,
            kernel_size=3,
            stride=2,
            padding=1
        )

    def forward(self, x, mask):
        x = self.conv(x * mask)

        mask = mask[:, :, ::2]

        return x * mask, mask


class Upsample(nn.Module):
    """Increase the temporal resolution."""

    def __init__(self, in_channels, out_channels):
        super().__init__()

        self.conv = nn.ConvTranspose1d(
            in_channels,
            out_channels,
            kernel_size=4,
            stride=2,
            padding=1
        )

    def forward(self, x, mask, target_length):
        x = self.conv(x * mask)

        # Match the skip connection length
        x = x[:, :, :target_length]

        return x


class Decoder(nn.Module):
    """Conditional U-Net for flow matching."""

    def __init__(
        self,
        mel_dim=80,
        channels=(128, 256, 256),
        time_dim=256,
        num_heads=2,
        groups=8
    ):
        super().__init__()

        c1, c2, c3 = channels

        self.time_embedding = TimeEmbedding(
            c1, time_dim
        )

        # First encoder level
        self.down_block1 = ResidualBlock(
            2 * mel_dim, c1, time_dim, groups
        )

        self.down_attention1 = TransformerBlock(
            c1, num_heads
        )

        self.downsample1 = Downsample(c1, c2)

        # Second encoder level
        self.down_block2 = ResidualBlock(
            c2, c2, time_dim, groups
        )

        self.down_attention2 = TransformerBlock(
            c2, num_heads
        )

        self.downsample2 = Downsample(c2, c3)

        # Middle blocks
        self.mid_block1 = ResidualBlock(
            c3, c3, time_dim, groups
        )

        self.mid_attention1 = TransformerBlock(
            c3, num_heads
        )

        self.mid_block2 = ResidualBlock(
            c3, c3, time_dim, groups
        )

        self.mid_attention2 = TransformerBlock(
            c3, num_heads
        )

        # First decoder level
        self.upsample1 = Upsample(c3, c2)

        self.up_block1 = ResidualBlock(
            2 * c2, c2, time_dim, groups
        )

        self.up_attention1 = TransformerBlock(
            c2, num_heads
        )

        # Second decoder level
        self.upsample2 = Upsample(c2, c1)

        self.up_block2 = ResidualBlock(
            2 * c1, c1, time_dim, groups
        )

        self.up_attention2 = TransformerBlock(
            c1, num_heads
        )

        # Output projection
        self.final_block = ConvBlock(
            c1, c1, groups
        )

        self.output_projection = nn.Conv1d(
            c1, mel_dim, kernel_size=1
        )

    def forward(self, x, t, mu, mask):
        """
        Args:
            x: Current state (B, M, T).
            t: Flow matching time (B,).
            mu: Text conditioning (B, M, T).
            mask: Valid frame mask (B, 1, T).

        Returns:
            velocity: Predicted velocity (B, M, T).
        """

        # Convert time into an embedding
        time_emb = self.time_embedding(t)

        # Combine the state and text conditioning
        h = torch.cat([x, mu], dim=1)
        h = h * mask

        # First encoder level
        h = self.down_block1(h, time_emb, mask)
        h = self.down_attention1(h, mask)

        skip1 = h
        mask1 = mask

        h, mask2 = self.downsample1(h, mask1)

        # Second encoder level
        h = self.down_block2(h, time_emb, mask2)
        h = self.down_attention2(h, mask2)

        skip2 = h

        h, mask3 = self.downsample2(h, mask2)

        # Middle blocks
        h = self.mid_block1(h, time_emb, mask3)
        h = self.mid_attention1(h, mask3)

        h = self.mid_block2(h, time_emb, mask3)
        h = self.mid_attention2(h, mask3)

        # First decoder level
        h = self.upsample1(
            h, mask3, skip2.shape[-1]
        )

        h = torch.cat([h, skip2], dim=1)
        h = self.up_block1(h, time_emb, mask2)
        h = self.up_attention1(h, mask2)

        # Second decoder level
        h = self.upsample2(
            h, mask2, skip1.shape[-1]
        )

        h = torch.cat([h, skip1], dim=1)
        h = self.up_block2(h, time_emb, mask1)
        h = self.up_attention2(h, mask1)

        # Predict the velocity
        h = self.final_block(h, mask1)
        velocity = self.output_projection(h)

        return velocity * mask1