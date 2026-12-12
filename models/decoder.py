"""U-Net conditionnel de Matcha-TTS : deux descentes, deux blocs centraux, deux remontées."""
import torch
from torch import nn

from models.blocks import ConvBlock, ResidualBlock, TimeEmbedding, TransformerBlock


class Downsample(nn.Module):
    """Réduit la résolution temporelle par convolution."""

    def __init__(self, in_channels, out_channels):
        """Crée une convolution de pas 2."""
        super().__init__()
        self.conv = nn.Conv1d(in_channels, out_channels, 3, stride=2, padding=1)

    def forward(self, x, mask):
        """Retourne les caractéristiques et le masque à demi-résolution."""
        reduced = self.conv(x * mask)
        reduced_mask = mask[:, :, ::2]
        return reduced * reduced_mask, reduced_mask


class Upsample(nn.Module):
    """Restaure la résolution de la connexion de saut."""

    def __init__(self, in_channels, out_channels):
        """Crée la convolution transposée de pas 2."""
        super().__init__()
        self.conv = nn.ConvTranspose1d(in_channels, out_channels, 4, stride=2, padding=1)

    def forward(self, x, mask, target_length):
        """Retire la trame excédentaire si la longueur initiale était impaire."""
        return self.conv(x * mask)[:, :, :target_length]


class Decoder(nn.Module):
    """Prédit la vitesse du flot à partir de x, du temps et de la moyenne alignée."""

    def __init__(
        self, mel_dim=80, channels=(256, 256), time_dim=1024,
        num_heads=2, groups=8, head_dim=64, dropout=0.05,
    ):
        """Construit les six blocs du U-Net et leurs projections."""
        super().__init__()
        c1, c2 = channels
        attention = dict(num_heads=num_heads, head_dim=head_dim, dropout=dropout)
        self.time_embedding = TimeEmbedding(2 * mel_dim, time_dim)

        # Seule la première transition descendante réduit la longueur.
        self.down_block1 = ResidualBlock(2 * mel_dim, c1, time_dim, groups)
        self.down_attention1 = TransformerBlock(c1, **attention)
        self.downsample1 = Downsample(c1, c1)
        self.down_block2 = ResidualBlock(c1, c2, time_dim, groups)
        self.down_attention2 = TransformerBlock(c2, **attention)
        self.down_transition = nn.Conv1d(c2, c2, 3, padding=1)

        self.mid_block1 = ResidualBlock(c2, c2, time_dim, groups)
        self.mid_attention1 = TransformerBlock(c2, **attention)
        self.mid_block2 = ResidualBlock(c2, c2, time_dim, groups)
        self.mid_attention2 = TransformerBlock(c2, **attention)

        # La concaténation avec chaque connexion de saut double les canaux.
        self.up_block1 = ResidualBlock(2 * c2, c1, time_dim, groups)
        self.up_attention1 = TransformerBlock(c1, **attention)
        self.upsample = Upsample(c1, c1)
        self.up_block2 = ResidualBlock(2 * c1, c1, time_dim, groups)
        self.up_attention2 = TransformerBlock(c1, **attention)
        self.up_transition = nn.Conv1d(c1, c1, 3, padding=1)

        self.final_block = ConvBlock(c1, c1, groups)
        self.output_projection = nn.Conv1d(c1, mel_dim, 1)
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(layer):
        """Initialise les projections, les convolutions et les normalisations."""
        if isinstance(layer, (nn.Conv1d, nn.Linear)):
            nn.init.kaiming_normal_(layer.weight, nonlinearity="relu")
            if layer.bias is not None:
                nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.GroupNorm):
            nn.init.ones_(layer.weight)
            nn.init.zeros_(layer.bias)

    def forward(self, x, t, mu, mask):
        """Reçoit x et mu [B,M,T], t [B], mask [B,1,T] et renvoie la vitesse [B,M,T]."""
        time_emb = self.time_embedding(t)
        h = torch.cat([x, mu], dim=1) * mask

        h = self.down_block1(h, time_emb, mask)
        skip1 = self.down_attention1(h, mask)
        h, mask2 = self.downsample1(skip1, mask)

        h = self.down_block2(h, time_emb, mask2)
        skip2 = self.down_attention2(h, mask2)
        h = self.down_transition(skip2 * mask2)

        h = self.mid_block1(h, time_emb, mask2)
        h = self.mid_attention1(h, mask2)
        h = self.mid_block2(h, time_emb, mask2)
        h = self.mid_attention2(h, mask2)

        # Les deux sauts rejoignent la remontée à leur résolution respective.
        h = self.up_block1(torch.cat([h, skip2], dim=1), time_emb, mask2)
        h = self.up_attention1(h, mask2)
        h = self.upsample(h, mask2, skip1.size(-1))

        h = self.up_block2(torch.cat([h, skip1], dim=1), time_emb, mask)
        h = self.up_attention2(h, mask)
        h = self.up_transition(h * mask)
        h = self.final_block(h, mask)
        return self.output_projection(h) * mask
