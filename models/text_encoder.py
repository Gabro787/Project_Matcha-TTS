import math

import torch
from torch import nn


class PhonemeEmbedding(nn.Module):
    """Transforme les identifiants des phonèmes en vecteurs appris."""

    def __init__(self, vocab_size, embedding_dim):
        """
        Initialise la table d'embedding.

        Args:
            vocab_size (int): Nombre de symboles dans le vocabulaire.
            embedding_dim (int): Nombre de composantes de chaque vecteur.
        """
        # Initialise les mécanismes de base d'un module PyTorch,
        # notamment le suivi de ses paramètres entraînables.
        super().__init__()

        # Table de paramètres de forme [vocab_size, embedding_dim].
        # Chaque ligne contient le vecteur associé à un symbole.
        self.embedding = nn.Embedding(vocab_size, embedding_dim)

        # Facteur de mise à l'échelle utilisé dans Matcha-TTS.
        self.scale = math.sqrt(embedding_dim)

        # Initialise les vecteurs avec une distribution normale :
        # moyenne 0 et écart-type 1 / sqrt(embedding_dim).
        # Ces valeurs seront ensuite ajustées pendant l'entraînement.
        nn.init.normal_(
            self.embedding.weight,
            mean=0.0,
            std=embedding_dim ** -0.5,
        )

    def forward(self, phoneme_ids):
        """
        Récupère et met à l'échelle les vecteurs des phonèmes.

        Args:
            phoneme_ids (torch.Tensor): Identifiants entiers [B, L].

        Returns:
            torch.Tensor: Vecteurs de forme [B, L, C].

        B désigne la taille du batch, L la longueur après padding
        et C la dimension des embeddings.
        """
        # Pour chaque identifiant, sélectionne la ligne correspondante
        # dans la table d'embedding : [B, L] -> [B, L, C].
        embeddings = self.embedding(phoneme_ids)

        return embeddings * self.scale


def prepare_encoder_input(embeddings, lengths):
    """
    Prépare les embeddings et le masque pour l'encodeur convolutif.

    Args:
        embeddings (torch.Tensor): Vecteurs de forme [B, L, C].
        lengths (torch.Tensor): Longueurs réelles des séquences [B],
            sans compter le padding.

    Returns:
        tuple:
            features (torch.Tensor): Vecteurs de forme [B, C, L].
            mask (torch.Tensor): Masque de forme [B, 1, L],
                avec 1 pour les positions valides et 0 pour le padding.
    """
    # Conv1d attend l'ordre [batch, canaux, longueur].
    # On échange donc les axes de longueur et de caractéristiques.
    features = embeddings.transpose(1, 2)

    # Longueur commune des séquences du batch après padding.
    max_length = features.size(2)

    # Crée les indices de position [0, 1, ..., L - 1]
    # sur le même appareil (CPU ou GPU) que les vecteurs.
    positions = torch.arange(max_length, device=features.device)
    lengths = lengths.to(device=features.device)

    # Compare chaque position à la longueur réelle de chaque séquence.
    # Exemple : [0, 1, 2] < 2 donne [True, True, False].
    # Le broadcasting produit un résultat de forme [B, L].
    valid_positions = positions.unsqueeze(0) < lengths.unsqueeze(1)

    # Ajoute un axe pour appliquer le même masque à tous les canaux.
    # Convertit les booléens en 0 et 1 du même type que features.
    mask = valid_positions.unsqueeze(1).to(dtype=features.dtype)

    # Le masque sera appliqué dans les blocs suivants.
    return features, mask


class ChannelLayerNorm(nn.Module):
    """Normalise les canaux à chaque position d'un tenseur [B, C, L]."""

    def __init__(self, channels, eps=1e-4):
        super().__init__()

        self.eps = eps
        self.gamma = nn.Parameter(torch.ones(1, channels, 1))
        self.beta = nn.Parameter(torch.zeros(1, channels, 1))

    def forward(self, features):
        """Reçoit et retourne un tenseur [B, C, L]."""
        mean = features.mean(dim=1, keepdim=True)
        variance = (features - mean).square().mean(dim=1, keepdim=True)

        normalized = (features - mean) / torch.sqrt(variance + self.eps)
        return self.gamma * normalized + self.beta



class TextPrenet(nn.Module):
    """Prépare les embeddings avec trois blocs convolutifs et un résidu."""

    def __init__(self, channels):
        super().__init__()

        self.blocks = nn.ModuleList([
            nn.Sequential(
                # Le padding conserve la longueur L avec un noyau de taille 5.
                nn.Conv1d(channels, channels, kernel_size=5, padding=2),
                ChannelLayerNorm(channels),
                nn.ReLU(),
                nn.Dropout(p=0.5),
            )
            for _ in range(3)
        ])

        self.projection = nn.Conv1d(channels, channels, kernel_size=1)

        # Comme chez les auteurs : le prenet commence par transmettre
        # simplement l'entrée grâce à la connexion résiduelle.
        nn.init.zeros_(self.projection.weight)
        nn.init.zeros_(self.projection.bias)

    def forward(self, features, mask):
        """
        Args:
            features: Embeddings [B, C, L].
            mask: Positions valides [B, 1, L].

        Returns:
            Caractéristiques préparées [B, C, L], avec padding nul.
        """
        residual = features

        for block in self.blocks:
            # Remet le padding à zéro avant chaque convolution.
            features = block(features * mask)

        features = residual + self.projection(features)
        return features * mask





class RotaryPositionalEmbedding(nn.Module):
    """Encode les positions par rotation, avec cache des sinus et cosinus."""

    def __init__(self, rotary_dim, base=10000):
        """
        Args:
            rotary_dim: Nombre pair de composantes à faire tourner.
            base: Base utilisée pour calculer les fréquences.
        """
        super().__init__()

        if rotary_dim <= 0 or rotary_dim % 2 != 0:
            raise ValueError("rotary_dim doit être un entier positif pair.")

        self.rotary_dim = rotary_dim

        indices = torch.arange(0, rotary_dim, 2, dtype=torch.float32)
        frequencies = base ** (-indices / rotary_dim)
        self.register_buffer("frequencies", frequencies)

        # Le cache suit le modèle sur CPU/GPU, mais n'est pas
        # sauvegardé dans les checkpoints puisqu'il est recalculable.
        self.register_buffer("cos_cache", None, persistent=False)
        self.register_buffer("sin_cache", None, persistent=False)

    def _build_cache(self, length, device):
        """Calcule les sinus et cosinus pour les positions de 0 à length - 1."""
        positions = torch.arange(
            length, device=device, dtype=self.frequencies.dtype
        )
        frequencies = self.frequencies.to(device=device)

        angles = positions[:, None] * frequencies[None, :]
        angles = torch.cat([angles, angles], dim=-1)

        # [1, 1, L, rotary_dim] : partage entre les batchs et les têtes.
        self.cos_cache = angles.cos()[None, None, :, :]
        self.sin_cache = angles.sin()[None, None, :, :]

    def forward(self, x):
        """
        Args:
            x: Queries ou keys [B, H, L, D].

        Returns:
            Tenseur de même forme, avec rotation des rotary_dim
            premières composantes de chaque tête.
        """
        if x.size(-1) < self.rotary_dim:
            raise ValueError("rotary_dim dépasse la dimension d'une tête.")

        length = x.size(2)

        if (
            self.cos_cache is None
            or length > self.cos_cache.size(2)
            or self.cos_cache.device != x.device
        ):
            self._build_cache(length, x.device)

        # Réutilise uniquement les positions nécessaires à cette séquence.
        cos = self.cos_cache[:, :, :length, :].to(dtype=x.dtype)
        sin = self.sin_cache[:, :, :length, :].to(dtype=x.dtype)

        rotated_part = x[..., :self.rotary_dim]
        unchanged_part = x[..., self.rotary_dim:]

        first_half, second_half = rotated_part.chunk(2, dim=-1)
        perpendicular = torch.cat([-second_half, first_half], dim=-1)

        rotated_part = rotated_part * cos + perpendicular * sin

        return torch.cat([rotated_part, unchanged_part], dim=-1)




class MultiHeadSelfAttention(nn.Module):
    """Combine les informations entre positions avec plusieurs têtes d'attention."""

    def __init__(self, channels, num_heads, dropout):
        """
        Args:
            channels: Dimension des caractéristiques de l'encodeur.
            num_heads: Nombre de têtes d'attention.
            dropout: Probabilité de dropout sur les poids d'attention.
        """
        super().__init__()

        if channels % num_heads != 0:
            raise ValueError("channels doit être divisible par num_heads.")

        self.num_heads = num_heads
        self.head_dim = channels // num_heads

        self.query_projection = nn.Conv1d(channels, channels, kernel_size=1)
        self.key_projection = nn.Conv1d(channels, channels, kernel_size=1)
        self.value_projection = nn.Conv1d(channels, channels, kernel_size=1)
        self.output_projection = nn.Conv1d(channels, channels, kernel_size=1)

        self.rope = RotaryPositionalEmbedding(
            rotary_dim=self.head_dim // 2
        )
        self.attention_dropout = nn.Dropout(dropout)

        # Initialisation utilisée par les auteurs pour les poids de Q, K et V.
        for projection in (
            self.query_projection,
            self.key_projection,
            self.value_projection,
        ):
            nn.init.xavier_uniform_(projection.weight)

    def _split_heads(self, x):
        """Réorganise [B, C, L] en [B, H, L, D], avec C = H × D."""
        batch_size, _, length = x.shape

        x = x.reshape(
            batch_size, self.num_heads, self.head_dim, length
        )
        return x.transpose(2, 3)

    def forward(self, features, mask):
        """
        Args:
            features: Caractéristiques [B, C, L].
            mask: Positions valides [B, 1, L].

        Returns:
            Caractéristiques après attention [B, C, L].
        """
        batch_size, channels, length = features.shape

        queries = self._split_heads(self.query_projection(features))
        keys = self._split_heads(self.key_projection(features))
        values = self._split_heads(self.value_projection(features))

        queries = self.rope(queries)
        keys = self.rope(keys)

        # Scores entre chaque paire de positions : [B, H, L, L].
        scores = torch.matmul(queries, keys.transpose(-2, -1))
        scores = scores / math.sqrt(self.head_dim)

        # [B, 1, L, L] : une paire est valide si ses deux positions le sont.
        attention_mask = mask.unsqueeze(2) * mask.unsqueeze(-1)
        scores = scores.masked_fill(attention_mask == 0, -1e4)

        weights = torch.softmax(scores, dim=-1)
        weights = self.attention_dropout(weights)

        attended = torch.matmul(weights, values)

        # Rassemble les têtes pour retrouver [B, C, L].
        attended = attended.transpose(2, 3).contiguous()
        attended = attended.reshape(batch_size, channels, length)

        return self.output_projection(attended)




class ConvFeedForward(nn.Module):
    """Transforme les caractéristiques avec deux convolutions et une ReLU."""

    def __init__(self, channels, filter_channels, kernel_size, dropout):
        """
        Args:
            channels: Nombre de canaux en entrée et en sortie.
            filter_channels: Nombre de canaux intermédiaires.
            kernel_size: Taille impaire des noyaux de convolution.
            dropout: Probabilité de dropout après la ReLU.
        """
        super().__init__()

        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size doit être un entier positif impair.")

        padding = kernel_size // 2

        self.conv_in = nn.Conv1d(
            channels, filter_channels,
            kernel_size=kernel_size, padding=padding,
        )
        self.conv_out = nn.Conv1d(
            filter_channels, channels,
            kernel_size=kernel_size, padding=padding,
        )

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, mask):
        """
        Args:
            features: Caractéristiques [B, C, L].
            mask: Positions valides [B, 1, L].

        Returns:
            Caractéristiques transformées [B, C, L], avec padding nul.
        """
        features = self.conv_in(features * mask)
        features = self.activation(features)
        features = self.dropout(features)

        # La première convolution peut produire des valeurs dans le padding :
        # on les annule avant qu'elles n'entrent dans la seconde.
        features = self.conv_out(features * mask)

        return features * mask




class EncoderBlock(nn.Module):
    """Associe attention et feed-forward avec résidus et normalisations."""

    def __init__(
        self, channels, filter_channels, num_heads, kernel_size, dropout
    ):
        """Initialise les deux sous-blocs et leurs normalisations."""
        super().__init__()

        self.attention = MultiHeadSelfAttention(
            channels=channels,
            num_heads=num_heads,
            dropout=dropout,
        )
        self.feed_forward = ConvFeedForward(
            channels=channels,
            filter_channels=filter_channels,
            kernel_size=kernel_size,
            dropout=dropout,
        )

        self.attention_norm = ChannelLayerNorm(channels)
        self.feed_forward_norm = ChannelLayerNorm(channels)
        self.dropout = nn.Dropout(dropout)

    def forward(self, features, mask):
        """
        Args:
            features: Caractéristiques [B, C, L].
            mask: Positions valides [B, 1, L].

        Returns:
            Caractéristiques contextualisées [B, C, L].
        """
        features = features * mask

        # Premier résidu : conserve l'entrée et ajoute l'apport de l'attention.
        attended = self.attention(features, mask)
        features = self.attention_norm(
            features + self.dropout(attended)
        )

        # Second résidu : ajoute la transformation du feed-forward.
        transformed = self.feed_forward(features, mask)
        features = self.feed_forward_norm(
            features + self.dropout(transformed)
        )

        return features * mask





class EncoderStack(nn.Module):
    """Applique successivement plusieurs blocs encodeurs."""

    def __init__(
        self,
        channels,
        filter_channels,
        num_heads,
        num_layers,
        kernel_size,
        dropout,
    ):
        """Crée num_layers blocs, chacun avec ses propres paramètres."""
        super().__init__()

        self.blocks = nn.ModuleList([
            EncoderBlock(
                channels=channels,
                filter_channels=filter_channels,
                num_heads=num_heads,
                kernel_size=kernel_size,
                dropout=dropout,
            )
            for _ in range(num_layers)
        ])

    def forward(self, features, mask):
        """
        Reçoit features [B, C, L] et mask [B, 1, L].
        Retourne les caractéristiques encodées [B, C, L].
        """
        for block in self.blocks:
            features = block(features, mask)

        return features * mask





class AcousticProjection(nn.Module):
    """Projette chaque représentation de phonème vers les canaux du mel."""

    def __init__(self, channels, n_mels):
        """Initialise la projection des canaux de l'encodeur vers n_mels."""
        super().__init__()

        self.projection = nn.Conv1d(channels, n_mels, kernel_size=1)

    def forward(self, features, mask):
        """
        Args:
            features: Sortie de l'encodeur [B, C, L].
            mask: Positions valides [B, 1, L].

        Returns:
            Moyennes acoustiques par phonème [B, n_mels, L].
        """
        return self.projection(features) * mask




class DurationPredictor(nn.Module):
    """Prédit une log-durée pour chaque phonème."""

    def __init__(self, channels, filter_channels, kernel_size, dropout):
        """
        Args:
            channels: Nombre de canaux de l'encodeur.
            filter_channels: Nombre de canaux intermédiaires.
            kernel_size: Taille impaire des noyaux de convolution.
            dropout: Probabilité de dropout.
        """
        super().__init__()

        if kernel_size <= 0 or kernel_size % 2 == 0:
            raise ValueError("kernel_size doit être un entier positif impair.")

        padding = kernel_size // 2

        self.conv_in = nn.Conv1d(
            channels, filter_channels,
            kernel_size=kernel_size, padding=padding,
        )
        self.conv_hidden = nn.Conv1d(
            filter_channels, filter_channels,
            kernel_size=kernel_size, padding=padding,
        )

        self.norm_in = ChannelLayerNorm(filter_channels)
        self.norm_hidden = ChannelLayerNorm(filter_channels)

        self.activation = nn.ReLU()
        self.dropout = nn.Dropout(dropout)
        self.projection = nn.Conv1d(filter_channels, 1, kernel_size=1)

    def forward(self, features, mask):
        """
        Args:
            features: Représentations de l'encodeur détachées [B, C, L].
            mask: Positions valides [B, 1, L].

        Returns:
            Log-durées prédites [B, 1, L], avec padding nul.
        """
        features = self.conv_in(features * mask)
        features = self.activation(features)
        features = self.norm_in(features)
        features = self.dropout(features)

        features = self.conv_hidden(features * mask)
        features = self.activation(features)
        features = self.norm_hidden(features)
        features = self.dropout(features)

        log_durations = self.projection(features * mask)
        return log_durations * mask





class TextEncoder(nn.Module):
    """Transforme les phonèmes en moyennes acoustiques et en log-durées."""

    def __init__(
        self,
        vocab_size,
        channels,
        n_mels,
        filter_channels,
        num_heads,
        num_layers,
        kernel_size,
        dropout,
        duration_filter_channels,
        duration_kernel_size,
        duration_dropout,
        use_prenet=True,
    ):
        """
        Args:
            vocab_size: Nombre de symboles dans le vocabulaire.
            channels: Dimension des embeddings et des blocs encodeurs.
            n_mels: Nombre de canaux du spectrogramme mel.
            filter_channels: Canaux intermédiaires du feed-forward.
            num_heads: Nombre de têtes d'attention.
            num_layers: Nombre de blocs encodeurs.
            kernel_size: Taille du noyau du feed-forward.
            dropout: Dropout des blocs encodeurs.
            duration_filter_channels: Canaux du prédicteur de durée.
            duration_kernel_size: Taille de ses noyaux de convolution.
            duration_dropout: Dropout du prédicteur de durée.
            use_prenet: Active le prenet convolutif.
        """
        super().__init__()

        self.embedding = PhonemeEmbedding(
            vocab_size=vocab_size,
            embedding_dim=channels,
        )

        self.prenet = TextPrenet(channels) if use_prenet else None

        self.encoder = EncoderStack(
            channels=channels,
            filter_channels=filter_channels,
            num_heads=num_heads,
            num_layers=num_layers,
            kernel_size=kernel_size,
            dropout=dropout,
        )

        self.acoustic_projection = AcousticProjection(
            channels=channels,
            n_mels=n_mels,
        )

        self.duration_predictor = DurationPredictor(
            channels=channels,
            filter_channels=duration_filter_channels,
            kernel_size=duration_kernel_size,
            dropout=duration_dropout,
        )

    def forward(self, phoneme_ids, lengths):
        """
        Args:
            phoneme_ids: Identifiants des symboles [B, L], de type torch.long.
            lengths: Longueurs réelles des séquences [B], hors padding.

        Returns:
            mu: Moyennes acoustiques par phonème [B, n_mels, L].
            log_durations: Log-durées prédites [B, 1, L].
            mask: Positions valides [B, 1, L].
        """
        embeddings = self.embedding(phoneme_ids)
        features, mask = prepare_encoder_input(embeddings, lengths)

        if self.prenet is not None:
            features = self.prenet(features, mask)

        features = self.encoder(features, mask)

        mu = self.acoustic_projection(features, mask)

        # Empêche la loss de durée de modifier l'encodeur et ses entrées.
        log_durations = self.duration_predictor(
            features.detach(), mask
        )

        return mu, log_durations, mask