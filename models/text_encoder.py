import math

from torch import nn
import torch 

class PhonemeEmbedding(nn.Module):
    def __init__(self, vocab_size, embedding_dim):
        super().__init__()

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.scale = math.sqrt(embedding_dim)

        nn.init.normal_(
            self.embedding.weight,
            mean=0.0,
            std=embedding_dim ** -0.5,
        )

    def forward(self, phoneme_ids):
        embeddings = self.embedding(phoneme_ids)
        return embeddings * self.scale



    def prepare_encoder_input(embeddings, lengths):
        # [B, L, C] -> [B, C, L]
        features = embeddings.transpose(1, 2)

        max_length = features.size(2)

        # [L] : positions 0, 1, ..., L - 1
        positions = torch.arange(max_length, device=features.device)
        lengths = lengths.to(device=features.device)

        # [1, L] < [B, 1] -> [B, L]
        valid_positions = positions.unsqueeze(0) < lengths.unsqueeze(1)

        # [B, L] -> [B, 1, L], avec le même type numérique que les vecteurs
        mask = valid_positions.unsqueeze(1).to(dtype=features.dtype)

        return features, mask