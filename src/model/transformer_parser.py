import torch
from torch import nn


class TransformerParser(nn.Module):
    def __init__(
            self,
            num_positions: int,
            position_feature_dim: int,
            output_dim: int,
            num_lemmas: int,
            model_dim: int,
            lemma_embedding_dim: int,
            num_heads: int,
            num_layers: int,
            feedforward_dim: int,
            dropout: float):
        super(TransformerParser, self).__init__()

        self._num_positions = num_positions
        self._position_feature_dim = position_feature_dim

        self._feature_projection = nn.Linear(position_feature_dim, model_dim)
        self._lemma_embedding = nn.Embedding(num_lemmas + 1, lemma_embedding_dim)
        self._lemma_projection = nn.Linear(lemma_embedding_dim, model_dim)
        self._position_embedding = nn.Embedding(num_positions, model_dim)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=feedforward_dim,
            dropout=dropout,
            batch_first=True,
            activation='gelu')
        self._encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)

        self._classifier = nn.Sequential(
            nn.LayerNorm(model_dim * 2),
            nn.Linear(model_dim * 2, model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(model_dim, output_dim))

        self.register_buffer('_position_ids', torch.arange(num_positions), persistent=False)

    def forward(self, x, lemma_ids):
        if x.ndim != 2:
            raise ValueError(f'Expected rank-2 input for x, got shape {x.shape}.')
        if lemma_ids.ndim != 2:
            raise ValueError(f'Expected rank-2 input for lemma_ids, got shape {lemma_ids.shape}.')

        batch_size, feature_dim = x.shape
        expected_feature_dim = self._num_positions * self._position_feature_dim
        if feature_dim != expected_feature_dim:
            raise ValueError(
                f'Expected feature dimension {expected_feature_dim}, got {feature_dim}.')

        if lemma_ids.shape[1] != self._num_positions:
            raise ValueError(
                f'Expected {self._num_positions} lemma IDs per sample, got {lemma_ids.shape[1]}.')

        position_features = x.view(batch_size, self._num_positions, self._position_feature_dim)
        feature_embeddings = self._feature_projection(position_features)
        lemma_embeddings = self._lemma_projection(self._lemma_embedding(lemma_ids))
        position_embeddings = self._position_embedding(self._position_ids).unsqueeze(0)
        encoded = self._encoder(feature_embeddings + lemma_embeddings + position_embeddings)

        pooled = torch.cat((encoded[:, 0, :], encoded.mean(dim=1)), dim=1)
        return self._classifier(pooled)
