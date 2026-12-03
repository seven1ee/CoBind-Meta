"""Trainable MLP adapter for frozen, offline ESM-2 embeddings."""

from torch import nn


class ProteinAdapter(nn.Module):
    def __init__(self, input_dim=1280, hidden_dim=512, bottleneck_dim=256,
                 output_dim=128, dropout=0.1):
        super().__init__()
        self.input_norm = nn.LayerNorm(input_dim)
        self.output_projection = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, bottleneck_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(bottleneck_dim, output_dim),
            nn.LayerNorm(output_dim),
        )

    def forward(self, protein_esm):
        normalized = self.input_norm(protein_esm.float())
        return self.output_projection(normalized)
