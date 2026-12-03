"""Edge-aware GINE-style drug encoder with the existing protein branch."""

import torch
from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import MessagePassing
from torch_geometric.nn import global_max_pool, global_mean_pool

from model.protein_encoder import ProteinAdapter


class EdgeGINConv(MessagePassing):
    """GINE-style convolution compatible with older PyG releases."""

    def __init__(self, hidden_dim, edge_dim=12):
        super().__init__(aggr="add")
        self.edge_encoder = nn.Linear(edge_dim, hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        self.eps = nn.Parameter(torch.zeros(1))

    def forward(self, x, edge_index, edge_attr):
        messages = self.propagate(
            edge_index,
            x=x,
            edge_attr=edge_attr,
            size=None,
        )
        return self.mlp((1.0 + self.eps) * x + messages)

    def message(self, x_j, edge_attr):
        return F.relu(x_j + self.edge_encoder(edge_attr))


class GINENet(nn.Module):
    """Shared GINE/ESM-2 encoder with DTA and DTI task heads."""

    def __init__(self, hidden_dim=128, dropout=0.1):
        super().__init__()

        # Drug encoder: atom features (78) and bond features (12).
        self.node_encoder = nn.Linear(78, hidden_dim)
        self.drug_convs = nn.ModuleList([
            EdgeGINConv(hidden_dim, edge_dim=12),
            EdgeGINConv(hidden_dim, edge_dim=12),
            EdgeGINConv(hidden_dim, edge_dim=12),
        ])
        self.drug_norms = nn.ModuleList([
            nn.LayerNorm(hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.LayerNorm(hidden_dim),
        ])
        self.drug_dropout = nn.Dropout(dropout)
        self.drug_projection = nn.Linear(hidden_dim * 2, 128)

        # Frozen ESM-2 vectors are attached to each sample; only this adapter
        # is trained inside the DTA/DTI model.
        self.protein_adapter = ProteinAdapter(
            input_dim=1280,
            hidden_dim=512,
            bottleneck_dim=256,
            output_dim=128,
            dropout=dropout,
        )

        # Concatenation plus explicit matching features gives the fusion MLP
        # direct access to drug/protein agreement and distance.
        self.fusion = nn.Sequential(
            nn.Linear(128 * 4, 512),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(512, 256),
            nn.ReLU(),
            nn.Dropout(dropout),
        )
        self.dta_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1)
        )
        self.dti_head = nn.Sequential(
            nn.Linear(256, 128), nn.ReLU(), nn.Dropout(dropout), nn.Linear(128, 1)
        )
    def initialize_dta_output(self, affinity_mean=None):
        """Start predictions at zero in standardized KIBA-label space."""
        final_layer = self.dta_head[-1]
        nn.init.normal_(final_layer.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(final_layer.bias)

    def shared_parameters(self):
        """Parameters shared by DTA and DTI; task heads are intentionally excluded."""
        modules = (
            self.node_encoder,
            self.drug_convs,
            self.drug_norms,
            self.drug_projection,
            self.protein_adapter,
            self.fusion,
        )
        parameters = []
        for module in modules:
            parameters.extend(list(module.parameters()))
        return parameters

    def scheduler_shared_parameters(self):
        """Small shared subset used only to estimate cross-task relations."""
        modules = (self.protein_adapter.output_projection[-2], self.fusion)
        parameters = []
        for module in modules:
            parameters.extend(list(module.parameters()))
        return parameters

    def dta_head_parameters(self):
        return list(self.dta_head.parameters())

    def dti_head_parameters(self):
        return list(self.dti_head.parameters())

    def encode_drug(self, data):
        if not hasattr(data, "edge_attr") or data.edge_attr is None:
            raise ValueError("GINENet requires data.edge_attr with 12 features")
        if data.edge_attr.dim() != 2 or data.edge_attr.size(1) != 12:
            raise ValueError(
                "Expected edge_attr shape [num_edges, 12], got {}".format(
                    tuple(data.edge_attr.shape)
                )
            )

        x = F.relu(self.node_encoder(data.x))
        for convolution, normalization in zip(self.drug_convs, self.drug_norms):
            residual = x
            x = F.relu(convolution(x, data.edge_index, data.edge_attr))
            x = normalization(residual + self.drug_dropout(x))

        pooled = torch.cat(
            [
                global_max_pool(x, data.batch),
                global_mean_pool(x, data.batch),
            ],
            dim=1,
        )
        return self.drug_projection(pooled)

    def encode_protein(self, protein_esm):
        if protein_esm.dim() != 2 or protein_esm.size(1) != 1280:
            raise ValueError(
                "Expected protein_esm shape [batch_size, 1280], got {}".format(
                    tuple(protein_esm.shape)
                )
            )
        return self.protein_adapter(protein_esm)

    def forward(self, data, vars=None):
        # vars is retained for call compatibility with the existing models.
        if vars is not None:
            raise NotImplementedError("GINENet does not use external parameter lists")
        if not hasattr(data, "protein_esm"):
            raise ValueError("GINENet requires data.protein_esm")
        drug = self.encode_drug(data)
        protein = self.encode_protein(data.protein_esm)
        # Optional interaction features retained for later ablation:
        # interaction = drug * protein
        # difference = torch.abs(drug - protein)
        shared = self.fusion(torch.cat(
            [drug, protein, drug * protein, torch.abs(drug - protein)], dim=1))
        return {
            "dta": self.dta_head(shared),
            "dti": self.dti_head(shared),
        }
