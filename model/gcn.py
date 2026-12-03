"""AdaMBind-style GCN drug encoder under train_dd's shared model interface.

The drug branch follows AdaMBind's three-layer GCN dimensions and max-pooling
layout.  Protein encoding, interaction fusion, and DTA/DTI heads are inherited
from GINENet so ``--gnn gcn`` changes only the molecular graph encoder.
"""

from torch import nn
from torch.nn import functional as F
from torch_geometric.nn import GCNConv, global_max_pool

from model.gine import GINENet


class AdaGCNNet(GINENet):
    """train_dd-compatible network with AdaMBind's GCN drug branch."""

    def __init__(self, dropout=0.1):
        super().__init__(hidden_dim=128, dropout=dropout)

        # Match the released AdaMBind GCN drug encoder dimensions:
        # 78 -> 78 -> 156 -> 312, global max pool, 312 -> 1024 -> 128.
        self.node_encoder = nn.Identity()
        self.drug_convs = nn.ModuleList([
            GCNConv(78, 78),
            GCNConv(78, 156),
            GCNConv(156, 312),
        ])
        self.drug_norms = nn.ModuleList()
        self.drug_dropout = nn.Dropout(0.0)
        self.drug_projection = nn.Sequential(
            nn.Linear(312, 1024),
            nn.ReLU(),
            nn.Dropout(0.0),
            nn.Linear(1024, 128),
        )

    def encode_drug(self, data):
        x = data.x
        for convolution in self.drug_convs:
            x = F.relu(convolution(x, data.edge_index))
        pooled = global_max_pool(x, data.batch)
        return self.drug_projection(pooled)

