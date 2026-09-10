import torch
import torch.nn.functional as F
from torch_geometric.nn import GATConv, BatchNorm
from torch_geometric.utils import dropout_edge

class GCN(torch.nn.Module):
    def __init__(self, input_dim, hidden_dim, embedding_dim, output_dim, num_layers, dropout):
        super(GCN, self).__init__()
        self.convs = torch.nn.ModuleList()
        self.bns = torch.nn.ModuleList()
        self.dropout = dropout
        self.drop_edge = 0.2

        self.convs.append(GATConv(input_dim, hidden_dim, heads=4, concat=False))
        self.bns.append(BatchNorm(hidden_dim))

        for _ in range(num_layers - 2):
            self.convs.append(GATConv(hidden_dim, hidden_dim, heads=4, concat=False))
            self.bns.append(BatchNorm(hidden_dim))

        self.bottleneck = torch.nn.Linear(hidden_dim, embedding_dim)
        self.output_layer = torch.nn.Linear(embedding_dim, output_dim)
        self.skip_proj = torch.nn.Linear(input_dim, hidden_dim)

    def forward(self, x, edge_index):
        if self.training and self.drop_edge > 0:
            edge_index, _ = dropout_edge(edge_index, p=self.drop_edge, training=self.training)

        x_skip = self.skip_proj(x)
        for i in range(len(self.convs)):
            x = self.convs[i](x, edge_index)
            x = self.bns[i](x)
            x = F.leaky_relu(x, negative_slope=0.2)
            x = F.dropout(x, p=self.dropout, training=self.training)
            x = x + x_skip * 0.1
            x_skip = x

        embedding = self.bottleneck(x)
        out = self.output_layer(embedding)

        return out, embedding

    def predict_proba(self, x, edge_index):
        self.eval()
        with torch.no_grad():
            out, _ = self.forward(x, edge_index)
            proba = F.softmax(out, dim=1)
        return proba.cpu().numpy()