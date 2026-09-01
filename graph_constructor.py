import torch
import numpy as np
from sklearn.metrics.pairwise import rbf_kernel

class GraphConstructor:
    def __init__(self, config):
        self.config = config

    def build_edges(self, X):
        strategy = self.config['graph'].get('construction_strategy', 'knn')

        if strategy == 'knn':
            num_nodes = X.shape[0]
            k = min(self.config['graph'].get('k_neighbors', 5), max(3, int(num_nodes ** 0.5)))
            similarity = rbf_kernel(X, gamma=1.0 / X.shape[1])
            np.fill_diagonal(similarity, 0)
            edges = []
            for i in range(num_nodes):
                top_k_indices = np.argsort(similarity[i])[-(k):]
                for j in top_k_indices:
                    edges.append([i, j])
                    edges.append([j, i])
            edge_index = torch.tensor(edges).T.contiguous()
            edge_index = torch.unique(edge_index, dim=1)
            return edge_index

        elif strategy == 'correlation':
            from scipy.stats import pearsonr
            num_nodes = X.shape[0]
            edges = []
            threshold = self.config['graph'].get('correlation_threshold', 0.7)
            for i in range(num_nodes):
                for j in range(i + 1, num_nodes):
                    corr, _ = pearsonr(X[i], X[j])
                    if abs(corr) > threshold:
                        edges.append((i, j))
                        edges.append((j, i))
            edge_index = torch.tensor(edges, dtype=torch.long).T if edges else torch.tensor([[], []], dtype=torch.long)
            return edge_index

        else:
            raise ValueError(f"Unsupported edge construction strategy: {strategy}")