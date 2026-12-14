
from __future__ import annotations

import numpy as np
import torch
from scipy import sparse

from swglr.graphs import GraphData


def build_sparse_laplacian(graph: GraphData) -> sparse.csr_matrix:
    W = graph.to_scipy_csr()
    degrees = np.asarray(W.sum(axis=1)).ravel()
    D = sparse.diags(degrees, format="csr")
    return (D - W).tocsr()


def dirichlet_energy_matrix(Z: np.ndarray, L: sparse.csr_matrix) -> float:
    Z_arr = np.asarray(Z, dtype=np.float64)
    LZ = L.dot(Z_arr)
    return float(np.sum(Z_arr * LZ))


def dirichlet_energy_edge_list(
    Z: torch.Tensor,
    edge_index: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if edge_index.numel() == 0 or weights.numel() == 0:
        return Z.sum() * 0.0
    diff = Z[edge_index[0]] - Z[edge_index[1]]
    sq_dist = torch.sum(diff * diff, dim=-1)
    return torch.sum(weights * sq_dist)


def normalized_graph_loss(
    Z: torch.Tensor,
    edge_index: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    if edge_index.numel() == 0 or weights.numel() == 0:
        return Z.sum() * 0.0
    total_weight = torch.sum(weights)
    if total_weight.item() <= 1e-12:
        return Z.sum() * 0.0
    energy = dirichlet_energy_edge_list(Z, edge_index, weights)
    return energy / total_weight
