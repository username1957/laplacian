
from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn

from swglr.laplacian import normalized_graph_loss


class SemiSupervisedMLP(nn.Module):
    def __init__(
        self,
        input_dim: int,
        num_classes: int,
        hidden_dims: Sequence[int] = (64, 64),
        embed_dim: int = 16,
    ) -> None:
        super().__init__()
        layers = []
        in_dim = input_dim
        for h_dim in hidden_dims:
            layers.append(nn.Linear(in_dim, h_dim))
            layers.append(nn.ReLU())
            in_dim = h_dim
        layers.append(nn.Linear(in_dim, embed_dim))
        self.encoder = nn.Sequential(*layers)
        self.classifier = nn.Linear(embed_dim, num_classes)
        self.input_dim = input_dim
        self.embed_dim = embed_dim
        self.num_classes = num_classes
        self.hidden_dims = tuple(hidden_dims)

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        return self.encoder(x)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        z = self.encoder(x)
        logits = self.classifier(z)
        return logits, z


def compute_effective_rank(Z: np.ndarray) -> float:
    Z_arr = np.asarray(Z, dtype=np.float64)
    if Z_arr.ndim != 2 or Z_arr.shape[0] < 2:
        return 0.0
    Z_c = Z_arr - np.mean(Z_arr, axis=0, keepdims=True)
    sv = np.linalg.svd(Z_c, compute_uv=False)
    eigvals = sv ** 2
    total = float(np.sum(eigvals))
    if total <= 1e-15:
        return 0.0
    p = eigvals / total
    p = p[p > 1e-15]
    entropy = -float(np.sum(p * np.log(p)))
    return float(np.exp(entropy))


def compute_fisher_class_separation(Z: np.ndarray, y: np.ndarray) -> float:
    Z_arr = np.asarray(Z, dtype=np.float64)
    classes = np.unique(y)
    if len(classes) < 2:
        return 0.0
    overall_mean = np.mean(Z_arr, axis=0)
    sb_trace = 0.0
    sw_trace = 0.0
    n = len(Z_arr)
    for cls in classes:
        Z_c = Z_arr[y == cls]
        if len(Z_c) == 0:
            continue
        c_mean = np.mean(Z_c, axis=0)
        sb_trace += (len(Z_c) / n) * float(np.sum((c_mean - overall_mean) ** 2))
        sw_trace += (len(Z_c) / n) * float(np.mean(np.sum((Z_c - c_mean) ** 2, axis=1)))
    if sw_trace <= 1e-12:
        return 0.0
    return float(sb_trace / sw_trace)


@torch.no_grad()
def compute_representation_metrics(
    Z: torch.Tensor,
    y: np.ndarray,
    edge_index: torch.Tensor | None = None,
    weights: torch.Tensor | None = None,
) -> Dict[str, float]:
    Z_np = Z.detach().cpu().numpy()
    metrics = {
        "effective_rank": compute_effective_rank(Z_np),
        "embedding_mean_var": float(np.mean(np.var(Z_np, axis=0))),
        "embedding_mean_norm": float(np.mean(np.linalg.norm(Z_np, axis=1))),
        "fisher_class_separation": compute_fisher_class_separation(Z_np, y),
    }
    if edge_index is not None and weights is not None:
        metrics["normalized_dirichlet_energy"] = float(
            normalized_graph_loss(Z, edge_index, weights).item()
        )
    return metrics
