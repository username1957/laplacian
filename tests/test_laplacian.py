"""Numerical verification of graph Laplacian, Dirichlet energy, and gradients."""

from __future__ import annotations

import numpy as np
import torch

from swglr.data import generate_two_moons
from swglr.graphs import build_knn_graph
from swglr.laplacian import (
    build_sparse_laplacian,
    dirichlet_energy_edge_list,
    dirichlet_energy_matrix,
    normalized_graph_loss,
)


def test_dirichlet_energy_matrix_equals_edge_list() -> None:
    """Verify Tr(Z^T L Z) == sum_{(i,j) in E, i<j} W_ij ||z_i - z_j||_2^2."""
    split = generate_two_moons(n_samples=250, noise=0.15, n_labeled=20, seed=3)
    graph = build_knn_graph(split.X_train, k=8, mode="symmetric")
    L = build_sparse_laplacian(graph)

    rng = np.random.default_rng(123)
    Z_np = rng.normal(0.0, 1.0, size=(graph.num_nodes, 16))

    energy_mat = dirichlet_energy_matrix(Z_np, L)

    Z_t = torch.tensor(Z_np, dtype=torch.float64)
    edge_index_t = torch.tensor(graph.edge_index, dtype=torch.long)
    weights_t = torch.tensor(graph.weights, dtype=torch.float64)
    energy_edges = float(dirichlet_energy_edge_list(Z_t, edge_index_t, weights_t).item())

    # Also verify against explicit 0.5 * sum_{i,j} W_ij ||z_i - z_j||^2 on dense matrix
    W_dense = graph.to_scipy_csr().toarray()
    sq_dists = np.sum((Z_np[:, None, :] - Z_np[None, :, :]) ** 2, axis=-1)
    energy_double = 0.5 * float(np.sum(W_dense * sq_dists))

    assert np.isclose(energy_mat, energy_edges, rtol=1e-10, atol=1e-10)
    assert np.isclose(energy_mat, energy_double, rtol=1e-10, atol=1e-10)


def test_constant_embedding_has_zero_energy() -> None:
    split = generate_two_moons(n_samples=150, noise=0.10, n_labeled=10, seed=5)
    graph = build_knn_graph(split.X_train, k=6, mode="symmetric")
    L = build_sparse_laplacian(graph)

    const_vec = np.array([1.5, -2.3, 0.7, 4.1], dtype=np.float64)
    Z_const = np.tile(const_vec, (graph.num_nodes, 1))

    assert abs(dirichlet_energy_matrix(Z_const, L)) < 1e-12
    Z_t = torch.tensor(Z_const, dtype=torch.float64)
    e_t = torch.tensor(graph.edge_index, dtype=torch.long)
    w_t = torch.tensor(graph.weights, dtype=torch.float64)
    assert abs(float(dirichlet_energy_edge_list(Z_t, e_t, w_t).item())) < 1e-12
    assert abs(float(normalized_graph_loss(Z_t, e_t, w_t).item())) < 1e-12


def test_normalized_loss_scale_invariance() -> None:
    """Dividing by total edge weight makes global positive affinity rescaling invariant."""
    split = generate_two_moons(n_samples=150, noise=0.10, n_labeled=10, seed=8)
    graph = build_knn_graph(split.X_train, k=6, mode="symmetric")

    rng = np.random.default_rng(77)
    Z_t = torch.tensor(rng.normal(size=(graph.num_nodes, 8)), dtype=torch.float64)
    e_t = torch.tensor(graph.edge_index, dtype=torch.long)
    w_t = torch.tensor(graph.weights, dtype=torch.float64)

    loss_1 = float(normalized_graph_loss(Z_t, e_t, w_t).item())
    loss_scaled = float(normalized_graph_loss(Z_t, e_t, 7.35 * w_t).item())
    assert np.isclose(loss_1, loss_scaled, rtol=1e-12, atol=1e-12)


def test_dirichlet_gradient_matches_analytic_2LZ() -> None:
    """Gradient of Tr(Z^T L Z) with respect to Z must equal 2 * L @ Z."""
    split = generate_two_moons(n_samples=120, noise=0.10, n_labeled=10, seed=9)
    graph = build_knn_graph(split.X_train, k=5, mode="symmetric")
    L = build_sparse_laplacian(graph)

    rng = np.random.default_rng(321)
    Z_np = rng.normal(size=(graph.num_nodes, 6))
    Z_t = torch.tensor(Z_np, dtype=torch.float64, requires_grad=True)
    e_t = torch.tensor(graph.edge_index, dtype=torch.long)
    w_t = torch.tensor(graph.weights, dtype=torch.float64)

    energy = dirichlet_energy_edge_list(Z_t, e_t, w_t)
    energy.backward()

    grad_autograd = Z_t.grad.detach().numpy()
    grad_analytic = 2.0 * L.dot(Z_np)
    assert np.allclose(grad_autograd, grad_analytic, rtol=1e-10, atol=1e-10)
