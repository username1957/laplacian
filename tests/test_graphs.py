"""Automated mathematical and structural unit tests for graph construction and stability."""

from __future__ import annotations

import numpy as np
import pytest

from swglr.data import generate_two_moons
from swglr.graphs import (
    GraphData,
    build_knn_graph,
    build_shuffled_stability_graph,
    build_stability_weighted_graph,
    compute_graph_diagnostics,
    estimate_edge_stability,
)


def test_symmetric_and_mutual_knn_properties() -> None:
    split = generate_two_moons(n_samples=300, noise=0.15, n_labeled=20, seed=7)
    g_sym = build_knn_graph(split.X_train, k=8, mode="symmetric")
    g_mut = build_knn_graph(split.X_train, k=8, mode="mutual", bandwidth=g_sym.bandwidth)

    for g in (g_sym, g_mut):
        # Strictly u < v => no self-loops and canonical orientation
        assert np.all(g.edge_index[0] < g.edge_index[1])
        # No duplicate undirected edges
        keys = g.edge_index[0] * g.num_nodes + g.edge_index[1]
        assert len(np.unique(keys)) == g.num_edges
        # Nonnegative finite affinities
        assert np.all(g.weights >= 0.0)
        assert np.all(np.isfinite(g.weights))
        # Exact symmetry of adjacency matrix and zero diagonal
        W = g.to_scipy_csr()
        assert (W - W.T).nnz == 0
        assert np.all(W.diagonal() == 0.0)

    # Mutual edges must be a subset of OR-symmetric edges
    sym_keys = set((g_sym.edge_index[0] * g_sym.num_nodes + g_sym.edge_index[1]).tolist())
    mut_keys = set((g_mut.edge_index[0] * g_mut.num_nodes + g_mut.edge_index[1]).tolist())
    assert mut_keys.issubset(sym_keys)
    assert len(mut_keys) < len(sym_keys)


def test_duplicate_coordinates_no_self_loops() -> None:
    X = np.array(
        [
            [0.0, 0.0],
            [0.0, 0.0],  # exact duplicate of node 0
            [0.0, 0.0],  # exact duplicate of node 0
            [1.0, 0.0],
            [2.0, 0.0],
            [3.0, 0.0],
        ],
        dtype=np.float64,
    )
    g = build_knn_graph(X, k=2, mode="symmetric")
    assert np.all(g.edge_index[0] < g.edge_index[1])
    W = g.to_scipy_csr()
    assert np.all(W.diagonal() == 0.0)


def test_stability_bounds_and_extremes() -> None:
    split = generate_two_moons(n_samples=250, noise=0.10, n_labeled=20, seed=11)
    g_base = build_knn_graph(split.X_train, k=8, mode="symmetric")

    # Zero perturbation => every edge in base graph survives 100% of the time
    s_zero, tau_zero = estimate_edge_stability(
        split.X_train, g_base, num_perturbations=5, tau=0.0, seed=1
    )
    assert tau_zero == 0.0
    assert np.allclose(s_zero, 1.0)

    # Moderate perturbation => values strictly in [0, 1] and not all identical
    s_mod, tau_mod = estimate_edge_stability(
        split.X_train, g_base, num_perturbations=15, tau_scale=0.35, seed=2
    )
    assert tau_mod > 0.0
    assert np.all((s_mod >= 0.0) & (s_mod <= 1.0))
    assert np.std(s_mod) > 0.0

    # Stability-weighted graph preserves aggregate weight sum and candidate edge set
    g_stab = build_stability_weighted_graph(g_base, s_mod, tau_abs=tau_mod, tau_scale=0.35, num_perturbations=15)
    assert np.array_equal(g_stab.edge_index, g_base.edge_index)
    assert np.isclose(np.sum(g_stab.weights), np.sum(g_base.weights), rtol=1e-9)
    assert not g_stab.zero_weight_fallback


def test_zero_weight_stability_fallback_and_isolated_nodes() -> None:
    X = np.array(
        [
            [0.0, 0.0],
            [0.1, 0.0],
            [0.2, 0.0],
            [10.0, 10.0],
            [10.1, 10.0],
            [10.2, 10.0],
        ],
        dtype=np.float64,
    )
    g_base = build_knn_graph(X, k=2, mode="symmetric")
    zeros = np.zeros(g_base.num_edges, dtype=np.float64)
    g_fallback = build_stability_weighted_graph(g_base, zeros)
    assert g_fallback.zero_weight_fallback is True
    assert np.allclose(g_fallback.weights, g_base.weights)

    # Isolated node handling: node 3 has zero incident edges
    g_iso = GraphData(
        num_nodes=4,
        edge_index=np.array([[0, 1], [1, 2]], dtype=np.int64),
        weights=np.array([0.8, 0.5], dtype=np.float64),
        distances=np.array([0.2, 0.4], dtype=np.float64),
        bandwidth=0.5,
        median_kth_dist=0.5,
        k=1,
        graph_type="custom",
    )
    diag = compute_graph_diagnostics(g_iso, y_train=np.array([0, 0, 1, 1]))
    assert diag["num_isolated_nodes"] == 1
    assert diag["num_connected_components"] == 2
    assert np.isclose(diag["weighted_cross_class_frac"], 0.5 / 1.3)


def test_shuffled_stability_control_preserves_distribution() -> None:
    split = generate_two_moons(n_samples=300, noise=0.20, n_labeled=20, seed=19)
    g_base = build_knn_graph(split.X_train, k=10, mode="symmetric")
    s, tau_abs = estimate_edge_stability(split.X_train, g_base, num_perturbations=12, tau_scale=0.3, seed=5)
    g_shuf = build_shuffled_stability_graph(g_base, s, n_bins=10, seed=99, tau_abs=tau_abs)

    assert g_shuf.stability is not None
    # Exact same multiset of stability scores
    assert np.allclose(np.sort(g_shuf.stability), np.sort(s))
    # Not identical ordering
    assert not np.allclose(g_shuf.stability, s)
    # Preserves aggregate affinity normalization
    assert np.isclose(np.sum(g_shuf.weights), np.sum(g_base.weights), rtol=1e-9)
