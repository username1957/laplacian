
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, Optional

import numpy as np
from scipy import sparse
from scipy.sparse.csgraph import connected_components
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score
from sklearn.neighbors import NearestNeighbors


@dataclass
class GraphData:
 
    num_nodes: int
    edge_index: np.ndarray  # shape (2, M), int64, strictly edge_index[0] < edge_index[1]
    weights: np.ndarray  # shape (M,), float64, nonnegative
    distances: np.ndarray  # shape (M,), float64, Euclidean distances in input space
    bandwidth: float
    median_kth_dist: float
    k: int
    graph_type: str
    stability: Optional[np.ndarray] = None  # shape (M,), float64 in [0, 1]
    raw_weights: Optional[np.ndarray] = None  # shape (M,), original W_ij before stability
    zero_weight_fallback: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def num_edges(self) -> int:
        return int(self.edge_index.shape[1])

    def to_scipy_csr(self) -> sparse.csr_matrix:
        n = self.num_nodes
        if self.num_edges == 0:
            return sparse.csr_matrix((n, n), dtype=np.float64)
        u = self.edge_index[0]
        v = self.edge_index[1]
        rows = np.concatenate([u, v])
        cols = np.concatenate([v, u])
        vals = np.concatenate([self.weights, self.weights])
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=np.float64)

    def degrees(self) -> np.ndarray:
        deg = np.zeros(self.num_nodes, dtype=np.float64)
        if self.num_edges > 0:
            np.add.at(deg, self.edge_index[0], self.weights)
            np.add.at(deg, self.edge_index[1], self.weights)
        return deg

    def binary_degrees(self, positive_only: bool = True) -> np.ndarray:
        deg = np.zeros(self.num_nodes, dtype=np.int64)
        if self.num_edges > 0:
            mask = self.weights > 0.0 if positive_only else np.ones(self.num_edges, dtype=bool)
            np.add.at(deg, self.edge_index[0, mask], 1)
            np.add.at(deg, self.edge_index[1, mask], 1)
        return deg


def compute_knn_neighbors(
    X: np.ndarray,
    k: int,
) -> tuple[np.ndarray, np.ndarray, float]:
    n = len(X)
    if k < 1 or k >= n:
        raise ValueError(f"k must satisfy 1 <= k < N (got k={k}, N={n}).")

    nn = NearestNeighbors(n_neighbors=k + 1, metric="euclidean", algorithm="auto")
    nn.fit(X)
    dists_raw, idx_raw = nn.kneighbors(X)

    self_ids = np.arange(n)[:, None]
    is_self = idx_raw == self_ids
    has_self = is_self.any(axis=1)

    nbr_idx = np.empty((n, k), dtype=np.int64)
    nbr_dists = np.empty((n, k), dtype=np.float64)

    if np.all(idx_raw[:, 0] == np.arange(n)):
        nbr_idx[:] = idx_raw[:, 1:]
        nbr_dists[:] = dists_raw[:, 1:]
    else:
        for i in range(n):
            if has_self[i]:
                pos = int(np.flatnonzero(is_self[i])[0])
                keep = [j for j in range(k + 1) if j != pos]
            else:
                keep = list(range(k))
            nbr_idx[i] = idx_raw[i, keep]
            nbr_dists[i] = dists_raw[i, keep]

    median_kth_dist = float(np.median(nbr_dists[:, -1]))
    return nbr_idx, nbr_dists, median_kth_dist


def _extract_undirected_edges_from_knn(
    nbr_idx: np.ndarray,
    mode: str = "symmetric",
) -> np.ndarray:
    n, k = nbr_idx.shape
    rows = np.repeat(np.arange(n, dtype=np.int64), k)
    cols = nbr_idx.reshape(-1)
    data = np.ones(n * k, dtype=np.int8)
    directed = sparse.csr_matrix((data, (rows, cols)), shape=(n, n))
    directed.setdiag(0)
    directed.eliminate_zeros()

    if mode == "symmetric":
        undirected = (directed + directed.T) > 0
    elif mode == "mutual":
        undirected = directed.multiply(directed.T) > 0
    else:
        raise ValueError(f"Unknown k-NN symmetrization mode: {mode!r}")

    upper = sparse.triu(undirected, k=1).tocoo()
    if upper.nnz == 0:
        return np.zeros((2, 0), dtype=np.int64)

    # Canonical lexicographic ordering on (u, v) with u < v.
    order = np.lexsort((upper.col, upper.row))
    u = upper.row[order].astype(np.int64)
    v = upper.col[order].astype(np.int64)
    return np.vstack([u, v])


def build_knn_graph(
    X: np.ndarray,
    k: int = 10,
    mode: str = "symmetric",
    bandwidth: Optional[float] = None,
) -> GraphData:
    X_arr = np.asarray(X, dtype=np.float64)
    n = len(X_arr)
    nbr_idx, _, median_kth_dist = compute_knn_neighbors(X_arr, k=k)
    edge_index = _extract_undirected_edges_from_knn(nbr_idx, mode=mode)

    h = float(median_kth_dist) if bandwidth is None else float(bandwidth)
    if h <= 1e-12:
        h = 1.0

    if edge_index.shape[1] > 0:
        diffs = X_arr[edge_index[0]] - X_arr[edge_index[1]]
        dists = np.linalg.norm(diffs, axis=1)
        weights = np.exp(-(dists ** 2) / (2.0 * h * h))
    else:
        dists = np.zeros(0, dtype=np.float64)
        weights = np.zeros(0, dtype=np.float64)

    graph_type = "symmetric_knn" if mode == "symmetric" else "mutual_knn"
    return GraphData(
        num_nodes=n,
        edge_index=edge_index,
        weights=weights,
        distances=dists,
        bandwidth=h,
        median_kth_dist=median_kth_dist,
        k=k,
        graph_type=graph_type,
        raw_weights=weights.copy(),
        metadata={"mode": mode, "bandwidth_rule": "median_kth_dist" if bandwidth is None else "fixed"},
    )


def estimate_edge_stability(
    X: np.ndarray,
    base_graph: GraphData,
    num_perturbations: int = 20,
    tau_scale: float = 0.30,
    tau: Optional[float] = None,
    seed: int = 42,
) -> tuple[np.ndarray, float]:
    if num_perturbations < 1:
        raise ValueError("num_perturbations must be >= 1.")

    X_arr = np.asarray(X, dtype=np.float64)
    n = base_graph.num_nodes
    m = base_graph.num_edges
    tau_abs = float(tau_scale * base_graph.median_kth_dist) if tau is None else float(tau)
    if tau_abs < 0.0:
        raise ValueError("Perturbation magnitude tau must be nonnegative.")

    if m == 0:
        return np.zeros(0, dtype=np.float64), tau_abs

    base_keys = base_graph.edge_index[0].astype(np.int64) * n + base_graph.edge_index[1].astype(np.int64)
    counts = np.zeros(m, dtype=np.int64)
    rng = np.random.default_rng(seed)

    for _ in range(num_perturbations):
        if tau_abs > 0.0:
            X_pert = X_arr + rng.normal(0.0, tau_abs, size=X_arr.shape)
        else:
            X_pert = X_arr
        nbr_idx_t, _, _ = compute_knn_neighbors(X_pert, k=base_graph.k)
        edges_t = _extract_undirected_edges_from_knn(nbr_idx_t, mode="symmetric")
        if edges_t.shape[1] == 0:
            continue
        keys_t = edges_t[0].astype(np.int64) * n + edges_t[1].astype(np.int64)
        # Both base_keys and keys_t are strictly sorted because edges are lexicographically sorted.
        idx = np.searchsorted(keys_t, base_keys)
        in_bounds = idx < len(keys_t)
        matched = np.zeros(m, dtype=bool)
        matched[in_bounds] = keys_t[idx[in_bounds]] == base_keys[in_bounds]
        counts += matched.astype(np.int64)

    stability = counts.astype(np.float64) / float(num_perturbations)
    return stability, tau_abs


def build_stability_weighted_graph(
    base_graph: GraphData,
    stability: np.ndarray,
    tau_abs: float = 0.0,
    tau_scale: float = 0.0,
    num_perturbations: int = 0,
    graph_type: str = "stability_weighted",
) -> GraphData:
    stability_arr = np.asarray(stability, dtype=np.float64)
    if stability_arr.shape != (base_graph.num_edges,):
        raise ValueError("stability array length must match base_graph.num_edges.")
    if np.any(stability_arr < -1e-12) or np.any(stability_arr > 1.0 + 1e-12):
        raise ValueError("stability values must lie in [0, 1].")
    stability_arr = np.clip(stability_arr, 0.0, 1.0)

    raw_w = base_graph.weights.copy()
    w_tilde = raw_w * stability_arr
    orig_sum = float(np.sum(raw_w))
    tilde_sum = float(np.sum(w_tilde))

    zero_fallback = False
    if base_graph.num_edges == 0:
        w_hat = w_tilde
    elif tilde_sum > 1e-12:
        w_hat = w_tilde * (orig_sum / tilde_sum)
    else:
        w_hat = raw_w.copy()
        zero_fallback = True

    return GraphData(
        num_nodes=base_graph.num_nodes,
        edge_index=base_graph.edge_index.copy(),
        weights=w_hat,
        distances=base_graph.distances.copy(),
        bandwidth=base_graph.bandwidth,
        median_kth_dist=base_graph.median_kth_dist,
        k=base_graph.k,
        graph_type=graph_type,
        stability=stability_arr,
        raw_weights=raw_w,
        zero_weight_fallback=zero_fallback,
        metadata={
            "tau_abs": float(tau_abs),
            "tau_scale": float(tau_scale),
            "num_perturbations": int(num_perturbations),
            "orig_weight_sum": orig_sum,
            "unnormalized_tilde_sum": tilde_sum,
            "zero_weight_fallback": zero_fallback,
        },
    )


def build_shuffled_stability_graph(
    base_graph: GraphData,
    stability: np.ndarray,
    n_bins: int = 10,
    seed: int = 42,
    tau_abs: float = 0.0,
    tau_scale: float = 0.0,
    num_perturbations: int = 0,
) -> GraphData:
    m = base_graph.num_edges
    if m == 0:
        return build_stability_weighted_graph(
            base_graph=base_graph,
            stability=np.zeros(0, dtype=np.float64),
            tau_abs=tau_abs,
            tau_scale=tau_scale,
            num_perturbations=num_perturbations,
            graph_type="shuffled_stability",
        )

    rng = np.random.default_rng(seed)
    order = np.argsort(base_graph.distances, kind="mergesort")
    effective_bins = max(1, min(n_bins, m))
    chunks = np.array_split(order, effective_bins)

    shuffled = np.asarray(stability, dtype=np.float64).copy()
    for chunk in chunks:
        shuffled[chunk] = rng.permutation(shuffled[chunk])

    graph = build_stability_weighted_graph(
        base_graph=base_graph,
        stability=shuffled,
        tau_abs=tau_abs,
        tau_scale=tau_scale,
        num_perturbations=num_perturbations,
        graph_type="shuffled_stability",
    )
    graph.metadata["shuffle_bins"] = int(effective_bins)
    graph.metadata["shuffle_seed"] = int(seed)
    return graph


def compute_graph_diagnostics(
    graph: GraphData,
    y_train: np.ndarray,
    X_clean: Optional[np.ndarray] = None,
) -> Dict[str, Any]:
    n = graph.num_nodes
    m = graph.num_edges
    active_mask = graph.weights > 0.0
    m_active = int(np.sum(active_mask))

    bin_deg = graph.binary_degrees(positive_only=True)
    w_deg = graph.degrees()

    adj = graph.to_scipy_csr()
    adj.eliminate_zeros()
    n_components, comp_labels = connected_components(adj, directed=False)
    comp_sizes = np.bincount(comp_labels)
    largest_component_frac = float(np.max(comp_sizes) / n) if len(comp_sizes) > 0 else 0.0

    diag: Dict[str, Any] = {
        "graph_type": graph.graph_type,
        "num_nodes": int(n),
        "num_edges": int(m),
        "num_active_edges": int(m_active),
        "mean_degree": float(np.mean(bin_deg)),
        "std_degree": float(np.std(bin_deg)),
        "mean_weighted_degree": float(np.mean(w_deg)),
        "num_isolated_nodes": int(np.sum(bin_deg == 0)),
        "isolated_node_frac": float(np.mean(bin_deg == 0)),
        "num_connected_components": int(n_components),
        "largest_component_frac": largest_component_frac,
        "bandwidth": float(graph.bandwidth),
        "median_kth_dist": float(graph.median_kth_dist),
        "zero_weight_fallback": bool(graph.zero_weight_fallback),
    }

    if m > 0:
        u = graph.edge_index[0]
        v = graph.edge_index[1]
        is_cross = (y_train[u] != y_train[v]).astype(np.float64)
        is_within = 1.0 - is_cross

        w_sum = float(np.sum(graph.weights))
        diag["unweighted_cross_class_frac"] = float(np.mean(is_cross[active_mask])) if m_active > 0 else 0.0
        diag["weighted_cross_class_frac"] = float(np.sum(graph.weights * is_cross) / w_sum) if w_sum > 0 else 0.0
        diag["num_cross_class_edges"] = int(np.sum(is_cross))
        diag["num_within_class_edges"] = int(np.sum(is_within))

        if X_clean is not None and w_sum > 0:
            clean_dists = np.linalg.norm(X_clean[u] - X_clean[v], axis=1)
            diag["weighted_mean_clean_edge_dist"] = float(np.sum(graph.weights * clean_dists) / w_sum)
            diag["unweighted_mean_clean_edge_dist"] = float(np.mean(clean_dists[active_mask])) if m_active > 0 else 0.0

        if graph.stability is not None:
            s = graph.stability
            diag["mean_stability"] = float(np.mean(s))
            diag["std_stability"] = float(np.std(s))
            diag["frac_zero_stability"] = float(np.mean(s == 0.0))
            diag["frac_one_stability"] = float(np.mean(s == 1.0))

            within_mask = is_within.astype(bool)
            cross_mask = is_cross.astype(bool)
            diag["within_class_mean_stability"] = float(np.mean(s[within_mask])) if np.any(within_mask) else np.nan
            diag["within_class_std_stability"] = float(np.std(s[within_mask])) if np.any(within_mask) else np.nan
            diag["cross_class_mean_stability"] = float(np.mean(s[cross_mask])) if np.any(cross_mask) else np.nan
            diag["cross_class_std_stability"] = float(np.std(s[cross_mask])) if np.any(cross_mask) else np.nan

            # Distance-stability correlation
            if np.std(s) > 1e-12 and np.std(graph.distances) > 1e-12:
                rho, pval = spearmanr(graph.distances, s)
                diag["spearman_dist_stability"] = float(rho)
                diag["spearman_dist_stability_pval"] = float(pval)
            else:
                diag["spearman_dist_stability"] = np.nan
                diag["spearman_dist_stability_pval"] = np.nan

            # Discriminative power for within-class vs cross-class edges
            if np.any(within_mask) and np.any(cross_mask):
                diag["roc_auc_stability"] = float(roc_auc_score(is_within, s))
                diag["ap_cross_from_instability"] = float(average_precision_score(is_cross, 1.0 - s))
                diag["roc_auc_neg_distance"] = float(roc_auc_score(is_within, -graph.distances))
                diag["ap_cross_from_distance"] = float(average_precision_score(is_cross, graph.distances))

                # Check whether stability adds discriminative signal beyond edge distance
                # using a simple 2-feature standardized logistic probe (diagnostic only).
                dist_z = (graph.distances - np.mean(graph.distances)) / (np.std(graph.distances) + 1e-12)
                stab_z = (s - np.mean(s)) / (np.std(s) + 1e-12)
                X_pair = np.column_stack([dist_z, stab_z])
                clf = LogisticRegression(C=10.0, max_iter=200)
                clf.fit(X_pair, is_within.astype(int))
                probs = clf.predict_proba(X_pair)[:, 1]
                diag["roc_auc_dist_plus_stability"] = float(roc_auc_score(is_within, probs))
                diag["logreg_coef_dist"] = float(clf.coef_[0, 0])
                diag["logreg_coef_stability"] = float(clf.coef_[0, 1])
            else:
                diag["roc_auc_stability"] = np.nan
                diag["ap_cross_from_instability"] = np.nan
                diag["roc_auc_neg_distance"] = np.nan
                diag["ap_cross_from_distance"] = np.nan
                diag["roc_auc_dist_plus_stability"] = np.nan
                diag["logreg_coef_dist"] = np.nan
                diag["logreg_coef_stability"] = np.nan
    else:
        diag["unweighted_cross_class_frac"] = 0.0
        diag["weighted_cross_class_frac"] = 0.0
        diag["num_cross_class_edges"] = 0
        diag["num_within_class_edges"] = 0

    return diag
