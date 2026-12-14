from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import stats

from swglr.data import DatasetSplit
from swglr.graphs import (
    GraphData,
    build_knn_graph,
    build_shuffled_stability_graph,
    build_stability_weighted_graph,
    compute_graph_diagnostics,
    estimate_edge_stability,
)
from swglr.train import TrainConfig, TrainResult, train_and_evaluate, tune_lambda_on_validation

METHODS = (
    "supervised",
    "standard_laplacian",
    "mutual_knn",
    "stability_weighted",
    "shuffled_stability",
)

METHOD_LABELS = {
    "supervised": "Supervised MLP",
    "standard_laplacian": "Standard k-NN Laplacian",
    "mutual_knn": "Mutual k-NN Laplacian",
    "stability_weighted": "Stability-Weighted Laplacian (Ours)",
    "shuffled_stability": "Shuffled Stability Control",
}


def build_all_graphs(
    X_train: np.ndarray,
    k: int = 10,
    num_perturbations: int = 20,
    tau_scale: float = 0.30,
    seed: int = 42,
    shuffle_bins: int = 10,
) -> Dict[str, Optional[GraphData]]:
    base_graph = build_knn_graph(X_train, k=k, mode="symmetric")
    mutual_graph = build_knn_graph(
        X_train,
        k=k,
        mode="mutual",
        bandwidth=base_graph.bandwidth,
    )
    stability, tau_abs = estimate_edge_stability(
        X=X_train,
        base_graph=base_graph,
        num_perturbations=num_perturbations,
        tau_scale=tau_scale,
        seed=seed + 50_000,
    )
    stable_graph = build_stability_weighted_graph(
        base_graph=base_graph,
        stability=stability,
        tau_abs=tau_abs,
        tau_scale=tau_scale,
        num_perturbations=num_perturbations,
        graph_type="stability_weighted",
    )
    shuffled_graph = build_shuffled_stability_graph(
        base_graph=base_graph,
        stability=stability,
        n_bins=shuffle_bins,
        seed=seed + 60_000,
        tau_abs=tau_abs,
        tau_scale=tau_scale,
        num_perturbations=num_perturbations,
    )

    return {
        "supervised": None,
        "standard_laplacian": base_graph,
        "mutual_knn": mutual_graph,
        "stability_weighted": stable_graph,
        "shuffled_stability": shuffled_graph,
    }


def record_experiment_result(
    experiment_id: str,
    method: str,
    split: DatasetSplit,
    graph: Optional[GraphData],
    config: TrainConfig,
    result: TrainResult,
    k: int,
    tau_scale: float,
    num_perturbations: int,
    output_path: str = "",
    tuning_trace: Optional[List[Dict[str, Any]]] = None,
    graph_diag: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    if graph_diag is None and graph is not None:
        graph_diag = compute_graph_diagnostics(graph, split.y_train, split.X_train_clean)

    arch_str = (
        f"{split.X_train.shape[1]}-"
        + "-".join(str(h) for h in config.hidden_dims)
        + f"-{config.embed_dim}-{split.num_classes}"
    )

    rec: Dict[str, Any] = {
        "experiment_id": experiment_id,
        "seed": int(config.seed),
        "dataset": split.metadata.get("dataset", "unknown"),
        "n_train": int(len(split.X_train)),
        "n_val": int(len(split.X_val)),
        "n_test": int(len(split.X_test)),
        "noise": float(split.metadata.get("noise", 0.0)),
        "n_labeled": int(len(split.labeled_idx)),
        "architecture": arch_str,
        "method": method,
        "graph_type": graph.graph_type if graph is not None else "none",
        "k": int(k) if graph is not None else 0,
        "bandwidth": float(graph.bandwidth) if graph is not None else 0.0,
        "median_kth_dist": float(graph.median_kth_dist) if graph is not None else 0.0,
        "tau_scale": float(tau_scale) if method in ("stability_weighted", "shuffled_stability") else 0.0,
        "tau_abs": float(graph.metadata.get("tau_abs", 0.0)) if graph is not None else 0.0,
        "num_perturbations": int(num_perturbations)
        if method in ("stability_weighted", "shuffled_stability")
        else 0,
        "lam": float(config.lam),
        "lr": float(config.lr),
        "max_epochs": int(config.max_epochs),
        "patience": int(config.patience),
        "best_epoch": int(result.best_epoch),
        "epochs_ran": int(result.epochs_ran),
        "train_labeled_acc": float(result.train_labeled_acc),
        "train_all_acc": float(result.train_all_acc),
        "val_acc": float(result.val_acc),
        "val_loss": float(result.val_loss),
        "test_acc": float(result.test_acc),
        "test_loss": float(result.test_loss),
        "final_sup_loss": float(result.final_sup_loss),
        "final_graph_loss": float(result.final_graph_loss),
        "train_time_sec": float(result.train_time_sec),
        "effective_rank_train": float(result.rep_metrics_train.get("effective_rank", 0.0)),
        "effective_rank_test": float(result.rep_metrics_test.get("effective_rank", 0.0)),
        "embedding_mean_var_train": float(result.rep_metrics_train.get("embedding_mean_var", 0.0)),
        "fisher_sep_train": float(result.rep_metrics_train.get("fisher_class_separation", 0.0)),
        "fisher_sep_test": float(result.rep_metrics_test.get("fisher_class_separation", 0.0)),
        "num_edges": int(graph_diag["num_edges"]) if graph_diag else 0,
        "num_active_edges": int(graph_diag["num_active_edges"]) if graph_diag else 0,
        "num_isolated_nodes": int(graph_diag["num_isolated_nodes"]) if graph_diag else 0,
        "weighted_cross_class_frac": float(graph_diag["weighted_cross_class_frac"]) if graph_diag else 0.0,
        "zero_weight_fallback": bool(graph.zero_weight_fallback) if graph is not None else False,
        "output_path": output_path,
    }
    if tuning_trace is not None:
        rec["tuning_trace_json"] = json.dumps(tuning_trace)
    return rec


def run_method_with_tuning(
    experiment_id: str,
    method: str,
    split: DatasetSplit,
    graph: Optional[GraphData],
    base_config: TrainConfig,
    lambda_grid: Sequence[float],
    k: int,
    tau_scale: float,
    num_perturbations: int,
    output_path: str = "",
) -> Dict[str, Any]:
    if method == "supervised":
        cfg = TrainConfig(**vars(base_config))
        cfg.lam = 0.0
        res = train_and_evaluate(split=split, graph=None, config=cfg)
        trace = [{"lam": 0.0, "val_acc": res.val_acc, "val_loss": res.val_loss, "best_epoch": res.best_epoch}]
        return record_experiment_result(
            experiment_id=experiment_id,
            method=method,
            split=split,
            graph=None,
            config=cfg,
            result=res,
            k=k,
            tau_scale=tau_scale,
            num_perturbations=num_perturbations,
            output_path=output_path,
            tuning_trace=trace,
        )

    best_lam, best_res, trace = tune_lambda_on_validation(
        split=split,
        graph=graph,
        base_config=base_config,
        lambda_grid=lambda_grid,
    )
    cfg = TrainConfig(**vars(base_config))
    cfg.lam = best_lam
    return record_experiment_result(
        experiment_id=experiment_id,
        method=method,
        split=split,
        graph=graph,
        config=cfg,
        result=best_res,
        k=k,
        tau_scale=tau_scale,
        num_perturbations=num_perturbations,
        output_path=output_path,
        tuning_trace=trace,
    )


def save_records_csv(records: List[Dict[str, Any]], path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    if not records:
        return
    fieldnames = list(records[0].keys())
    with p.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)


def save_json(obj: Any, path: str | Path) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2)


def paired_difference_stats(vals_a: Sequence[float], vals_b: Sequence[float]) -> Dict[str, float]:
    a = np.asarray(vals_a, dtype=np.float64)
    b = np.asarray(vals_b, dtype=np.float64)
    diffs = a - b
    n = len(diffs)
    mean_diff = float(np.mean(diffs))
    if n < 2:
        return {
            "n": n,
            "mean_diff": mean_diff,
            "std_diff": 0.0,
            "ci95_halfwidth": float("nan"),
        }
    std_diff = float(np.std(diffs, ddof=1))
    se = std_diff / math.sqrt(n)
    t_crit = float(stats.t.ppf(0.975, df=n - 1))
    return {
        "n": n,
        "mean_diff": mean_diff,
        "std_diff": std_diff,
        "ci95_halfwidth": t_crit * se,
    }
