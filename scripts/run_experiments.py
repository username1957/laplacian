#!/usr/bin/env python3
"""Master experiment runner for SWGLR research project.

Supports stages:
  - pilot         : Phase 3 baseline behavior (Supervised vs Standard Laplacian across noise & lambda)
  - diagnostics   : Phase 4 edge-stability mechanism & graph-quality diagnostics
  - main          : Phase 5 Two Moons main benchmark (5 methods x 5 noise x 3 label budgets x 5 seeds)
  - ablations     : Phase 6 ablations (tau_scale, T, k, excessive lambda failure analysis)
  - snapshots     : Representative trained models & grids for decision-boundary / graph plots
  - fashion_mnist : Phase 8 real-world validation on Fashion-MNIST PCA-40
"""

from __future__ import annotations

import argparse
import os
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
import torch
import yaml

from swglr.data import generate_two_moons, load_fashion_mnist
from swglr.experiments import (
    METHODS,
    build_all_graphs,
    record_experiment_result,
    run_method_with_tuning,
    save_json,
    save_records_csv,
)
from swglr.graphs import (
    GraphData,
    build_knn_graph,
    build_shuffled_stability_graph,
    build_stability_weighted_graph,
    compute_graph_diagnostics,
    compute_knn_neighbors,
    estimate_edge_stability,
)
from swglr.models import SemiSupervisedMLP
from swglr.train import TrainConfig, train_and_evaluate, tune_lambda_on_validation


def _load_yaml(path: Path) -> Dict[str, Any]:
    with path.open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _configure_worker_threads(num_workers: int) -> None:
    threads = 2 if num_workers >= 2 else 4
    torch.set_num_threads(threads)


def _run_main_block(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    _configure_worker_threads(task["workers"])
    split = generate_two_moons(
        n_samples=task["n_samples"],
        noise=task["noise"],
        n_labeled=task["n_labeled"],
        seed=task["seed"],
        train_frac=task["train_frac"],
        val_frac=task["val_frac"],
    )
    graphs = build_all_graphs(
        X_train=split.X_train,
        k=task["k"],
        num_perturbations=task["T"],
        tau_scale=task["tau_scale"],
        seed=task["seed"],
        shuffle_bins=task["shuffle_bins"],
    )
    recs: List[Dict[str, Any]] = []
    for method in METHODS:
        t_cfg = TrainConfig(**task["train_cfg"])
        t_cfg.seed = task["seed"]
        exp_id = f"main_tm_{method}_n{task['noise']:.2f}_L{task['n_labeled']}_s{task['seed']}"
        rec = run_method_with_tuning(
            experiment_id=exp_id,
            method=method,
            split=split,
            graph=graphs[method],
            base_config=t_cfg,
            lambda_grid=task["lambda_grid"],
            k=task["k"],
            tau_scale=task["tau_scale"],
            num_perturbations=task["T"],
            output_path=task["out_csv"],
        )
        recs.append(rec)
    return recs


def _run_tau_block(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    _configure_worker_threads(task["workers"])
    noise = task["noise"]
    seed = task["seed"]
    split = generate_two_moons(
        n_samples=task["n_samples"],
        noise=noise,
        n_labeled=task["n_labeled"],
        seed=seed,
    )
    base_g = build_knn_graph(split.X_train, k=task["base_k"], mode="symmetric")
    recs: List[Dict[str, Any]] = []

    t_cfg = TrainConfig(**task["train_cfg"])
    t_cfg.seed = seed
    recs.append(
        run_method_with_tuning(
            experiment_id=f"abl_tau_std_n{noise:.2f}_s{seed}",
            method="standard_laplacian",
            split=split,
            graph=base_g,
            base_config=t_cfg,
            lambda_grid=task["lambda_grid"],
            k=task["base_k"],
            tau_scale=0.0,
            num_perturbations=0,
            output_path=task["out_csv"],
        )
    )
    for tau_s in task["tau_sweep"]:
        stab, tau_abs = estimate_edge_stability(
            split.X_train,
            base_g,
            num_perturbations=task["base_T"],
            tau_scale=float(tau_s),
            seed=seed + 50_000,
        )
        stab_g = build_stability_weighted_graph(
            base_g, stab, tau_abs=tau_abs, tau_scale=float(tau_s), num_perturbations=task["base_T"]
        )
        shuf_g = build_shuffled_stability_graph(
            base_g,
            stab,
            n_bins=task["shuffle_bins"],
            seed=seed + 60_000,
            tau_abs=tau_abs,
            tau_scale=float(tau_s),
            num_perturbations=task["base_T"],
        )
        for m_name, g_obj in (("stability_weighted", stab_g), ("shuffled_stability", shuf_g)):
            t_cfg = TrainConfig(**task["train_cfg"])
            t_cfg.seed = seed
            recs.append(
                run_method_with_tuning(
                    experiment_id=f"abl_tau_{m_name}_n{noise:.2f}_tau{tau_s:.2f}_s{seed}",
                    method=m_name,
                    split=split,
                    graph=g_obj,
                    base_config=t_cfg,
                    lambda_grid=task["lambda_grid"],
                    k=task["base_k"],
                    tau_scale=float(tau_s),
                    num_perturbations=task["base_T"],
                    output_path=task["out_csv"],
                )
            )
    return recs


def _run_k_block(task: Dict[str, Any]) -> List[Dict[str, Any]]:
    _configure_worker_threads(task["workers"])
    seed = task["seed"]
    noise = task["noise"]
    split = generate_two_moons(
        n_samples=task["n_samples"],
        noise=noise,
        n_labeled=task["n_labeled"],
        seed=seed,
    )
    recs: List[Dict[str, Any]] = []
    for k_val in task["k_sweep"]:
        graphs = build_all_graphs(
            X_train=split.X_train,
            k=int(k_val),
            num_perturbations=task["base_T"],
            tau_scale=task["base_tau"],
            seed=seed,
            shuffle_bins=task["shuffle_bins"],
        )
        for m_name in ("standard_laplacian", "mutual_knn", "stability_weighted", "shuffled_stability"):
            t_cfg = TrainConfig(**task["train_cfg"])
            t_cfg.seed = seed
            recs.append(
                run_method_with_tuning(
                    experiment_id=f"abl_k{k_val}_{m_name}_n{noise:.2f}_s{seed}",
                    method=m_name,
                    split=split,
                    graph=graphs[m_name],
                    base_config=t_cfg,
                    lambda_grid=task["lambda_grid"],
                    k=int(k_val),
                    tau_scale=task["base_tau"],
                    num_perturbations=task["base_T"],
                    output_path=task["out_csv"],
                )
            )
    return recs


def _run_fmnist_block(task: Dict[str, Any]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    _configure_worker_threads(task["workers"])
    f_noise = task["f_noise"]
    n_labeled = task["n_labeled"]
    seed = task["seed"]
    split = load_fashion_mnist(
        n_train=task["n_train"],
        n_val=task["n_val"],
        n_test=task["n_test"],
        n_labeled=n_labeled,
        pca_dim=task["pca_dim"],
        feature_noise=f_noise,
        seed=seed,
    )
    graphs = build_all_graphs(
        X_train=split.X_train,
        k=task["k"],
        num_perturbations=task["T"],
        tau_scale=task["tau_scale"],
        seed=seed,
        shuffle_bins=task["shuffle_bins"],
    )
    diag_rows: List[Dict[str, Any]] = []
    for m_name in ("standard_laplacian", "mutual_knn", "stability_weighted", "shuffled_stability"):
        d = compute_graph_diagnostics(graphs[m_name], split.y_train, split.X_train_clean)
        d.update({"method": m_name, "noise": float(f_noise), "n_labeled": int(n_labeled), "seed": int(seed)})
        diag_rows.append(d)

    recs: List[Dict[str, Any]] = []
    for method in METHODS:
        t_cfg = TrainConfig(**task["train_cfg"])
        t_cfg.seed = seed
        exp_id = f"fmnist_{method}_n{f_noise:.2f}_L{n_labeled}_s{seed}"
        recs.append(
            run_method_with_tuning(
                experiment_id=exp_id,
                method=method,
                split=split,
                graph=graphs[method],
                base_config=t_cfg,
                lambda_grid=task["lambda_grid"],
                k=task["k"],
                tau_scale=task["tau_scale"],
                num_perturbations=task["T"],
                output_path=task["out_csv"],
            )
        )
    return recs, diag_rows


def run_pilot(raw_dir: Path, smoke: bool = False) -> None:
    """Phase 3: Establish Supervised vs Standard Laplacian baseline behavior across noise & lambda."""
    torch.set_num_threads(4)
    t0 = time.perf_counter()
    noise_levels = [0.05, 0.20, 0.40] if smoke else [0.05, 0.10, 0.20, 0.30, 0.40]
    lam_grid = [0.0, 0.1, 1.0, 5.0] if smoke else [0.0, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0, 100.0]
    seeds = [0, 1] if smoke else [0, 1, 2]
    n_labeled = 20
    k = 10

    records: List[Dict[str, Any]] = []
    out_csv = raw_dir / "pilot_baselines.csv"

    for noise in noise_levels:
        for seed in seeds:
            split = generate_two_moons(n_samples=2000, noise=noise, n_labeled=n_labeled, seed=seed)
            base_graph = build_knn_graph(split.X_train, k=k, mode="symmetric")
            diag = compute_graph_diagnostics(base_graph, split.y_train, split.X_train_clean)

            for lam in lam_grid:
                method = "supervised" if lam == 0.0 else "standard_laplacian"
                cfg = TrainConfig(max_epochs=200 if smoke else 600, patience=40 if smoke else 80, lam=lam, seed=seed)
                res = train_and_evaluate(
                    split=split,
                    graph=None if lam == 0.0 else base_graph,
                    config=cfg,
                )
                exp_id = f"pilot_{method}_n{noise:.2f}_L{n_labeled}_lam{lam}_s{seed}"
                rec = record_experiment_result(
                    experiment_id=exp_id,
                    method=method,
                    split=split,
                    graph=None if lam == 0.0 else base_graph,
                    config=cfg,
                    result=res,
                    k=k,
                    tau_scale=0.0,
                    num_perturbations=0,
                    output_path=str(out_csv),
                    graph_diag=None if lam == 0.0 else diag,
                )
                records.append(rec)

    save_records_csv(records, out_csv)
    print(f"[pilot] Saved {len(records)} runs to {out_csv} in {time.perf_counter() - t0:.1f}s")


def run_diagnostics(raw_dir: Path, smoke: bool = False) -> None:
    """Phase 4: Test edge-stability hypothesis across noise, tau_scale, and k."""
    t0 = time.perf_counter()
    noise_levels = [0.05, 0.20, 0.40] if smoke else [0.05, 0.10, 0.20, 0.30, 0.40]
    tau_scales = [0.15, 0.75, 1.50] if smoke else [0.05, 0.15, 0.30, 0.50, 0.75, 1.00, 1.50]
    seeds = [0, 1] if smoke else [0, 1, 2, 3, 4]
    k_default = 10
    T = 10 if smoke else 20

    rows: List[Dict[str, Any]] = []
    out_csv = raw_dir / "edge_stability_diagnostics.csv"

    for noise in noise_levels:
        for seed in seeds:
            split = generate_two_moons(n_samples=2000, noise=noise, n_labeled=40, seed=seed)
            base_g = build_knn_graph(split.X_train, k=k_default, mode="symmetric")
            mut_g = build_knn_graph(split.X_train, k=k_default, mode="mutual", bandwidth=base_g.bandwidth)

            for g_name, g in (("standard_laplacian", base_g), ("mutual_knn", mut_g)):
                d = compute_graph_diagnostics(g, split.y_train, split.X_train_clean)
                d.update(
                    {
                        "noise": noise,
                        "seed": seed,
                        "k": k_default,
                        "tau_scale": 0.0,
                        "tau_abs": 0.0,
                        "num_perturbations": 0,
                        "method": g_name,
                    }
                )
                rows.append(d)

            for tau_scale in tau_scales:
                stab, tau_abs = estimate_edge_stability(
                    split.X_train,
                    base_g,
                    num_perturbations=T,
                    tau_scale=tau_scale,
                    seed=seed + 50_000,
                )
                stab_g = build_stability_weighted_graph(
                    base_g, stab, tau_abs=tau_abs, tau_scale=tau_scale, num_perturbations=T
                )
                shuf_g = build_shuffled_stability_graph(
                    base_g, stab, n_bins=10, seed=seed + 60_000, tau_abs=tau_abs, tau_scale=tau_scale, num_perturbations=T
                )
                for g_name, g in (("stability_weighted", stab_g), ("shuffled_stability", shuf_g)):
                    d = compute_graph_diagnostics(g, split.y_train, split.X_train_clean)
                    d.update(
                        {
                            "noise": noise,
                            "seed": seed,
                            "k": k_default,
                            "tau_scale": tau_scale,
                            "tau_abs": tau_abs,
                            "num_perturbations": T,
                            "method": g_name,
                        }
                    )
                    rows.append(d)

    all_keys: List[str] = []
    for r in rows:
        for k_col in r.keys():
            if k_col not in all_keys:
                all_keys.append(k_col)
    norm_rows = [{k_col: r.get(k_col, "") for k_col in all_keys} for r in rows]
    save_records_csv(norm_rows, out_csv)

    # Save detailed edge-level snapshots for representative seed=0 at noise=0.20 and 0.30 (tau_scale=0.75)
    for noise_snap in (0.20, 0.30):
        split = generate_two_moons(n_samples=2000, noise=noise_snap, n_labeled=20, seed=0)
        base_g = build_knn_graph(split.X_train, k=10, mode="symmetric")
        _, nbr_dists, _ = compute_knn_neighbors(split.X_train, k=10)
        node_dk = nbr_dists[:, -1]
        stab, tau_abs = estimate_edge_stability(
            split.X_train, base_g, num_perturbations=T, tau_scale=0.75, seed=50_000
        )
        stab_g = build_stability_weighted_graph(
            base_g, stab, tau_abs=tau_abs, tau_scale=0.75, num_perturbations=T
        )
        u, v = base_g.edge_index[0], base_g.edge_index[1]
        is_cross = (split.y_train[u] != split.y_train[v]).astype(np.int64)
        clean_dists = np.linalg.norm(split.X_train_clean[u] - split.X_train_clean[v], axis=1)
        edge_local_scale = 0.5 * (node_dk[u] + node_dk[v])
        np.savez_compressed(
            raw_dir / f"edge_snapshot_n{noise_snap:.2f}_s0.npz",
            X_train=split.X_train,
            X_train_clean=split.X_train_clean,
            y_train=split.y_train,
            labeled_idx=split.labeled_idx,
            edge_index=base_g.edge_index,
            orig_weights=base_g.weights,
            stab_weights=stab_g.weights,
            stability=stab,
            distances=base_g.distances,
            clean_distances=clean_dists,
            edge_local_scale=edge_local_scale,
            is_cross=is_cross,
            tau_abs=np.array([tau_abs]),
        )

    # Controlled direct graph-corruption check (distinct from observation noise)
    split_c = generate_two_moons(n_samples=2000, noise=0.10, n_labeled=40, seed=0)
    base_c = build_knn_graph(split_c.X_train, k=10, mode="symmetric")
    rng = np.random.default_rng(777)
    n_nodes = base_c.num_nodes
    existing = set((base_c.edge_index[0] * n_nodes + base_c.edge_index[1]).tolist())
    n_inject = max(1, int(0.05 * base_c.num_edges))
    inj_u, inj_v = [], []
    while len(inj_u) < n_inject:
        a, b = int(rng.integers(0, n_nodes)), int(rng.integers(0, n_nodes))
        if a == b:
            continue
        if a > b:
            a, b = b, a
        key = a * n_nodes + b
        if key not in existing:
            existing.add(key)
            inj_u.append(a)
            inj_v.append(b)
    comb_u = np.concatenate([base_c.edge_index[0], np.array(inj_u, dtype=np.int64)])
    comb_v = np.concatenate([base_c.edge_index[1], np.array(inj_v, dtype=np.int64)])
    order = np.lexsort((comb_v, comb_u))
    comb_edges = np.vstack([comb_u[order], comb_v[order]])
    is_injected = np.concatenate([np.zeros(base_c.num_edges, dtype=bool), np.ones(n_inject, dtype=bool)])[order]
    comb_dists = np.linalg.norm(split_c.X_train[comb_edges[0]] - split_c.X_train[comb_edges[1]], axis=1)
    comb_weights = np.exp(-(comb_dists ** 2) / (2.0 * base_c.bandwidth ** 2))
    corrupted_g = GraphData(
        num_nodes=n_nodes,
        edge_index=comb_edges,
        weights=comb_weights,
        distances=comb_dists,
        bandwidth=base_c.bandwidth,
        median_kth_dist=base_c.median_kth_dist,
        k=base_c.k,
        graph_type="corrupted_shortcut",
    )
    stab_corr, _ = estimate_edge_stability(
        split_c.X_train, corrupted_g, num_perturbations=T, tau_scale=0.75, seed=50_000
    )
    save_json(
        {
            "note": "Direct graph corruption (random shortcut edges) is distinct from observation noise. Feature-space k-NN reconstruction trivially assigns near-zero stability to shortcuts unsupported by feature geometry.",
            "n_base_edges": int(base_c.num_edges),
            "n_injected_shortcuts": int(n_inject),
            "mean_stability_base_edges": float(np.mean(stab_corr[~is_injected])),
            "mean_stability_injected_shortcuts": float(np.mean(stab_corr[is_injected])),
            "frac_injected_with_zero_stability": float(np.mean(stab_corr[is_injected] == 0.0)),
        },
        raw_dir / "direct_corruption_diagnostic.json",
    )

    print(f"[diagnostics] Saved {len(norm_rows)} diagnostic rows to {out_csv} in {time.perf_counter() - t0:.1f}s")


def run_main_two_moons(config_path: Path, raw_dir: Path, smoke: bool = False, workers: int = 4) -> None:
    """Phase 5: Main Two Moons benchmark across all 5 methods, noise levels, label budgets, and seeds."""
    t0 = time.perf_counter()
    cfg = _load_yaml(config_path)
    noise_levels = [0.05, 0.20, 0.40] if smoke else cfg["noise_levels"]
    label_budgets = [20] if smoke else cfg["label_budgets"]
    seeds = [0, 1] if smoke else cfg["seeds"]
    k = int(cfg["k"])
    T = 10 if smoke else int(cfg["num_perturbations"])
    tau_scale = float(cfg["tau_scale"])
    shuffle_bins = int(cfg["shuffle_bins"])
    lambda_grid = [0.1, 1.0, 10.0] if smoke else cfg["lambda_grid"]

    train_cfg_dict = dict(
        hidden_dims=tuple(cfg["model"]["hidden_dims"]),
        embed_dim=int(cfg["model"]["embed_dim"]),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        max_epochs=200 if smoke else int(cfg["training"]["max_epochs"]),
        patience=40 if smoke else int(cfg["training"]["patience"]),
        device=str(cfg["training"]["device"]),
    )

    out_csv = raw_dir / "two_moons_main.csv"
    tasks = []
    for noise in noise_levels:
        for n_labeled in label_budgets:
            for seed in seeds:
                tasks.append(
                    {
                        "n_samples": int(cfg["n_samples"]),
                        "noise": float(noise),
                        "n_labeled": int(n_labeled),
                        "seed": int(seed),
                        "train_frac": float(cfg["train_frac"]),
                        "val_frac": float(cfg["val_frac"]),
                        "k": k,
                        "T": T,
                        "tau_scale": tau_scale,
                        "shuffle_bins": shuffle_bins,
                        "lambda_grid": lambda_grid,
                        "train_cfg": train_cfg_dict,
                        "out_csv": str(out_csv),
                        "workers": workers,
                    }
                )

    records: List[Dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, recs in enumerate(ex.map(_run_main_block, tasks), start=1):
                records.extend(recs)
                if idx % 10 == 0 or idx == len(tasks):
                    print(
                        f"[main] Completed {idx}/{len(tasks)} splits ({len(records)} runs, "
                        f"elapsed {time.perf_counter() - t0:.1f}s)"
                    )
    else:
        for idx, task in enumerate(tasks, start=1):
            records.extend(_run_main_block(task))
            if idx % 5 == 0 or idx == len(tasks):
                print(
                    f"[main] Completed {idx}/{len(tasks)} splits ({len(records)} runs, "
                    f"elapsed {time.perf_counter() - t0:.1f}s)"
                )

    save_records_csv(records, out_csv)
    print(f"[main] Saved {len(records)} records to {out_csv} in {time.perf_counter() - t0:.1f}s")


def run_ablations(config_path: Path, raw_dir: Path, smoke: bool = False, workers: int = 4) -> None:
    """Phase 6 & 7: Perturbation scale, perturbation count T, neighborhood size k, and excessive lambda."""
    t0 = time.perf_counter()
    cfg = _load_yaml(config_path)
    noise_levels = [0.20] if smoke else cfg["base_noise_levels"]
    n_labeled = int(cfg["base_n_labeled"])
    seeds = [0, 1] if smoke else cfg["seeds"]
    base_k = int(cfg["base_k"])
    base_T = 10 if smoke else int(cfg["base_num_perturbations"])
    base_tau = float(cfg["base_tau_scale"])
    shuffle_bins = int(cfg["shuffle_bins"])
    lambda_grid = [0.1, 1.0, 10.0] if smoke else cfg["lambda_grid"]

    train_cfg_dict = dict(
        hidden_dims=tuple(cfg["model"]["hidden_dims"]),
        embed_dim=int(cfg["model"]["embed_dim"]),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        max_epochs=200 if smoke else int(cfg["training"]["max_epochs"]),
        patience=40 if smoke else int(cfg["training"]["patience"]),
        device=str(cfg["training"]["device"]),
    )

    # 1. Perturbation magnitude ablation (tau_scale)
    tau_sweep = [0.15, 0.75, 1.50] if smoke else cfg["tau_scale_sweep"]
    tau_csv = raw_dir / "ablation_tau_scale.csv"
    tau_tasks = [
        {
            "n_samples": int(cfg["n_samples"]),
            "noise": float(noise),
            "n_labeled": n_labeled,
            "seed": int(seed),
            "base_k": base_k,
            "base_T": base_T,
            "tau_sweep": tau_sweep,
            "shuffle_bins": shuffle_bins,
            "lambda_grid": lambda_grid,
            "train_cfg": train_cfg_dict,
            "out_csv": str(tau_csv),
            "workers": workers,
        }
        for noise in noise_levels
        for seed in seeds
    ]
    tau_records: List[Dict[str, Any]] = []
    if workers > 1 and len(tau_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for recs in ex.map(_run_tau_block, tau_tasks):
                tau_records.extend(recs)
    else:
        for task in tau_tasks:
            tau_records.extend(_run_tau_block(task))
    save_records_csv(tau_records, tau_csv)
    print(f"[ablations] Saved tau_scale ablation ({len(tau_records)} runs) in {time.perf_counter() - t0:.1f}s")

    # 2. Number of perturbations T ablation
    torch.set_num_threads(4)
    T_sweep = [5, 20] if smoke else cfg["num_perturbations_sweep"]
    T_records: List[Dict[str, Any]] = []
    T_csv = raw_dir / "ablation_num_perturbations.csv"
    for seed in seeds:
        noise = 0.30
        split = generate_two_moons(n_samples=int(cfg["n_samples"]), noise=noise, n_labeled=n_labeled, seed=int(seed))
        base_g = build_knn_graph(split.X_train, k=base_k, mode="symmetric")
        for T_val in T_sweep:
            t_est0 = time.perf_counter()
            stab, tau_abs = estimate_edge_stability(
                split.X_train, base_g, num_perturbations=int(T_val), tau_scale=base_tau, seed=int(seed) + 50_000
            )
            est_time = time.perf_counter() - t_est0
            stab_g = build_stability_weighted_graph(
                base_g, stab, tau_abs=tau_abs, tau_scale=base_tau, num_perturbations=int(T_val)
            )
            t_cfg = TrainConfig(**train_cfg_dict)
            t_cfg.seed = int(seed)
            rec = run_method_with_tuning(
                experiment_id=f"abl_T{T_val}_n{noise:.2f}_s{seed}",
                method="stability_weighted",
                split=split,
                graph=stab_g,
                base_config=t_cfg,
                lambda_grid=lambda_grid,
                k=base_k,
                tau_scale=base_tau,
                num_perturbations=int(T_val),
                output_path=str(T_csv),
            )
            rec["stability_est_time_sec"] = float(est_time)
            T_records.append(rec)
    save_records_csv(T_records, T_csv)
    print(f"[ablations] Saved T ablation ({len(T_records)} runs) in {time.perf_counter() - t0:.1f}s")

    # 3. Neighborhood size k ablation (at noise=0.30 where cross-class edges are prominent)
    k_sweep = [5, 10, 30] if smoke else cfg["k_sweep"]
    k_csv = raw_dir / "ablation_k.csv"
    k_tasks = [
        {
            "n_samples": int(cfg["n_samples"]),
            "noise": 0.30,
            "n_labeled": n_labeled,
            "seed": int(seed),
            "k_sweep": k_sweep,
            "base_T": base_T,
            "base_tau": base_tau,
            "shuffle_bins": shuffle_bins,
            "lambda_grid": lambda_grid,
            "train_cfg": train_cfg_dict,
            "out_csv": str(k_csv),
            "workers": workers,
        }
        for seed in seeds
    ]
    k_records: List[Dict[str, Any]] = []
    if workers > 1 and len(k_tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for recs in ex.map(_run_k_block, k_tasks):
                k_records.extend(recs)
    else:
        for task in k_tasks:
            k_records.extend(_run_k_block(task))
    save_records_csv(k_records, k_csv)
    print(f"[ablations] Saved k ablation ({len(k_records)} runs) in {time.perf_counter() - t0:.1f}s")

    # 4. Failure analysis: excessive lambda (oversmoothing / representation collapse)
    torch.set_num_threads(4)
    lam_sweep = [0.0, 1.0, 25.0, 200.0] if smoke else cfg["lambda_failure_sweep"]
    lam_records: List[Dict[str, Any]] = []
    lam_csv = raw_dir / "failure_excessive_lambda.csv"
    for seed in seeds[:3]:
        noise = 0.30
        split = generate_two_moons(n_samples=int(cfg["n_samples"]), noise=noise, n_labeled=n_labeled, seed=int(seed))
        graphs = build_all_graphs(
            X_train=split.X_train, k=base_k, num_perturbations=base_T, tau_scale=base_tau, seed=int(seed)
        )
        for m_name in ("standard_laplacian", "mutual_knn", "stability_weighted"):
            for lam_v in lam_sweep:
                t_cfg = TrainConfig(**train_cfg_dict)
                t_cfg.seed = int(seed)
                t_cfg.lam = float(lam_v)
                res = train_and_evaluate(split=split, graph=graphs[m_name], config=t_cfg)
                rec = record_experiment_result(
                    experiment_id=f"fail_lam_{m_name}_lam{lam_v}_s{seed}",
                    method=m_name,
                    split=split,
                    graph=graphs[m_name],
                    config=t_cfg,
                    result=res,
                    k=base_k,
                    tau_scale=base_tau,
                    num_perturbations=base_T,
                    output_path=str(lam_csv),
                )
                lam_records.append(rec)
    save_records_csv(lam_records, lam_csv)
    print(f"[ablations] Saved excessive-lambda failure study ({len(lam_records)} runs) in {time.perf_counter() - t0:.1f}s")


def run_snapshots(config_path: Path, raw_dir: Path, smoke: bool = False) -> None:
    """Save trained decision grids & embeddings for representative Two Moons visualization."""
    torch.set_num_threads(4)
    cfg = _load_yaml(config_path)
    noise = 0.30
    n_labeled = 20
    seed = 0
    k = int(cfg["k"])
    T = 10 if smoke else int(cfg["num_perturbations"])
    tau_scale = float(cfg["tau_scale"])
    lambda_grid = [0.1, 1.0, 10.0] if smoke else cfg["lambda_grid"]

    split = generate_two_moons(n_samples=2000, noise=noise, n_labeled=n_labeled, seed=seed)
    graphs = build_all_graphs(split.X_train, k=k, num_perturbations=T, tau_scale=tau_scale, seed=seed)

    x_min, x_max = split.X_train[:, 0].min() - 0.5, split.X_train[:, 0].max() + 0.5
    y_min, y_max = split.X_train[:, 1].min() - 0.5, split.X_train[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 180), np.linspace(y_min, y_max, 180))
    grid_pts = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float32)

    snap_data: Dict[str, Any] = {
        "xx": xx,
        "yy": yy,
        "X_train": split.X_train,
        "y_train": split.y_train,
        "labeled_idx": split.labeled_idx,
        "X_test": split.X_test,
        "y_test": split.y_test,
    }
    meta: Dict[str, Any] = {"noise": noise, "n_labeled": n_labeled, "seed": seed, "methods": {}}

    for method in ("supervised", "standard_laplacian", "mutual_knn", "stability_weighted"):
        t_cfg = TrainConfig(
            hidden_dims=tuple(cfg["model"]["hidden_dims"]),
            embed_dim=int(cfg["model"]["embed_dim"]),
            lr=float(cfg["training"]["lr"]),
            max_epochs=200 if smoke else int(cfg["training"]["max_epochs"]),
            patience=40 if smoke else int(cfg["training"]["patience"]),
            seed=seed,
        )
        if method == "supervised":
            t_cfg.lam = 0.0
            res = train_and_evaluate(split, None, t_cfg, return_state=True)
            best_lam = 0.0
        else:
            best_lam, res, _ = tune_lambda_on_validation(
                split, graphs[method], t_cfg, lambda_grid, return_state=True
            )

        model = SemiSupervisedMLP(2, 2, t_cfg.hidden_dims, t_cfg.embed_dim)
        assert res.model_state is not None
        model.load_state_dict(res.model_state)
        model.eval()
        with torch.no_grad():
            g_logits, _ = model(torch.tensor(grid_pts))
            probs = torch.softmax(g_logits, dim=-1)[:, 1].numpy().reshape(xx.shape)
            _, Z_test = model(torch.tensor(split.X_test))
            Z_test_np = Z_test.numpy()

        snap_data[f"probs_{method}"] = probs
        snap_data[f"Z_test_{method}"] = Z_test_np
        meta["methods"][method] = {
            "best_lam": float(best_lam),
            "val_acc": float(res.val_acc),
            "test_acc": float(res.test_acc),
            "effective_rank_test": float(res.rep_metrics_test["effective_rank"]),
            "fisher_sep_test": float(res.rep_metrics_test["fisher_class_separation"]),
        }

    np.savez_compressed(raw_dir / "decision_boundary_snapshot.npz", **snap_data)
    save_json(meta, raw_dir / "decision_boundary_snapshot.json")
    print("[snapshots] Saved decision boundary & embedding snapshot.")


def run_fashion_mnist(config_path: Path, raw_dir: Path, smoke: bool = False, workers: int = 4) -> None:
    """Phase 8: Secondary real-world evaluation on Fashion-MNIST PCA-40."""
    t0 = time.perf_counter()
    cfg = _load_yaml(config_path)
    n_train = 2000 if smoke else int(cfg["n_train"])
    n_val = 500 if smoke else int(cfg["n_val"])
    n_test = 500 if smoke else int(cfg["n_test"])
    pca_dim = int(cfg["pca_dim"])
    label_budgets = [100] if smoke else cfg["label_budgets"]
    noise_levels = [0.0] if smoke else cfg["feature_noise_levels"]
    seeds = [0] if smoke else cfg["seeds"]
    k = int(cfg["k"])
    T = 5 if smoke else int(cfg["num_perturbations"])
    tau_scale = float(cfg["tau_scale"])
    shuffle_bins = int(cfg["shuffle_bins"])
    lambda_grid = [0.1, 1.0] if smoke else cfg["lambda_grid"]

    train_cfg_dict = dict(
        hidden_dims=tuple(cfg["model"]["hidden_dims"]),
        embed_dim=int(cfg["model"]["embed_dim"]),
        lr=float(cfg["training"]["lr"]),
        weight_decay=float(cfg["training"]["weight_decay"]),
        max_epochs=120 if smoke else int(cfg["training"]["max_epochs"]),
        patience=30 if smoke else int(cfg["training"]["patience"]),
        device=str(cfg["training"]["device"]),
    )

    # Pre-warm cache in main process so worker processes do not race on download.
    _ = load_fashion_mnist(
        n_train=n_train,
        n_val=n_val,
        n_test=n_test,
        n_labeled=int(label_budgets[0]),
        pca_dim=pca_dim,
        feature_noise=0.0,
        seed=int(seeds[0]),
    )

    out_csv = raw_dir / "fashion_mnist_results.csv"
    diag_csv = raw_dir / "fashion_mnist_diagnostics.csv"
    tasks = [
        {
            "n_train": n_train,
            "n_val": n_val,
            "n_test": n_test,
            "pca_dim": pca_dim,
            "f_noise": float(f_noise),
            "n_labeled": int(n_labeled),
            "seed": int(seed),
            "k": k,
            "T": T,
            "tau_scale": tau_scale,
            "shuffle_bins": shuffle_bins,
            "lambda_grid": lambda_grid,
            "train_cfg": train_cfg_dict,
            "out_csv": str(out_csv),
            "workers": workers,
        }
        for f_noise in noise_levels
        for n_labeled in label_budgets
        for seed in seeds
    ]

    records: List[Dict[str, Any]] = []
    diag_rows: List[Dict[str, Any]] = []
    if workers > 1 and len(tasks) > 1:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for idx, (recs, diags) in enumerate(ex.map(_run_fmnist_block, tasks), start=1):
                records.extend(recs)
                diag_rows.extend(diags)
                print(f"[fashion_mnist] Finished {idx}/{len(tasks)} splits ({time.perf_counter() - t0:.1f}s)")
    else:
        for idx, task in enumerate(tasks, start=1):
            recs, diags = _run_fmnist_block(task)
            records.extend(recs)
            diag_rows.extend(diags)
            print(f"[fashion_mnist] Finished {idx}/{len(tasks)} splits ({time.perf_counter() - t0:.1f}s)")

    save_records_csv(records, out_csv)
    all_keys: List[str] = []
    for r in diag_rows:
        for kc in r.keys():
            if kc not in all_keys:
                all_keys.append(kc)
    save_records_csv([{kc: r.get(kc, "") for kc in all_keys} for r in diag_rows], diag_csv)
    print(f"[fashion_mnist] Saved {len(records)} runs to {out_csv} in {time.perf_counter() - t0:.1f}s")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run SWGLR experiment stages.")
    p.add_argument(
        "--stage",
        choices=["pilot", "diagnostics", "main", "ablations", "snapshots", "fashion_mnist", "all"],
        required=True,
    )
    p.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    p.add_argument("--main-config", type=Path, default=Path("configs/two_moons_main.yaml"))
    p.add_argument("--ablation-config", type=Path, default=Path("configs/two_moons_ablations.yaml"))
    p.add_argument("--fmnist-config", type=Path, default=Path("configs/fashion_mnist.yaml"))
    p.add_argument("--workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--smoke-test", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)

    if args.stage in ("pilot", "all"):
        run_pilot(args.raw_dir, smoke=args.smoke_test)
    if args.stage in ("diagnostics", "all"):
        run_diagnostics(args.raw_dir, smoke=args.smoke_test)
    if args.stage in ("main", "all"):
        run_main_two_moons(args.main_config, args.raw_dir, smoke=args.smoke_test, workers=args.workers)
    if args.stage in ("ablations", "all"):
        run_ablations(args.ablation_config, args.raw_dir, smoke=args.smoke_test, workers=args.workers)
    if args.stage in ("snapshots", "all"):
        run_snapshots(args.main_config, args.raw_dir, smoke=args.smoke_test)
    if args.stage in ("fashion_mnist", "all"):
        run_fashion_mnist(args.fmnist_config, args.raw_dir, smoke=args.smoke_test, workers=args.workers)


if __name__ == "__main__":
    main()
