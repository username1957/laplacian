#!/usr/bin/env python3
"""Generate all publication-quality scientific figures from saved experiment outputs."""

from __future__ import annotations

import argparse
import csv
import json
import os
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

os.environ.setdefault("MPLCONFIGDIR", "/tmp/matplotlib-cache")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.collections import LineCollection
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch
import numpy as np

from swglr.data import generate_two_moons
from swglr.graphs import build_knn_graph, compute_knn_neighbors, _extract_undirected_edges_from_knn

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 9.5,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.2,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "figure.dpi": 150,
        "savefig.dpi": 300,
    }
)

PALETTE = {
    "supervised": "#4D4D4D",
    "standard_laplacian": "#0072B2",
    "mutual_knn": "#009E73",
    "stability_weighted": "#D55E00",
    "shuffled_stability": "#CC79A7",
}

LABELS = {
    "supervised": "Supervised MLP",
    "standard_laplacian": "Standard k-NN Laplacian",
    "mutual_knn": "Mutual k-NN Laplacian",
    "stability_weighted": "Stability-Weighted (Ours)",
    "shuffled_stability": "Shuffled Stability Control",
}

MARKERS = {
    "supervised": "s",
    "standard_laplacian": "o",
    "mutual_knn": "^",
    "stability_weighted": "D",
    "shuffled_stability": "v",
}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _save_fig(fig: plt.Figure, out_base: Path) -> None:
    out_base.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_base.with_suffix(".pdf"), bbox_inches="tight")
    fig.savefig(out_base.with_suffix(".png"), bbox_inches="tight", dpi=300)
    plt.close(fig)


def make_fig1_schematic(figures_dir: Path) -> None:
    """Figure 1: Complete pipeline schematic showing input-space graph construction vs embedding loss."""
    fig, ax = plt.subplots(figsize=(11.8, 5.7))
    ax.set_xlim(0, 11.8)
    ax.set_ylim(0, 5.7)
    ax.axis("off")

    # Background shaded panels distinguishing input-space precomputation from neural training
    top_bg = FancyBboxPatch(
        (0.15, 3.05), 11.50, 2.22,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor="#F2F6FA", edgecolor="#9AB3C9", linewidth=1.1, linestyle="--", zorder=0,
    )
    bot_bg = FancyBboxPatch(
        (0.15, 0.15), 11.50, 2.38,
        boxstyle="round,pad=0.06,rounding_size=0.12",
        facecolor="#FDF6F0", edgecolor="#D8A788", linewidth=1.1, linestyle="--", zorder=0,
    )
    ax.add_patch(top_bg)
    ax.add_patch(bot_bg)

    ax.text(
        0.32, 5.10,
        "PRECOMPUTED IN INPUT FEATURE SPACE (Training Set Only; Fixed Before Training)",
        fontsize=8.3, fontweight="bold", color="#204A6E", va="center",
    )
    ax.text(
        0.32, 2.36,
        "INDUCTIVE NEURAL TRAINING PIPELINE (Graph Regularization Applied to Learned Embeddings Z)",
        fontsize=8.3, fontweight="bold", color="#8A3B08", va="center",
    )

    def draw_box(x: float, y: float, w: float, h: float, title: str, subtitle: str, fc: str, ec: str, title_color: str = "#111111", title_y: float = 0.72, sub_y: float = 0.30) -> None:
        box = FancyBboxPatch(
            (x, y), w, h,
            boxstyle="round,pad=0.04,rounding_size=0.09",
            facecolor=fc, edgecolor=ec, linewidth=1.35, zorder=2,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h * title_y, title, ha="center", va="center", fontsize=8.4, fontweight="bold", color=title_color, zorder=3)
        ax.text(x + w / 2, y + h * sub_y, subtitle, ha="center", va="center", fontsize=7.4, color="#333333", zorder=3)

    def arrow(x1: float, y1: float, x2: float, y2: float, color: str = "#333333", rad: float = 0.0, lw: float = 1.35, ls: str = "-") -> None:
        arr = FancyArrowPatch(
            (x1, y1), (x2, y2),
            connectionstyle=f"arc3,rad={rad}",
            arrowstyle="-|>,head_length=5.5,head_width=3.2",
            color=color, linewidth=lw, linestyle=ls, zorder=4,
        )
        ax.add_patch(arr)

    # Top row boxes (1-6)
    draw_box(0.32, 3.55, 1.62, 1.08, "1. Input Dataset", "$X = \\{x_1,\\dots,x_N\\}$\n$x_i \\in \\mathbb{R}^p$ (train only)", "#FFFFFF", "#3B6E9C")
    draw_box(2.30, 4.18, 2.02, 0.74, "2. Original k-NN Graph", "OR-sym. $G=(V,E,W)$\n$W_{ij}=\\exp(-\\|x_i-x_j\\|^2/2h^2)$", "#E8F1FA", "#2B5B84", title_y=0.74, sub_y=0.30)
    draw_box(2.30, 3.22, 2.02, 0.78, "3. Input Perturbations", "$X^{(t)} = X + \\epsilon^{(t)}$\n$\\epsilon^{(t)} \\sim \\mathcal{N}(0, \\tau^2 I),\\; t=1..T$", "#E8F1FA", "#2B5B84", title_y=0.74, sub_y=0.30)
    draw_box(4.68, 3.22, 1.98, 0.78, "4. Perturbed Graphs", "Rebuild OR-sym. $k$-NN\nedge sets $E^{(1)},\\dots,E^{(T)}$", "#E8F1FA", "#2B5B84", title_y=0.74, sub_y=0.30)
    draw_box(7.02, 3.55, 2.04, 1.08, "5. Edge Stability", "$s_{ij}=\\frac{1}{T}\\sum_t \\mathbf{1}[(i,j)\\in E^{(t)}]$\nfor $(i,j)\\in E$, $s_{ij}\\in[0,1]$", "#DCEAF7", "#1F4E78", title_y=0.74, sub_y=0.31)
    draw_box(9.42, 3.55, 2.04, 1.08, "6. Weighted Graph", "$\\widetilde{W}_{ij}=W_{ij}s_{ij} \\to \\widehat{W}_{ij}$\nNormalized $\\widehat{L}=\\widehat{D}-\\widehat{W}$", "#D0E4F5", "#163A59", "#0F2B44", title_y=0.74, sub_y=0.31)

    # Arrows in top pipeline
    arrow(1.94, 4.26, 2.28, 4.52, "#2B5B84")
    arrow(1.94, 3.84, 2.28, 3.60, "#2B5B84")
    arrow(4.32, 3.61, 4.66, 3.61, "#2B5B84")
    arrow(6.66, 3.66, 7.00, 3.92, "#2B5B84")
    arrow(4.32, 4.50, 7.00, 4.24, "#2B5B84", rad=-0.06)
    arrow(4.32, 4.66, 9.40, 4.44, "#5A7D9A", rad=-0.09, ls="--", lw=1.0)
    arrow(9.06, 4.09, 9.40, 4.09, "#1F4E78")

    # Bottom row boxes (7-11)
    draw_box(0.32, 0.72, 1.62, 1.12, "7. MLP Encoder", "$f_\\theta(x_i)$\n$p \\to 64 \\to 64 \\to 16$", "#FFFFFF", "#B85C19")
    draw_box(2.30, 0.72, 1.72, 1.12, "8. Embeddings", "$Z = \\{z_i\\}_{i=1}^N$\n$z_i \\in \\mathbb{R}^{16}$", "#FFF1E5", "#B85C19")
    draw_box(4.38, 1.32, 1.78, 0.78, "9. Classifier Head", "$\\hat{y}_i = g_\\phi(z_i)$\nLinear $16 \\to C$", "#FFF1E5", "#B85C19", title_y=0.74, sub_y=0.30)
    draw_box(6.54, 1.30, 2.26, 0.84, "10a. Supervised Loss", "$\\mathcal{L}_{\\mathrm{sup}}=\\frac{1}{|\\mathcal{S}_L|}\\sum_{i\\in\\mathcal{S}_L}\\mathrm{CE}(\\hat{y}_i,y_i)$\n(labeled subset $\\mathcal{S}_L$ only)", "#FCE4D2", "#A3480F", title_y=0.80, sub_y=0.32)
    draw_box(6.54, 0.28, 2.26, 0.84, "10b. Geometric Loss", "$\\mathcal{L}_{\\mathrm{stable}}=\\frac{\\sum_{(i,j)\\in E}\\widehat{W}_{ij}\\|z_i-z_j\\|_2^2}{\\sum_{(i,j)\\in E}\\widehat{W}_{ij}}$", "#FCE4D2", "#A3480F", title_y=0.80, sub_y=0.34)
    draw_box(9.42, 0.72, 2.04, 1.12, "11. Total Objective", "$\\mathcal{L}_{\\mathrm{total}} = \\mathcal{L}_{\\mathrm{sup}} + \\lambda\\,\\mathcal{L}_{\\mathrm{stable}}$\nUpdate $(\\theta, \\phi)$ via Adam", "#F7D3B7", "#8A3B08", "#5E2604", title_y=0.74, sub_y=0.31)

    # Arrows connecting input dataset -> MLP, and fixed W_hat -> L_stable (routed cleanly through gap)
    arrow(1.13, 3.53, 1.13, 1.86, "#444444", lw=1.45)
    ax.text(1.24, 2.78, "Training features $X$", fontsize=7.4, color="#333333", va="center")

    # Orthogonal clean routing from Box 6 bottom -> corridor at y=2.76 -> down right of Box 10a/10b? Even cleaner: route right of Box 6? No, route down from Box 6 left-bottom to gap, then down into Box 10b right-top?
    # Let's route Box 6 bottom (x=10.44, y=3.55) -> (10.44, 2.78) -> (9.08, 2.78) -> (9.08, 0.70) -> (8.82, 0.70)
    path_x = [10.44, 10.44, 9.10, 9.10]
    path_y = [3.53, 2.76, 2.76, 0.52]
    ax.plot(path_x, path_y, color="#163A59", linewidth=1.6, zorder=4)
    arrow(9.10, 0.52, 8.81, 0.52, "#163A59", lw=1.6)
    ax.text(
        9.77, 2.84,
        "Fixed weights $\\widehat{W}$ (no grad through graph)",
        fontsize=7.3, fontweight="bold", color="#163A59", ha="center", va="bottom",
    )

    # Arrows in bottom pipeline
    arrow(1.94, 1.28, 2.28, 1.28, "#A3480F")
    arrow(4.02, 1.48, 4.36, 1.66, "#A3480F")
    arrow(4.02, 1.02, 6.52, 0.70, "#A3480F", rad=0.08)
    arrow(6.16, 1.71, 6.52, 1.71, "#A3480F")
    arrow(8.80, 1.70, 9.40, 1.44, "#8A3B08")
    arrow(8.80, 0.86, 9.40, 1.12, "#8A3B08")

    ax.text(
        5.90, 5.52,
        "Stability-Weighted Graph Laplacian Regularization (SWGLR) Pipeline",
        ha="center", va="center", fontsize=11.6, fontweight="bold", color="#111111",
    )

    _save_fig(fig, figures_dir / "fig1_schematic")
    print("[figures] Generated fig1_schematic")


def make_fig2_graph_structure(raw_dir: Path, figures_dir: Path) -> None:
    """Figure 2: Original vs stability-weighted graph structure on Two Moons (sigma_obs=0.30)."""
    snap_path = raw_dir / "edge_snapshot_n0.30_s0.npz"
    if not snap_path.exists():
        print(f"[figures] Skipping fig2: {snap_path} not found.")
        return

    d = np.load(snap_path)
    X = d["X_train"]
    y = d["y_train"]
    edges = d["edge_index"]
    w_orig = d["orig_weights"]
    w_stab = d["stab_weights"]
    stab = d["stability"]
    is_cross = d["is_cross"].astype(bool)

    u, v = edges[0], edges[1]
    segs = np.stack([X[u], X[v]], axis=1)

    r_orig = float(np.sum(w_orig[is_cross]) / np.sum(w_orig) * 100.0)
    r_stab = float(np.sum(w_stab[is_cross]) / np.sum(w_stab) * 100.0)

    fig, axes = plt.subplots(1, 3, figsize=(12.0, 3.6), sharex=True, sharey=True)

    # Panel A: Original graph
    ax = axes[0]
    lc_in = LineCollection(segs[~is_cross], colors="#4E79A7", linewidths=0.35 * (w_orig[~is_cross] / np.max(w_orig)), alpha=0.22, zorder=1)
    lc_cr = LineCollection(segs[is_cross], colors="#E15759", linewidths=0.95 * (w_orig[is_cross] / np.max(w_orig)), alpha=0.58, zorder=2)
    ax.add_collection(lc_in)
    ax.add_collection(lc_cr)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=7, c="#1F77B4", alpha=0.85, edgecolors="none", zorder=3, label="Class 0")
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=7, c="#FF7F0E", alpha=0.85, edgecolors="none", zorder=3, label="Class 1")
    ax.set_title(f"(a) Original $k$-NN Graph\n($R_{{\\mathrm{{cross}}}} = {r_orig:.2f}\\%$)")
    ax.set_xlabel("$x_1$")
    ax.set_ylabel("$x_2$")
    ax.legend(loc="lower left", frameon=True, markerscale=1.4)

    # Panel B: Stability-weighted graph
    ax = axes[1]
    w_s_norm = w_stab / np.max(w_stab)
    lc_in2 = LineCollection(segs[~is_cross], colors="#4E79A7", linewidths=0.55 * w_s_norm[~is_cross], alpha=0.25, zorder=1)
    lc_cr2 = LineCollection(segs[is_cross], colors="#E15759", linewidths=1.15 * w_s_norm[is_cross], alpha=0.58, zorder=2)
    ax.add_collection(lc_in2)
    ax.add_collection(lc_cr2)
    ax.scatter(X[y == 0, 0], X[y == 0, 1], s=7, c="#1F77B4", alpha=0.85, edgecolors="none", zorder=3)
    ax.scatter(X[y == 1, 0], X[y == 1, 1], s=7, c="#FF7F0E", alpha=0.85, edgecolors="none", zorder=3)
    ax.set_title(f"(b) Stability-Weighted Graph\n($R_{{\\mathrm{{cross}}}} = {r_stab:.2f}\\%$, $\\tau=0.75\\,d_{{\\mathrm{{med}},k}}$)")
    ax.set_xlabel("$x_1$")

    # Panel C: Spatial map of edge stability s_ij
    ax = axes[2]
    mid = 0.5 * (X[u] + X[v])
    sc = ax.scatter(mid[:, 0], mid[:, 1], c=stab, cmap="viridis", s=5, alpha=0.65, vmin=0.0, vmax=1.0, edgecolors="none")
    cb = fig.colorbar(sc, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label("Edge Stability $s_{ij}$")
    ax.set_title("(c) Spatial Distribution of $s_{ij}$\n(Lower stability in dense overlap zone)")
    ax.set_xlabel("$x_1$")

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig2_graph_structure")
    print("[figures] Generated fig2_graph_structure")


def make_fig3_edge_stability(raw_dir: Path, figures_dir: Path) -> None:
    """Figure 3: Edge-stability distributions, R_cross vs noise, and ROC-AUC mechanism."""
    diag_path = raw_dir / "edge_stability_diagnostics.csv"
    snap_path = raw_dir / "edge_snapshot_n0.30_s0.npz"
    if not diag_path.exists() or not snap_path.exists():
        print("[figures] Skipping fig3: missing diagnostic files.")
        return

    snap = np.load(snap_path)
    stab = snap["stability"]
    is_cross = snap["is_cross"].astype(bool)

    rows = _read_csv(diag_path)
    noises = sorted(set(float(r["noise"]) for r in rows))

    fig, axes = plt.subplots(1, 3, figsize=(12.2, 3.65))

    # Panel A: Within-class vs Cross-class stability distribution at sigma_obs = 0.30
    ax = axes[0]
    bins = np.linspace(-0.025, 1.025, 22)
    ax.hist(stab[~is_cross], bins=bins, density=True, alpha=0.62, color="#0072B2", edgecolor="white", label=f"Within-class (mean={np.mean(stab[~is_cross]):.3f})")
    ax.hist(stab[is_cross], bins=bins, density=True, alpha=0.62, color="#D55E00", edgecolor="white", label=f"Cross-class (mean={np.mean(stab[is_cross]):.3f})")
    ax.axvline(np.mean(stab[~is_cross]), color="#004C78", linestyle="--", linewidth=1.4)
    ax.axvline(np.mean(stab[is_cross]), color="#993F00", linestyle="--", linewidth=1.4)
    ax.set_xlabel("Edge Stability $s_{ij}$")
    ax.set_ylabel("Density")
    ax.set_title("(a) Stability Distribution ($\\sigma_{\\mathrm{obs}}=0.30$)")
    ax.legend(frameon=True, loc="upper right")

    # Panel B: Weighted cross-class fraction R_cross vs noise
    ax = axes[1]
    for m in ("standard_laplacian", "mutual_knn", "shuffled_stability", "stability_weighted"):
        means, stds = [], []
        for n_val in noises:
            rs = [
                float(r["weighted_cross_class_frac"]) * 100.0
                for r in rows
                if r["method"] == m
                and abs(float(r["noise"]) - n_val) < 1e-6
                and (m in ("standard_laplacian", "mutual_knn") or abs(float(r["tau_scale"]) - 0.75) < 1e-6)
            ]
            means.append(np.mean(rs))
            stds.append(np.std(rs, ddof=1) if len(rs) > 1 else 0.0)
        ax.errorbar(
            noises, means, yerr=stds,
            label=LABELS[m], color=PALETTE[m], marker=MARKERS[m],
            linewidth=1.7, markersize=5.2, capsize=2.5,
        )
    ax.set_xlabel("Observation Noise $\\sigma_{\\mathrm{obs}}$")
    ax.set_ylabel("Weighted Cross-Class Fraction $R_{\\mathrm{cross}}$ (%)")
    ax.set_title("(b) Cross-Class Weight vs. Noise")
    ax.legend(frameon=True, loc="upper left")
    ax.grid(alpha=0.25, linestyle=":")

    # Panel C: ROC-AUC comparison (stability vs -distance vs combined) across noise >= 0.10
    ax = axes[2]
    noises_nz = [n for n in noises if n >= 0.10]
    for col, lbl, colr, mk in (
        ("roc_auc_stability", "Stability $s_{ij}$ alone", "#D55E00", "D"),
        ("roc_auc_neg_distance", "Negative distance $-d_{ij}$", "#0072B2", "o"),
        ("roc_auc_dist_plus_stability", "Combined ($d_{ij} + s_{ij}$)", "#009E73", "^"),
    ):
        means, stds = [], []
        for n_val in noises_nz:
            rs = [
                float(r[col])
                for r in rows
                if r["method"] == "stability_weighted"
                and abs(float(r["noise"]) - n_val) < 1e-6
                and abs(float(r["tau_scale"]) - 0.75) < 1e-6
                and r.get(col, "") not in ("", "nan")
            ]
            means.append(np.mean(rs))
            stds.append(np.std(rs, ddof=1) if len(rs) > 1 else 0.0)
        ax.errorbar(noises_nz, means, yerr=stds, label=lbl, color=colr, marker=mk, linewidth=1.7, markersize=5.2, capsize=2.5)
    ax.axhline(0.5, color="#666666", linestyle="--", linewidth=1.0, label="Chance (0.50)")
    ax.set_xlabel("Observation Noise $\\sigma_{\\mathrm{obs}}$")
    ax.set_ylabel("ROC-AUC (Within- vs. Cross-Class)")
    ax.set_title("(c) Edge Discrimination Beyond Distance")
    ax.set_ylim(0.28, 1.02)
    ax.legend(frameon=True, loc="upper right", fontsize=7.6)
    ax.grid(alpha=0.25, linestyle=":")

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig3_edge_stability")
    print("[figures] Generated fig3_edge_stability")


def make_fig4_accuracy_vs_noise(raw_dir: Path, figures_dir: Path) -> None:
    """Figure 4: Held-out test accuracy vs observation noise across label budgets."""
    csv_path = raw_dir / "two_moons_main.csv"
    if not csv_path.exists():
        print(f"[figures] Skipping fig4: {csv_path} not found.")
        return

    rows = _read_csv(csv_path)
    noises = sorted(set(float(r["noise"]) for r in rows))
    budgets = sorted(set(int(r["n_labeled"]) for r in rows))

    fig, axes = plt.subplots(1, len(budgets), figsize=(4.1 * len(budgets), 3.7), sharey=True)
    if len(budgets) == 1:
        axes = [axes]

    for idx, n_lab in enumerate(budgets):
        ax = axes[idx]
        for m in ("supervised", "standard_laplacian", "mutual_knn", "shuffled_stability", "stability_weighted"):
            means, stds = [], []
            for n_val in noises:
                vals = [
                    float(r["test_acc"])
                    for r in rows
                    if r["method"] == m and int(r["n_labeled"]) == n_lab and abs(float(r["noise"]) - n_val) < 1e-6
                ]
                means.append(np.mean(vals))
                stds.append(np.std(vals, ddof=1) if len(vals) > 1 else 0.0)
            lw = 2.1 if m == "stability_weighted" else 1.5
            ls = "--" if m == "shuffled_stability" else "-"
            ax.errorbar(
                noises, means, yerr=stds,
                label=LABELS[m], color=PALETTE[m], marker=MARKERS[m],
                linewidth=lw, linestyle=ls, markersize=5.2, capsize=2.5,
            )
        ax.set_title(f"$n_L = {n_lab}$ labeled points")
        ax.set_xlabel("Observation Noise $\\sigma_{\\mathrm{obs}}$")
        if idx == 0:
            ax.set_ylabel("Held-Out Test Accuracy (%)")
        ax.grid(alpha=0.25, linestyle=":")
        ax.set_xticks(noises)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=5, frameon=True)
    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig4_accuracy_vs_noise")
    print("[figures] Generated fig4_accuracy_vs_noise")


def make_fig5_ablations(raw_dir: Path, figures_dir: Path) -> None:
    """Figure 5: Perturbation scale tau ablation, k ablation, and excessive-lambda failure mode."""
    tau_path = raw_dir / "ablation_tau_scale.csv"
    k_path = raw_dir / "ablation_k.csv"
    lam_path = raw_dir / "failure_excessive_lambda.csv"
    if not (tau_path.exists() and k_path.exists() and lam_path.exists()):
        print("[figures] Skipping fig5: ablation CSVs not found.")
        return

    tau_rows = _read_csv(tau_path)
    k_rows = _read_csv(k_path)
    lam_rows = _read_csv(lam_path)

    fig, axes = plt.subplots(1, 3, figsize=(12.4, 3.7))

    # Panel A: Perturbation scale ablation at sigma_obs = 0.30 (paired delta vs Standard + R_cross)
    ax = axes[0]
    target_noise = 0.30 if any(abs(float(r["noise"]) - 0.30) < 1e-6 for r in tau_rows) else float(tau_rows[0]["noise"])
    taus = sorted(set(float(r["tau_scale"]) for r in tau_rows if r["method"] == "stability_weighted" and abs(float(r["noise"]) - target_noise) < 1e-6))

    std_by_seed = {
        int(r["seed"]): float(r["test_acc"])
        for r in tau_rows
        if r["method"] == "standard_laplacian" and abs(float(r["noise"]) - target_noise) < 1e-6
    }
    ax.axhline(0.0, color=PALETTE["standard_laplacian"], linestyle=":", linewidth=1.4, label="Standard Lap. (0 pp)")

    for m in ("stability_weighted", "shuffled_stability"):
        d_means, d_stds = [], []
        for ts in taus:
            diffs = [
                float(r["test_acc"]) - std_by_seed[int(r["seed"])]
                for r in tau_rows
                if r["method"] == m
                and abs(float(r["noise"]) - target_noise) < 1e-6
                and abs(float(r["tau_scale"]) - ts) < 1e-6
                and int(r["seed"]) in std_by_seed
            ]
            d_means.append(np.mean(diffs))
            d_stds.append(np.std(diffs, ddof=1) if len(diffs) > 1 else 0.0)
        ax.errorbar(taus, d_means, yerr=d_stds, label=LABELS[m], color=PALETTE[m], marker=MARKERS[m], linewidth=1.7, capsize=2.5)

    ax_rc = ax.twinx()
    ax_rc.spines["top"].set_visible(False)
    rc_means = [
        np.mean([
            float(r["weighted_cross_class_frac"]) * 100.0
            for r in tau_rows
            if r["method"] == "stability_weighted"
            and abs(float(r["noise"]) - target_noise) < 1e-6
            and abs(float(r["tau_scale"]) - ts) < 1e-6
        ])
        for ts in taus
    ]
    ax_rc.plot(taus, rc_means, color="#333333", linestyle="--", marker="x", linewidth=1.35, label="$R_{\\mathrm{cross}}$ (%)")
    ax_rc.set_ylabel("$R_{\\mathrm{cross}}$ (%)", color="#333333")
    ax.set_xlabel("Relative Perturbation Scale $\\tau / d_{\\mathrm{med},k}$")
    ax.set_ylabel("Paired $\\Delta$ Acc. vs. Standard (pp)")
    ax.set_ylim(-1.6, 1.6)
    ax.set_title(f"(a) Perturbation Scale ($\\sigma_{{\\mathrm{{obs}}}}={target_noise:.2f}$)")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_rc.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, loc="lower left", fontsize=7.2)
    ax.grid(alpha=0.25, linestyle=":")

    # Panel B: Neighborhood size k ablation (paired delta vs Standard)
    ax = axes[1]
    ks = sorted(set(int(r["k"]) for r in k_rows))
    std_k_seed = {(int(r["k"]), int(r["seed"])): float(r["test_acc"]) for r in k_rows if r["method"] == "standard_laplacian"}
    ax.axhline(0.0, color=PALETTE["standard_laplacian"], linestyle=":", linewidth=1.4, label="Standard Lap. (0 pp)")
    for m in ("mutual_knn", "shuffled_stability", "stability_weighted"):
        d_means, d_stds = [], []
        for kv in ks:
            diffs = [
                float(r["test_acc"]) - std_k_seed[(kv, int(r["seed"]))]
                for r in k_rows
                if r["method"] == m and int(r["k"]) == kv and (kv, int(r["seed"])) in std_k_seed
            ]
            d_means.append(np.mean(diffs))
            d_stds.append(np.std(diffs, ddof=1) if len(diffs) > 1 else 0.0)
        ax.errorbar(ks, d_means, yerr=d_stds, label=LABELS[m], color=PALETTE[m], marker=MARKERS[m], linewidth=1.6, capsize=2.5)
    ax.set_xlabel("Neighborhood Size $k$")
    ax.set_ylabel("Paired $\\Delta$ Acc. vs. Standard (pp)")
    ax.set_ylim(-1.6, 1.6)
    ax.set_title("(b) Neighborhood Size $k$ ($\\sigma_{\\mathrm{obs}}=0.30$)")
    ax.set_xticks(ks)
    ax.legend(frameon=True, loc="lower left", fontsize=7.4)
    ax.grid(alpha=0.25, linestyle=":")

    # Panel C: Excessive regularization failure analysis (accuracy + embedding variance)
    ax = axes[2]
    lams = sorted(set(float(r["lam"]) for r in lam_rows))
    ax2 = ax.twinx()
    ax2.spines["top"].set_visible(False)
    for m in ("standard_laplacian", "mutual_knn", "stability_weighted"):
        means, vars_m = [], []
        for lv in lams:
            rs = [r for r in lam_rows if r["method"] == m and abs(float(r["lam"]) - lv) < 1e-9]
            means.append(np.mean([float(x["test_acc"]) for x in rs]))
            vars_m.append(np.mean([float(x["embedding_mean_var_train"]) for x in rs]))
        x_pos = np.arange(len(lams))
        ax.plot(x_pos, means, label=LABELS[m], color=PALETTE[m], marker=MARKERS[m], linewidth=1.7)
        if m == "stability_weighted":
            ax2.plot(x_pos, vars_m, color="#555555", linestyle="--", marker="x", linewidth=1.3, label="Embed. Var (Stab.)")
    ax.set_xticks(np.arange(len(lams)))
    ax.set_xticklabels([f"{l:g}" for l in lams], rotation=30)
    ax.set_xlabel("Regularization Strength $\\lambda$")
    ax.set_ylabel("Held-Out Test Accuracy (%)")
    ax2.set_ylabel("Mean Embedding Variance", color="#555555")
    ax.set_title("(c) Oversmoothing Under Extreme $\\lambda$")
    ax.grid(alpha=0.25, linestyle=":")
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, frameon=True, loc="lower left", fontsize=7.5)

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig5_ablations")
    print("[figures] Generated fig5_ablations")


def make_fig6_decision_boundaries(raw_dir: Path, figures_dir: Path) -> None:
    """Figure 6: Decision boundaries on held-out Two Moons test data (sigma_obs=0.30, n_L=20)."""
    npz_path = raw_dir / "decision_boundary_snapshot.npz"
    meta_path = raw_dir / "decision_boundary_snapshot.json"
    if not (npz_path.exists() and meta_path.exists()):
        print("[figures] Skipping fig6: snapshot files not found.")
        return

    d = np.load(npz_path)
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    xx, yy = d["xx"], d["yy"]
    X_train, y_train, lab_idx = d["X_train"], d["y_train"], d["labeled_idx"]
    X_test, y_test = d["X_test"], d["y_test"]

    methods = ["supervised", "standard_laplacian", "mutual_knn", "stability_weighted"]
    fig, axes = plt.subplots(1, 4, figsize=(13.2, 3.3), sharex=True, sharey=True)

    for idx, m in enumerate(methods):
        ax = axes[idx]
        probs = d[f"probs_{m}"]
        info = meta["methods"][m]
        ax.contourf(xx, yy, probs, levels=np.linspace(0, 1, 15), cmap="RdBu_r", alpha=0.42)
        ax.contour(xx, yy, probs, levels=[0.5], colors="#111111", linewidths=1.5)
        ax.scatter(X_test[y_test == 0, 0], X_test[y_test == 0, 1], s=11, c="#1F77B4", alpha=0.72, edgecolors="none", label="Test Class 0")
        ax.scatter(X_test[y_test == 1, 0], X_test[y_test == 1, 1], s=11, c="#D55E00", alpha=0.72, edgecolors="none", label="Test Class 1")
        ax.scatter(X_train[lab_idx, 0], X_train[lab_idx, 1], s=42, c=np.where(y_train[lab_idx] == 0, "#003F7D", "#8A2B00"), marker="*", edgecolors="white", linewidths=0.45, zorder=5, label="Labeled Train")
        lam_s = "0" if m == "supervised" else f"{info['best_lam']:g}"
        ax.set_title(f"{LABELS[m]}\nTest: {info['test_acc']:.2f}% ($\\lambda={lam_s}$)", fontsize=9.2)
        ax.set_xlabel("$x_1$")
        if idx == 0:
            ax.set_ylabel("$x_2$")
            ax.legend(loc="lower left", fontsize=7.2, frameon=True)

    fig.tight_layout()
    _save_fig(fig, figures_dir / "fig6_decision_boundaries")
    print("[figures] Generated fig6_decision_boundaries")


def make_perturbation_demo_gif(presentation_dir: Path) -> None:
    """Create a small illustrative GIF showing k-NN edges flickering under input perturbations (Slide 4 asset)."""
    presentation_dir.mkdir(parents=True, exist_ok=True)
    split = generate_two_moons(n_samples=350, noise=0.28, n_labeled=20, seed=0)
    X = split.X_train
    y = split.y_train
    base_g = build_knn_graph(X, k=8, mode="symmetric")
    tau = 0.75 * base_g.median_kth_dist
    n = len(X)
    base_keys = base_g.edge_index[0] * n + base_g.edge_index[1]

    rng = np.random.default_rng(123)
    frames = []
    survive_counts = np.zeros(base_g.num_edges, dtype=np.int64)
    n_frames = 12
    for t in range(n_frames):
        Xp = X + rng.normal(0.0, tau, size=X.shape)
        nbr_idx, _, _ = compute_knn_neighbors(Xp, k=8)
        et = _extract_undirected_edges_from_knn(nbr_idx, mode="symmetric")
        kt = et[0] * n + et[1]
        idx = np.searchsorted(kt, base_keys)
        in_b = idx < len(kt)
        matched = np.zeros(base_g.num_edges, dtype=bool)
        matched[in_b] = kt[idx[in_b]] == base_keys[in_b]
        survive_counts += matched.astype(np.int64)
        frames.append((Xp, matched, survive_counts.copy() / float(t + 1)))

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(8.8, 3.6))
    u, v = base_g.edge_index[0], base_g.edge_index[1]
    base_segs = np.stack([X[u], X[v]], axis=1)

    def update(frame_idx: int) -> None:
        ax1.clear()
        ax2.clear()
        Xp, matched, running_s = frames[frame_idx]

        # Left: current perturbed snapshot
        lc_lost = LineCollection(base_segs[~matched], colors="#CCCCCC", linewidths=0.45, alpha=0.30)
        lc_kept = LineCollection(base_segs[matched], colors="#0072B2", linewidths=0.80, alpha=0.55)
        ax1.add_collection(lc_lost)
        ax1.add_collection(lc_kept)
        ax1.scatter(Xp[y == 0, 0], Xp[y == 0, 1], s=14, c="#1F77B4", alpha=0.8)
        ax1.scatter(Xp[y == 1, 0], Xp[y == 1, 1], s=14, c="#D55E00", alpha=0.8)
        ax1.set_title(f"Perturbation $t = {frame_idx + 1}/{n_frames}$ (blue = surviving edges)")
        ax1.set_xlim(-1.8, 2.8)
        ax1.set_ylim(-1.3, 1.8)
        ax1.set_xlabel("$x_1$")
        ax1.set_ylabel("$x_2$")

        # Right: running stability estimate
        lc_stab = LineCollection(base_segs, array=running_s, cmap="viridis", linewidths=0.35 + 1.1 * running_s, alpha=0.75)
        lc_stab.set_clim(0.0, 1.0)
        ax2.add_collection(lc_stab)
        ax2.scatter(X[y == 0, 0], X[y == 0, 1], s=12, c="#1F77B4", alpha=0.85)
        ax2.scatter(X[y == 1, 0], X[y == 1, 1], s=12, c="#D55E00", alpha=0.85)
        ax2.set_title(f"Running Edge Stability $\\hat{{s}}_{{ij}}$ after {frame_idx + 1} draws")
        ax2.set_xlim(-1.8, 2.8)
        ax2.set_ylim(-1.3, 1.8)
        ax2.set_xlabel("$x_1$")

    anim = FuncAnimation(fig, update, frames=n_frames, interval=650)
    out_gif = presentation_dir / "perturbation_stability_demo.gif"
    anim.save(out_gif, writer=PillowWriter(fps=1.5))
    plt.close(fig)
    print(f"[figures] Generated {out_gif}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate all project figures.")
    p.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    p.add_argument("--figures-dir", type=Path, default=Path("figures"))
    p.add_argument("--presentation-dir", type=Path, default=Path("presentation"))
    p.add_argument("--skip-gif", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    make_fig1_schematic(args.figures_dir)
    make_fig2_graph_structure(args.raw_dir, args.figures_dir)
    make_fig3_edge_stability(args.raw_dir, args.figures_dir)
    make_fig4_accuracy_vs_noise(args.raw_dir, args.figures_dir)
    make_fig5_ablations(args.raw_dir, args.figures_dir)
    make_fig6_decision_boundaries(args.raw_dir, args.figures_dir)
    if not args.skip_gif:
        make_perturbation_demo_gif(args.presentation_dir)


if __name__ == "__main__":
    main()
