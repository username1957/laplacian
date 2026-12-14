#!/usr/bin/env python3
"""Generate Markdown, CSV, and LaTeX tables directly from saved raw experiment outputs."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

from swglr.experiments import METHOD_LABELS, METHODS, paired_difference_stats


SHORT_LABELS = {
    "supervised": "Supervised MLP",
    "standard_laplacian": "Standard $k$-NN Lap.",
    "mutual_knn": "Mutual $k$-NN Lap.",
    "stability_weighted": "Stability-Weighted (Ours)",
    "shuffled_stability": "Shuffled Stability Ctrl.",
}


def _read_csv(path: Path) -> List[Dict[str, str]]:
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def generate_two_moons_main_table(raw_dir: Path, tables_dir: Path) -> None:
    csv_path = raw_dir / "two_moons_main.csv"
    if not csv_path.exists():
        print(f"[tables] Skipping Two Moons main table: {csv_path} not found.")
        return

    rows = _read_csv(csv_path)
    grouped: Dict[Tuple[float, int], Dict[str, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        grouped[(float(r["noise"]), int(r["n_labeled"]))][r["method"]][int(r["seed"])] = float(r["test_acc"])

    summary_rows: List[Dict[str, Any]] = []
    for (noise, n_lab) in sorted(grouped.keys()):
        base_map = grouped[(noise, n_lab)].get("standard_laplacian", {})
        for method in METHODS:
            if method not in grouped[(noise, n_lab)]:
                continue
            smap = grouped[(noise, n_lab)][method]
            seeds = sorted(smap.keys())
            vals = [smap[s] for s in seeds]
            mean_acc = float(np.mean(vals))
            std_acc = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            if method == "standard_laplacian" or not base_map:
                delta_mean = 0.0
                delta_ci = 0.0
            else:
                common = [s for s in seeds if s in base_map]
                st = paired_difference_stats([smap[s] for s in common], [base_map[s] for s in common])
                delta_mean = st["mean_diff"]
                delta_ci = st["ci95_halfwidth"]
            summary_rows.append(
                {
                    "dataset": "two_moons",
                    "noise": noise,
                    "n_labeled": n_lab,
                    "method": method,
                    "method_label": METHOD_LABELS[method],
                    "n_seeds": len(vals),
                    "test_acc_mean": mean_acc,
                    "test_acc_std": std_acc,
                    "delta_vs_std_mean_pp": delta_mean,
                    "delta_vs_std_ci95_pp": delta_ci,
                }
            )

    # Save machine-readable summary CSV
    out_csv = tables_dir / "table1_two_moons_main.csv"
    with out_csv.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        writer.writeheader()
        writer.writerows(summary_rows)

    # Generate compact LaTeX table for n_labeled=20 and n_labeled=40 across all noise levels
    # plus average across noise levels
    noises = sorted(set(r["noise"] for r in summary_rows))
    budgets = sorted(set(r["n_labeled"] for r in summary_rows))

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Held-out test accuracy (\%, mean $\pm$ std over 5 seeds) on Two Moons across observation noise $\sigma_{\mathrm{obs}}$ and labeled budgets $n_L$. Avg $\Delta$ (pp) is the mean paired difference relative to Standard $k$-NN Laplacian across the five noise levels for each $n_L$.}",
        r"\label{tab:two_moons_main}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4pt}",
        r"\begin{tabular}{llccccc|c}",
        r"\toprule",
        r"$n_L$ & Method & $\sigma=0.05$ & $\sigma=0.10$ & $\sigma=0.20$ & $\sigma=0.30$ & $\sigma=0.40$ & Avg $\Delta$ (pp) \\",
        r"\midrule",
    ]

    lookup = {(r["noise"], r["n_labeled"], r["method"]): r for r in summary_rows}
    for b_idx, n_lab in enumerate(budgets):
        for m in METHODS:
            cells = []
            deltas = []
            for noise in noises:
                rec = lookup.get((noise, n_lab, m))
                if rec is None:
                    cells.append("--")
                else:
                    # Bold best method per (noise, n_lab)
                    best_val = max(lookup[(noise, n_lab, mm)]["test_acc_mean"] for mm in METHODS if (noise, n_lab, mm) in lookup)
                    val_str = f"{rec['test_acc_mean']:.2f} $\\pm$ {rec['test_acc_std']:.2f}"
                    if abs(rec["test_acc_mean"] - best_val) < 1e-6:
                        val_str = f"\\textbf{{{val_str}}}"
                    cells.append(val_str)
                    deltas.append(rec["delta_vs_std_mean_pp"])
            avg_d = float(np.mean(deltas)) if deltas else 0.0
            d_str = "0.00" if m == "standard_laplacian" else f"{avg_d:+.2f}"
            lbl = SHORT_LABELS[m]
            prefix = f"{n_lab}" if m == METHODS[0] else ""
            lines.append(f"{prefix} & {lbl} & " + " & ".join(cells) + f" & {d_str} \\\\")
        if b_idx < len(budgets) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    (tables_dir / "table1_two_moons_main.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[tables] Wrote {out_csv} and table1_two_moons_main.tex")


def generate_diagnostics_table(raw_dir: Path, tables_dir: Path) -> None:
    csv_path = raw_dir / "edge_stability_diagnostics.csv"
    if not csv_path.exists():
        print(f"[tables] Skipping diagnostics table: {csv_path} not found.")
        return
    rows = _read_csv(csv_path)
    target_tau = 0.75

    by_nm = defaultdict(list)
    for r in rows:
        m = r["method"]
        ts = float(r["tau_scale"])
        if m in ("standard_laplacian", "mutual_knn") or abs(ts - target_tau) < 1e-6:
            by_nm[(float(r["noise"]), m)].append(r)

    noises = sorted(set(float(r["noise"]) for r in rows))
    out_rows = []
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Graph-reliability diagnostics on Two Moons ($k=10$, $\tau=0.75\,d_{\mathrm{med},k}$, $T=20$, mean over 5 seeds). $R_{\mathrm{cross}}$ is the weighted cross-class edge fraction (\%); $\bar{s}_{\mathrm{in}}/\bar{s}_{\mathrm{cross}}$ are mean within-/cross-class stabilities; AUC($s$) and AUC($-d$) measure within- vs.\ cross-class edge discrimination.}",
        r"\label{tab:graph_diagnostics}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{4.5pt}",
        r"\begin{tabular}{ccccccccc}",
        r"\toprule",
        r"$\sigma_{\mathrm{obs}}$ & $R_{\mathrm{cross}}^{\mathrm{Std}}$ & $R_{\mathrm{cross}}^{\mathrm{Mut}}$ & $R_{\mathrm{cross}}^{\mathrm{Stab}}$ & $R_{\mathrm{cross}}^{\mathrm{Shuf}}$ & $\bar{s}_{\mathrm{in}}$ / $\bar{s}_{\mathrm{cross}}$ & AUC($s$) & AUC($-d$) & AUC(both) \\",
        r"\midrule",
    ]

    for noise in noises:
        def _mean(m: str, col: str) -> float:
            vals = [float(x[col]) for x in by_nm[(noise, m)] if x.get(col, "") not in ("", "nan")]
            return float(np.mean(vals)) if vals else float("nan")

        r_std = _mean("standard_laplacian", "weighted_cross_class_frac") * 100.0
        r_mut = _mean("mutual_knn", "weighted_cross_class_frac") * 100.0
        r_stb = _mean("stability_weighted", "weighted_cross_class_frac") * 100.0
        r_shf = _mean("shuffled_stability", "weighted_cross_class_frac") * 100.0
        s_in = _mean("stability_weighted", "within_class_mean_stability")
        s_cr = _mean("stability_weighted", "cross_class_mean_stability")
        auc_s = _mean("stability_weighted", "roc_auc_stability")
        auc_d = _mean("stability_weighted", "roc_auc_neg_distance")
        auc_b = _mean("stability_weighted", "roc_auc_dist_plus_stability")
        c_std = _mean("standard_laplacian", "weighted_mean_clean_edge_dist")
        c_stb = _mean("stability_weighted", "weighted_mean_clean_edge_dist")

        out_rows.append(
            {
                "noise": noise,
                "R_cross_std_pct": r_std,
                "R_cross_mut_pct": r_mut,
                "R_cross_stab_pct": r_stb,
                "R_cross_shuf_pct": r_shf,
                "s_within_mean": s_in,
                "s_cross_mean": s_cr,
                "roc_auc_stability": auc_s,
                "roc_auc_neg_dist": auc_d,
                "roc_auc_both": auc_b,
                "clean_dist_std": c_std,
                "clean_dist_stab": c_stb,
            }
        )

        def _fmt(v: float, d: int = 3) -> str:
            return "--" if np.isnan(v) else f"{v:.{d}f}"

        sc_str = f"{s_in:.3f} / --" if np.isnan(s_cr) else f"{s_in:.3f} / {s_cr:.3f}"
        lines.append(
            f"{noise:.2f} & {r_std:.2f} & {r_mut:.2f} & {r_stb:.2f} & {r_shf:.2f} & {sc_str} & "
            f"{_fmt(auc_s)} & {_fmt(auc_d)} & {_fmt(auc_b)} \\\\"
        )

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with (tables_dir / "table2_graph_diagnostics.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    (tables_dir / "table2_graph_diagnostics.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[tables] Wrote table2_graph_diagnostics.csv and .tex")


def generate_fashion_mnist_table(raw_dir: Path, tables_dir: Path) -> None:
    csv_path = raw_dir / "fashion_mnist_results.csv"
    if not csv_path.exists():
        print(f"[tables] Skipping Fashion-MNIST table: {csv_path} not found.")
        return

    rows = _read_csv(csv_path)
    grouped: Dict[Tuple[float, int], Dict[str, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    rcross_map: Dict[Tuple[float, int, str], List[float]] = defaultdict(list)
    for r in rows:
        key = (float(r["noise"]), int(r["n_labeled"]))
        grouped[key][r["method"]][int(r["seed"])] = float(r["test_acc"])
        rcross_map[(key[0], key[1], r["method"])].append(float(r["weighted_cross_class_frac"]) * 100.0)

    out_rows = []
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Held-out test accuracy (\%, mean $\pm$ std over 5 seeds) on Fashion-MNIST (10k train / 2k val / 2k test, train-only PCA-40, $k=15$, $\tau=0.75\,d_{\mathrm{med},k}$). Paired $\Delta$ (pp) is relative to Standard $k$-NN Laplacian.}",
        r"\label{tab:fashion_mnist}",
        r"\scriptsize",
        r"\setlength{\tabcolsep}{5pt}",
        r"\begin{tabular}{lllccc}",
        r"\toprule",
        r"Feature Noise & $n_L$ & Method & Test Acc (\%) & $\Delta$ vs.\ Std (pp) & $R_{\mathrm{cross}}$ (\%) \\",
        r"\midrule",
    ]

    keys = sorted(grouped.keys())
    for k_idx, (noise, n_lab) in enumerate(keys):
        base_map = grouped[(noise, n_lab)].get("standard_laplacian", {})
        best_acc = max(np.mean(list(grouped[(noise, n_lab)][m].values())) for m in METHODS if m in grouped[(noise, n_lab)])
        for m in METHODS:
            if m not in grouped[(noise, n_lab)]:
                continue
            smap = grouped[(noise, n_lab)][m]
            seeds = sorted(smap.keys())
            vals = [smap[s] for s in seeds]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            rc_v = float(np.mean(rcross_map[(noise, n_lab, m)])) if m != "supervised" else float("nan")
            if m == "standard_laplacian" or not base_map:
                d_mean, d_ci = 0.0, 0.0
                d_str = "0.00"
            else:
                common = [s for s in seeds if s in base_map]
                st = paired_difference_stats([smap[s] for s in common], [base_map[s] for s in common])
                d_mean, d_ci = st["mean_diff"], st["ci95_halfwidth"]
                d_str = f"{d_mean:+.2f} $\\pm$ {d_ci:.2f}" if not np.isnan(d_ci) else f"{d_mean:+.2f}"

            out_rows.append(
                {
                    "dataset": "fashion_mnist",
                    "feature_noise": noise,
                    "n_labeled": n_lab,
                    "method": m,
                    "test_acc_mean": mean_v,
                    "test_acc_std": std_v,
                    "delta_vs_std_mean_pp": d_mean,
                    "delta_vs_std_ci95_pp": d_ci,
                    "R_cross_pct": rc_v,
                }
            )
            acc_str = f"{mean_v:.2f} $\\pm$ {std_v:.2f}"
            if abs(mean_v - best_acc) < 1e-6:
                acc_str = f"\\textbf{{{acc_str}}}"
            rc_str = "--" if np.isnan(rc_v) else f"{rc_v:.2f}"
            n_col = f"{noise:.2f}" if m == METHODS[0] else ""
            l_col = f"{n_lab}" if m == METHODS[0] else ""
            lines.append(f"{n_col} & {l_col} & {SHORT_LABELS[m]} & {acc_str} & {d_str} & {rc_str} \\\\")
        if k_idx < len(keys) - 1:
            lines.append(r"\midrule")

    lines.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    with (tables_dir / "table3_fashion_mnist.csv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        writer.writeheader()
        writer.writerows(out_rows)
    (tables_dir / "table3_fashion_mnist.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("[tables] Wrote table3_fashion_mnist.csv and .tex")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate tables from saved experiment CSVs.")
    p.add_argument("--raw-dir", type=Path, default=Path("results/raw"))
    p.add_argument("--tables-dir", type=Path, default=Path("results/tables"))
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.tables_dir.mkdir(parents=True, exist_ok=True)
    generate_two_moons_main_table(args.raw_dir, args.tables_dir)
    generate_diagnostics_table(args.raw_dir, args.tables_dir)
    generate_fashion_mnist_table(args.raw_dir, args.tables_dir)


if __name__ == "__main__":
    main()
