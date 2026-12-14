#!/usr/bin/env python3
"""Evaluate a saved checkpoint or summarize saved raw experiment CSV files."""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch

from swglr.data import generate_two_moons, load_fashion_mnist
from swglr.experiments import METHOD_LABELS, METHODS, paired_difference_stats
from swglr.models import SemiSupervisedMLP


def evaluate_checkpoint(ckpt_path: Path) -> None:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    meta = payload["metadata"]
    cfg = payload["config"]

    if meta["dataset"] == "two_moons":
        split = generate_two_moons(
            n_samples=meta["n_samples"],
            noise=meta["noise"],
            n_labeled=meta["n_labeled"],
            seed=meta["seed"],
        )
    else:
        split = load_fashion_mnist(
            n_train=meta["n_train"],
            n_val=meta["n_val"],
            n_test=meta["n_test"],
            n_labeled=meta["n_labeled"],
            pca_dim=meta["pca_dim"],
            feature_noise=meta["noise"],
            seed=meta["seed"],
        )

    model = SemiSupervisedMLP(
        input_dim=split.X_train.shape[1],
        num_classes=split.num_classes,
        hidden_dims=cfg["hidden_dims"],
        embed_dim=cfg["embed_dim"],
    )
    model.load_state_dict(payload["model_state"])
    model.eval()

    with torch.no_grad():
        val_logits, _ = model(torch.tensor(split.X_val, dtype=torch.float32))
        test_logits, _ = model(torch.tensor(split.X_test, dtype=torch.float32))
        val_acc = float((val_logits.argmax(dim=-1).numpy() == split.y_val).mean() * 100.0)
        test_acc = float((test_logits.argmax(dim=-1).numpy() == split.y_test).mean() * 100.0)

    print(
        json.dumps(
            {
                "checkpoint": str(ckpt_path),
                "dataset": meta["dataset"],
                "method": payload["method"],
                "val_acc": val_acc,
                "test_acc": test_acc,
            },
            indent=2,
        )
    )


def summarize_csv(csv_path: Path, baseline: str = "standard_laplacian") -> None:
    with csv_path.open("r", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))

    grouped: Dict[tuple, Dict[str, Dict[int, float]]] = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        key = (r["dataset"], float(r["noise"]), int(r["n_labeled"]))
        grouped[key][r["method"]][int(r["seed"])] = float(r["test_acc"])

    for key in sorted(grouped.keys()):
        dataset, noise, n_lab = key
        print(f"\n=== {dataset} | noise={noise:.2f} | n_labeled={n_lab} ===")
        base_map = grouped[key].get(baseline, {})
        for m in METHODS:
            if m not in grouped[key]:
                continue
            seed_map = grouped[key][m]
            seeds = sorted(seed_map.keys())
            vals = [seed_map[s] for s in seeds]
            mean_v = float(np.mean(vals))
            std_v = float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0
            delta_str = ""
            if base_map and m != baseline:
                common = [s for s in seeds if s in base_map]
                if common:
                    st = paired_difference_stats([seed_map[s] for s in common], [base_map[s] for s in common])
                    delta_str = f" | delta vs {baseline}: {st['mean_diff']:+.2f} +/- {st['ci95_halfwidth']:.2f} pp"
            print(f"  {METHOD_LABELS.get(m, m):38s}: {mean_v:6.2f} +/- {std_v:4.2f}% (n={len(vals)}){delta_str}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate a checkpoint or summarize raw CSV results.")
    p.add_argument("--checkpoint", type=Path, default=None)
    p.add_argument("--results-csv", type=Path, default=None)
    p.add_argument("--baseline", type=str, default="standard_laplacian")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.checkpoint is not None:
        evaluate_checkpoint(args.checkpoint)
    elif args.results_csv is not None:
        summarize_csv(args.results_csv, baseline=args.baseline)
    else:
        raise SystemExit("Provide either --checkpoint or --results-csv.")


if __name__ == "__main__":
    main()
