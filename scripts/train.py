#!/usr/bin/env python3
"""Train and evaluate a single SWGLR or baseline model."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from swglr.data import generate_two_moons, load_fashion_mnist
from swglr.experiments import (
    METHODS,
    build_all_graphs,
    record_experiment_result,
    save_json,
)
from swglr.train import TrainConfig, train_and_evaluate, tune_lambda_on_validation


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train a single semi-supervised MLP run.")
    p.add_argument("--dataset", choices=["two_moons", "fashion_mnist"], default="two_moons")
    p.add_argument("--method", choices=list(METHODS), default="stability_weighted")
    p.add_argument("--noise", type=float, default=0.20)
    p.add_argument("--n-samples", type=int, default=2000)
    p.add_argument("--n-labeled", type=int, default=40)
    p.add_argument("--k", type=int, default=10)
    p.add_argument("--num-perturbations", type=int, default=20)
    p.add_argument("--tau-scale", type=float, default=0.50)
    p.add_argument("--lam", type=float, default=None, help="Fixed lambda (if omitted, tunes on val).")
    p.add_argument(
        "--lambda-grid",
        type=float,
        nargs="+",
        default=[0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 25.0],
    )
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--max-epochs", type=int, default=600)
    p.add_argument("--patience", type=int, default=80)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--output-dir", type=Path, default=Path("results/single_run"))
    p.add_argument("--save-checkpoint", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    if args.dataset == "two_moons":
        split = generate_two_moons(
            n_samples=args.n_samples,
            noise=args.noise,
            n_labeled=args.n_labeled,
            seed=args.seed,
        )
    else:
        split = load_fashion_mnist(
            n_labeled=args.n_labeled,
            feature_noise=args.noise,
            seed=args.seed,
        )

    graphs = build_all_graphs(
        X_train=split.X_train,
        k=args.k,
        num_perturbations=args.num_perturbations,
        tau_scale=args.tau_scale,
        seed=args.seed,
    )
    graph = graphs[args.method]

    base_cfg = TrainConfig(
        lr=args.lr,
        max_epochs=args.max_epochs,
        patience=args.patience,
        lam=0.0 if args.lam is None else args.lam,
        seed=args.seed,
    )

    exp_id = f"{args.dataset}_{args.method}_n{args.noise}_L{args.n_labeled}_s{args.seed}"
    out_json = args.output_dir / f"{exp_id}.json"

    if args.method == "supervised":
        base_cfg.lam = 0.0
        res = train_and_evaluate(split, None, base_cfg, return_state=args.save_checkpoint)
        trace = [{"lam": 0.0, "val_acc": res.val_acc, "val_loss": res.val_loss}]
    elif args.lam is not None:
        base_cfg.lam = args.lam
        res = train_and_evaluate(split, graph, base_cfg, return_state=args.save_checkpoint)
        trace = [{"lam": args.lam, "val_acc": res.val_acc, "val_loss": res.val_loss}]
    else:
        best_lam, res, trace = tune_lambda_on_validation(
            split=split,
            graph=graph,
            base_config=base_cfg,
            lambda_grid=args.lambda_grid,
            return_state=args.save_checkpoint,
        )
        base_cfg.lam = best_lam

    rec = record_experiment_result(
        experiment_id=exp_id,
        method=args.method,
        split=split,
        graph=graph,
        config=base_cfg,
        result=res,
        k=args.k,
        tau_scale=args.tau_scale,
        num_perturbations=args.num_perturbations,
        output_path=str(out_json),
        tuning_trace=trace,
    )
    save_json(rec, out_json)

    if args.save_checkpoint and res.model_state is not None:
        ckpt_path = args.output_dir / f"{exp_id}.pt"
        torch.save(
            {
                "model_state": res.model_state,
                "config": vars(base_cfg),
                "metadata": split.metadata,
                "method": args.method,
                "record": rec,
            },
            ckpt_path,
        )

    print(json.dumps({k: rec[k] for k in ("experiment_id", "method", "lam", "val_acc", "test_acc", "weighted_cross_class_frac")}, indent=2))


if __name__ == "__main__":
    main()
