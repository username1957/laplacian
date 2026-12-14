"""End-to-end tests for leakage prevention, seed reproducibility, and training."""

from __future__ import annotations

import numpy as np

from swglr.data import generate_two_moons
from swglr.experiments import build_all_graphs
from swglr.train import TrainConfig, train_and_evaluate


def test_disjoint_splits_and_balanced_labels() -> None:
    split = generate_two_moons(n_samples=500, noise=0.10, n_labeled=40, seed=42)
    assert len(split.X_train) == 300
    assert len(split.X_val) == 100
    assert len(split.X_test) == 100
    assert len(split.labeled_idx) == 40

    # Check exact class balance in labeled subset
    labeled_y = split.y_train[split.labeled_idx]
    assert np.sum(labeled_y == 0) == 20
    assert np.sum(labeled_y == 1) == 20

    # Check no coordinate rows shared across train/val/test
    train_set = set(map(tuple, split.X_train.tolist()))
    val_set = set(map(tuple, split.X_val.tolist()))
    test_set = set(map(tuple, split.X_test.tolist()))
    assert train_set.isdisjoint(val_set)
    assert train_set.isdisjoint(test_set)
    assert val_set.isdisjoint(test_set)


def test_no_graph_leakage_from_val_or_test() -> None:
    split = generate_two_moons(n_samples=400, noise=0.15, n_labeled=20, seed=13)
    graphs = build_all_graphs(split.X_train, k=8, num_perturbations=8, tau_scale=0.3, seed=13)
    for name, g in graphs.items():
        if g is None:
            continue
        assert g.num_nodes == len(split.X_train)
        if g.num_edges > 0:
            assert int(np.max(g.edge_index)) < len(split.X_train)


def test_training_reproducibility_under_fixed_seed() -> None:
    split = generate_two_moons(n_samples=400, noise=0.15, n_labeled=20, seed=21)
    graphs = build_all_graphs(split.X_train, k=8, num_perturbations=8, tau_scale=0.3, seed=21)

    cfg = TrainConfig(max_epochs=60, patience=20, lam=1.0, seed=21)
    res1 = train_and_evaluate(split, graphs["stability_weighted"], cfg)
    res2 = train_and_evaluate(split, graphs["stability_weighted"], cfg)

    assert np.isclose(res1.test_acc, res2.test_acc, atol=1e-12)
    assert np.isclose(res1.val_loss, res2.val_loss, atol=1e-12)
    assert np.isclose(res1.final_graph_loss, res2.final_graph_loss, atol=1e-12)
    assert res1.best_epoch == res2.best_epoch
