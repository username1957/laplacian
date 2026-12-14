from __future__ import annotations

import copy
import random
import time
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
import torch
import torch.nn as nn

from swglr.data import DatasetSplit
from swglr.graphs import GraphData
from swglr.laplacian import normalized_graph_loss
from swglr.models import SemiSupervisedMLP, compute_representation_metrics


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


@dataclass
class TrainConfig:
    hidden_dims: Sequence[int] = (64, 64)
    embed_dim: int = 16
    lr: float = 1e-3
    weight_decay: float = 0.0
    max_epochs: int = 600
    patience: int = 80
    lam: float = 0.0
    seed: int = 42
    device: str = "cpu"


@dataclass
class TrainResult:
    train_labeled_acc: float
    train_all_acc: float
    val_acc: float
    val_loss: float
    test_acc: float
    test_loss: float
    final_sup_loss: float
    final_graph_loss: float
    best_epoch: int
    epochs_ran: int
    train_time_sec: float
    rep_metrics_train: Dict[str, float]
    rep_metrics_test: Dict[str, float]
    history: Dict[str, List[float]] = field(default_factory=dict)
    model_state: Optional[Dict[str, torch.Tensor]] = None


def _accuracy(logits: torch.Tensor, targets: torch.Tensor) -> float:
    preds = torch.argmax(logits, dim=-1)
    return float((preds == targets).float().mean().item() * 100.0)


def train_and_evaluate(
    split: DatasetSplit,
    graph: Optional[GraphData],
    config: TrainConfig,
    return_state: bool = False,
    record_history: bool = False,
) -> TrainResult:
    seed_everything(config.seed)
    device = torch.device(config.device)

    X_train = torch.tensor(split.X_train, dtype=torch.float32, device=device)
    y_train = torch.tensor(split.y_train, dtype=torch.long, device=device)
    labeled_idx = torch.tensor(split.labeled_idx, dtype=torch.long, device=device)
    X_val = torch.tensor(split.X_val, dtype=torch.float32, device=device)
    y_val = torch.tensor(split.y_val, dtype=torch.long, device=device)
    X_test = torch.tensor(split.X_test, dtype=torch.float32, device=device)
    y_test = torch.tensor(split.y_test, dtype=torch.long, device=device)

    if graph is not None:
        if graph.num_nodes != len(split.X_train):
            raise ValueError(
                f"Graph num_nodes ({graph.num_nodes}) != len(X_train) ({len(split.X_train)})."
            )
        edge_index = torch.tensor(graph.edge_index, dtype=torch.long, device=device)
        edge_weights = torch.tensor(graph.weights, dtype=torch.float32, device=device)
    else:
        edge_index = None
        edge_weights = None

    model = SemiSupervisedMLP(
        input_dim=split.X_train.shape[1],
        num_classes=split.num_classes,
        hidden_dims=config.hidden_dims,
        embed_dim=config.embed_dim,
    ).to(device)

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config.lr,
        weight_decay=config.weight_decay,
    )
    criterion = nn.CrossEntropyLoss()

    best_val_acc = -1.0
    best_val_loss = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    no_improve = 0

    history: Dict[str, List[float]] = (
        {"sup_loss": [], "graph_loss": [], "total_loss": [], "val_acc": [], "val_loss": []}
        if record_history
        else {}
    )

    t0 = time.perf_counter()
    epochs_ran = 0
    for epoch in range(1, config.max_epochs + 1):
        epochs_ran = epoch
        model.train()
        optimizer.zero_grad()

        logits_train, Z_train = model(X_train)
        sup_loss = criterion(logits_train[labeled_idx], y_train[labeled_idx])

        if config.lam > 0.0 and edge_index is not None and edge_weights is not None:
            g_loss = normalized_graph_loss(Z_train, edge_index, edge_weights)
            total_loss = sup_loss + config.lam * g_loss
        else:
            g_loss = (
                normalized_graph_loss(Z_train, edge_index, edge_weights)
                if (edge_index is not None and edge_weights is not None)
                else torch.tensor(0.0, device=device)
            )
            total_loss = sup_loss

        total_loss.backward()
        optimizer.step()

        model.eval()
        with torch.no_grad():
            val_logits, _ = model(X_val)
            val_loss = float(criterion(val_logits, y_val).item())
            val_acc = _accuracy(val_logits, y_val)

        if record_history:
            history["sup_loss"].append(float(sup_loss.item()))
            history["graph_loss"].append(float(g_loss.item()))
            history["total_loss"].append(float(total_loss.item()))
            history["val_acc"].append(val_acc)
            history["val_loss"].append(val_loss)

        # Select best checkpoint strictly by validation accuracy, breaking ties with val_loss.
        improved = (val_acc > best_val_acc + 1e-9) or (
            abs(val_acc - best_val_acc) <= 1e-9 and val_loss < best_val_loss - 1e-6
        )
        if improved:
            best_val_acc = val_acc
            best_val_loss = val_loss
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            no_improve = 0
        else:
            no_improve += 1

        if no_improve >= config.patience:
            break

    train_time = time.perf_counter() - t0

    # Restore best validation checkpoint and run final evaluation.
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        logits_train, Z_train = model(X_train)
        final_sup_loss = float(criterion(logits_train[labeled_idx], y_train[labeled_idx]).item())
        if edge_index is not None and edge_weights is not None:
            final_graph_loss = float(normalized_graph_loss(Z_train, edge_index, edge_weights).item())
        else:
            final_graph_loss = 0.0
        train_labeled_acc = _accuracy(logits_train[labeled_idx], y_train[labeled_idx])
        train_all_acc = _accuracy(logits_train, y_train)

        val_logits, _ = model(X_val)
        val_acc_final = _accuracy(val_logits, y_val)
        val_loss_final = float(criterion(val_logits, y_val).item())

        test_logits, Z_test = model(X_test)
        test_acc_final = _accuracy(test_logits, y_test)
        test_loss_final = float(criterion(test_logits, y_test).item())

        rep_train = compute_representation_metrics(Z_train, split.y_train, edge_index, edge_weights)
        rep_test = compute_representation_metrics(Z_test, split.y_test)

    return TrainResult(
        train_labeled_acc=train_labeled_acc,
        train_all_acc=train_all_acc,
        val_acc=val_acc_final,
        val_loss=val_loss_final,
        test_acc=test_acc_final,
        test_loss=test_loss_final,
        final_sup_loss=final_sup_loss,
        final_graph_loss=final_graph_loss,
        best_epoch=best_epoch,
        epochs_ran=epochs_ran,
        train_time_sec=train_time,
        rep_metrics_train=rep_train,
        rep_metrics_test=rep_test,
        history=history,
        model_state=best_state if return_state else None,
    )


def tune_lambda_on_validation(
    split: DatasetSplit,
    graph: Optional[GraphData],
    base_config: TrainConfig,
    lambda_grid: Sequence[float],
    return_state: bool = False,
) -> tuple[float, TrainResult, List[Dict[str, Any]]]:
    best_lam = float(lambda_grid[0])
    best_result: Optional[TrainResult] = None
    tuning_trace: List[Dict[str, Any]] = []

    for lam in lambda_grid:
        cfg = copy.copy(base_config)
        cfg.lam = float(lam)
        res = train_and_evaluate(
            split=split,
            graph=graph,
            config=cfg,
            return_state=return_state,
            record_history=False,
        )
        tuning_trace.append(
            {
                "lam": float(lam),
                "val_acc": res.val_acc,
                "val_loss": res.val_loss,
                "best_epoch": res.best_epoch,
            }
        )
        if best_result is None:
            best_lam = float(lam)
            best_result = res
        else:
            better = (res.val_acc > best_result.val_acc + 1e-9) or (
                abs(res.val_acc - best_result.val_acc) <= 1e-9
                and res.val_loss < best_result.val_loss - 1e-6
            )
            if better:
                best_lam = float(lam)
                best_result = res

    assert best_result is not None
    return best_lam, best_result, tuning_trace
