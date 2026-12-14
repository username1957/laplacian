from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
from sklearn.datasets import fetch_openml, make_moons
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split


@dataclass
class DatasetSplit:

    X_train: np.ndarray
    y_train: np.ndarray
    labeled_idx: np.ndarray
    X_val: np.ndarray
    y_val: np.ndarray
    X_test: np.ndarray
    y_test: np.ndarray
    num_classes: int
    X_train_clean: Optional[np.ndarray] = None
    metadata: Dict[str, Any] = field(default_factory=dict)

    @property
    def unlabeled_idx(self) -> np.ndarray:
        mask = np.ones(len(self.X_train), dtype=bool)
        mask[self.labeled_idx] = False
        return np.flatnonzero(mask)


def sample_balanced_labeled_indices(
    y_train: np.ndarray,
    n_labeled: int,
    seed: int,
) -> np.ndarray:
    classes = np.unique(y_train)
    num_classes = len(classes)
    if n_labeled < num_classes:
        raise ValueError(
            f"n_labeled ({n_labeled}) must be at least num_classes ({num_classes})."
        )
    per_class = n_labeled // num_classes
    remainder = n_labeled % num_classes

    rng = np.random.default_rng(seed)
    selected = []
    for idx_c, cls in enumerate(classes):
        cls_indices = np.flatnonzero(y_train == cls)
        k_cls = per_class + (1 if idx_c < remainder else 0)
        if k_cls > len(cls_indices):
            raise ValueError(
                f"Requested {k_cls} labeled samples for class {cls}, "
                f"but only {len(cls_indices)} exist in training split."
            )
        chosen = rng.choice(cls_indices, size=k_cls, replace=False)
        selected.append(chosen)

    labeled_idx = np.sort(np.concatenate(selected))
    return labeled_idx


def generate_two_moons(
    n_samples: int = 2000,
    noise: float = 0.10,
    n_labeled: int = 40,
    seed: int = 42,
    train_frac: float = 0.60,
    val_frac: float = 0.20,
) -> DatasetSplit:
    if not (0.0 < train_frac < 1.0 and 0.0 < val_frac < 1.0 and train_frac + val_frac < 1.0):
        raise ValueError("train_frac and val_frac must sum to less than 1.0.")

    # Generate noiseless coordinates, then add isotropic Gaussian observation noise.
    X_clean, y = make_moons(n_samples=n_samples, noise=0.0, random_state=seed)
    X_clean = X_clean.astype(np.float64)
    y = y.astype(np.int64)

    noise_rng = np.random.default_rng(seed + 10_000)
    if noise > 0.0:
        X = X_clean + noise_rng.normal(0.0, noise, size=X_clean.shape)
    else:
        X = X_clean.copy()

    all_idx = np.arange(n_samples)
    test_val_frac = 1.0 - train_frac
    train_idx, temp_idx = train_test_split(
        all_idx,
        test_size=test_val_frac,
        stratify=y,
        random_state=seed + 1_000,
    )
    rel_test_frac = (1.0 - train_frac - val_frac) / test_val_frac
    val_idx, test_idx = train_test_split(
        temp_idx,
        test_size=rel_test_frac,
        stratify=y[temp_idx],
        random_state=seed + 2_000,
    )

    X_train = X[train_idx].astype(np.float32)
    y_train = y[train_idx]
    X_train_clean = X_clean[train_idx].astype(np.float32)
    X_val = X[val_idx].astype(np.float32)
    y_val = y[val_idx]
    X_test = X[test_idx].astype(np.float32)
    y_test = y[test_idx]

    labeled_idx = sample_balanced_labeled_indices(
        y_train=y_train,
        n_labeled=n_labeled,
        seed=seed + 3_000,
    )

    return DatasetSplit(
        X_train=X_train,
        y_train=y_train,
        labeled_idx=labeled_idx,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        num_classes=2,
        X_train_clean=X_train_clean,
        metadata={
            "dataset": "two_moons",
            "n_samples": int(n_samples),
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "n_labeled": int(len(labeled_idx)),
            "noise": float(noise),
            "seed": int(seed),
            "preprocessing": "none (natural 2D coordinates)",
        },
    )


def _load_raw_fashion_mnist(data_dir: Path) -> tuple[np.ndarray, np.ndarray]:
    cache_file = data_dir / "fashion_mnist_raw.npz"
    if cache_file.exists():
        loaded = np.load(cache_file)
        return loaded["X"], loaded["y"]

    data_dir.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(
        name="Fashion-MNIST",
        version=1,
        as_frame=False,
        data_home=str(data_dir),
        parser="liac-arff",
    )
    X = np.asarray(bunch.data, dtype=np.float32) / 255.0
    y = np.asarray(bunch.target, dtype=np.int64)
    np.savez_compressed(cache_file, X=X, y=y)
    return X, y


def load_fashion_mnist(
    n_train: int = 10000,
    n_val: int = 2000,
    n_test: int = 2000,
    n_labeled: int = 1000,
    pca_dim: int = 40,
    feature_noise: float = 0.0,
    seed: int = 42,
    data_dir: str | Path = "data",
) -> DatasetSplit:
    X_all, y_all = _load_raw_fashion_mnist(Path(data_dir))
    X_pool_train, y_pool_train = X_all[:60000], y_all[:60000]
    X_pool_test, y_pool_test = X_all[60000:], y_all[60000:]

    pool_idx = np.arange(len(X_pool_train))
    train_idx, rem_idx = train_test_split(
        pool_idx,
        train_size=n_train,
        stratify=y_pool_train,
        random_state=seed + 1_000,
    )
    val_idx, _ = train_test_split(
        rem_idx,
        train_size=n_val,
        stratify=y_pool_train[rem_idx],
        random_state=seed + 2_000,
    )

    test_pool_idx = np.arange(len(X_pool_test))
    if n_test < len(X_pool_test):
        test_idx, _ = train_test_split(
            test_pool_idx,
            train_size=n_test,
            stratify=y_pool_test,
            random_state=seed + 3_000,
        )
    else:
        test_idx = test_pool_idx

    X_train_raw = X_pool_train[train_idx]
    y_train = y_pool_train[train_idx]
    X_val_raw = X_pool_train[val_idx]
    y_val = y_pool_train[val_idx]
    X_test_raw = X_pool_test[test_idx]
    y_test = y_pool_test[test_idx]

    pca = PCA(n_components=pca_dim, random_state=seed)
    X_train_clean = pca.fit_transform(X_train_raw).astype(np.float32)
    X_val = pca.transform(X_val_raw).astype(np.float32)
    X_test = pca.transform(X_test_raw).astype(np.float32)
    explained_var = float(np.sum(pca.explained_variance_ratio_))

    if feature_noise > 0.0:
        rng = np.random.default_rng(seed + 10_000)
        X_train = (X_train_clean + rng.normal(0.0, feature_noise, size=X_train_clean.shape)).astype(
            np.float32
        )
        X_val = (X_val + rng.normal(0.0, feature_noise, size=X_val.shape)).astype(np.float32)
        X_test = (X_test + rng.normal(0.0, feature_noise, size=X_test.shape)).astype(np.float32)
    else:
        X_train = X_train_clean.copy()

    labeled_idx = sample_balanced_labeled_indices(
        y_train=y_train,
        n_labeled=n_labeled,
        seed=seed + 4_000,
    )

    return DatasetSplit(
        X_train=X_train,
        y_train=y_train,
        labeled_idx=labeled_idx,
        X_val=X_val,
        y_val=y_val,
        X_test=X_test,
        y_test=y_test,
        num_classes=10,
        X_train_clean=X_train_clean,
        metadata={
            "dataset": "fashion_mnist",
            "n_train": int(len(X_train)),
            "n_val": int(len(X_val)),
            "n_test": int(len(X_test)),
            "n_labeled": int(len(labeled_idx)),
            "pca_dim": int(pca_dim),
            "pca_explained_variance_ratio": explained_var,
            "noise": float(feature_noise),
            "seed": int(seed),
            "preprocessing": f"pixels/255.0 -> train-only PCA({pca_dim})",
        },
    )
