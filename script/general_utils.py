"""Shared reproducibility, metric, and checkpoint helpers."""

import os
import random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    f1_score,
    matthews_corrcoef,
    mean_absolute_error,
    mean_squared_error,
    precision_score,
    recall_score,
    r2_score,
    roc_auc_score,
)


METRIC_NAMES = (
    "ACC",
    "Balanced_ACC",
    "Pre",
    "Recall",
    "F1_Score",
    "AUC_ROC",
    "AUC_PR",
    "MCC",
)

REGRESSION_METRIC_NAMES = (
    "MAE",
    "RMSE",
    "R2",
    "Pearson",
)


def set_seed(seed: int = 42, deterministic: bool = False) -> None:
    """Seed Python, NumPy, and PyTorch.

    ``deterministic=True`` trades performance for more reproducible CUDA
    behavior. Some third-party GPU kernels may still be nondeterministic.
    """
    os.environ["PYTHONHASHSEED"] = str(seed)
    if deterministic:
        os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(deterministic)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = deterministic
        torch.backends.cudnn.benchmark = not deterministic
        if deterministic:
            torch.backends.cuda.matmul.allow_tf32 = False
            torch.backends.cudnn.allow_tf32 = False


def seed_worker(worker_id: int) -> None:
    """Seed NumPy and Python RNGs inside a DataLoader worker."""
    del worker_id
    worker_seed = torch.initial_seed() % (2**32)
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def compute_metrics(y_true, y_pred, y_prob):
    """Compute binary classification metrics without premature rounding."""
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_prob = np.asarray(y_prob)
    if not (len(y_true) == len(y_pred) == len(y_prob)):
        raise ValueError("y_true, y_pred, and y_prob must have equal lengths")
    if len(y_true) == 0:
        raise ValueError("Metrics cannot be computed for an empty dataset")

    acc = accuracy_score(y_true, y_pred)
    balanced_acc = balanced_accuracy_score(y_true, y_pred)
    pre = precision_score(y_true, y_pred, zero_division=0)
    f1 = f1_score(y_true, y_pred, zero_division=0)
    recall = recall_score(y_true, y_pred, zero_division=0)
    if np.unique(y_true).size == 2:
        auc_roc = roc_auc_score(y_true, y_prob)
        auc_pr = average_precision_score(y_true, y_prob)
    else:
        auc_roc = float("nan")
        auc_pr = float("nan")
    mcc = matthews_corrcoef(y_true, y_pred)

    return {
        "ACC": float(acc),
        "Balanced_ACC": float(balanced_acc),
        "Pre": float(pre),
        "Recall": float(recall),
        "F1_Score": float(f1),
        "AUC_ROC": float(auc_roc),
        "AUC_PR": float(auc_pr),
        "MCC": float(mcc),
    }


def compute_regression_metrics(y_true, y_pred):
    """Compute regression metrics with defined behavior for tiny datasets."""
    y_true = np.asarray(y_true, dtype=np.float64)
    y_pred = np.asarray(y_pred, dtype=np.float64)
    if y_true.shape != y_pred.shape:
        raise ValueError("y_true and y_pred must have the same shape")
    if y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("Regression metrics require non-empty 1D inputs")
    if not np.isfinite(y_true).all() or not np.isfinite(y_pred).all():
        raise ValueError("Regression metrics require finite values")

    mse = mean_squared_error(y_true, y_pred)
    r2 = r2_score(y_true, y_pred) if y_true.size >= 2 else float("nan")
    if y_true.size < 2 or np.std(y_true) == 0 or np.std(y_pred) == 0:
        pearson = float("nan")
    else:
        pearson = float(np.corrcoef(y_true, y_pred)[0, 1])
    return {
        "MAE": float(mean_absolute_error(y_true, y_pred)),
        "RMSE": float(np.sqrt(mse)),
        "R2": float(r2),
        "Pearson": pearson,
    }


def save_model(model: torch.nn.Module, path) -> Path:
    """Atomically save a model state dict and return its resolved path."""
    path = Path(path).expanduser().resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(model.state_dict(), temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def migrate_shared_graphormer_state_dict(model, state_dict):
    """Expand a legacy shared Graphormer into independent 2D/3D branches.

    Older checkpoints store the graph encoder under ``graphormer.*``. Current
    models use ``graphormer_2d.*`` and ``graphormer_3d.*``. For every graph key
    expected by the current model, copy the matching legacy tensor. Shared
    encoder tensors are consequently duplicated, while modality-specific
    embedding and attention-bias tensors go only to their matching branch.
    """
    legacy_prefix = "graphormer."
    split_prefixes = ("graphormer_2d.", "graphormer_3d.")
    has_legacy_graphormer = any(key.startswith(legacy_prefix) for key in state_dict)
    expected_state = model.state_dict()
    expects_split_graphormers = any(
        key.startswith(split_prefixes) for key in expected_state
    )
    if not has_legacy_graphormer or not expects_split_graphormers:
        return state_dict

    migrated = {
        key: value
        for key, value in state_dict.items()
        if not key.startswith(legacy_prefix)
    }
    for expected_key in expected_state:
        for split_prefix in split_prefixes:
            if not expected_key.startswith(split_prefix):
                continue
            suffix = expected_key[len(split_prefix) :]
            legacy_key = legacy_prefix + suffix
            if legacy_key in state_dict:
                migrated[expected_key] = state_dict[legacy_key]
            break
    return migrated


def load_model(model: torch.nn.Module, path, device):
    """Load a state-dict checkpoint, migrating the former shared graph trunk."""
    state_dict = torch.load(path, map_location=device, weights_only=True)
    state_dict = migrate_shared_graphormer_state_dict(model, state_dict)
    model.load_state_dict(state_dict)
    return model
