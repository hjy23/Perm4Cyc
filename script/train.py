"""Train a reproducible MCPerm cross-validation ensemble with a holdout test."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import platform
import random
import re
import shutil
import sys
from datetime import datetime
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import yaml
from loguru import logger
from sklearn.model_selection import KFold, StratifiedKFold
from sklearn.utils.class_weight import compute_class_weight
from torch.nn import CrossEntropyLoss, MSELoss
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader, Subset
try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    # Evaluation reuses data/model helpers from this module but does not need
    # TensorBoard. Keep that path available in minimal inference environments.
    SummaryWriter = None


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.dataset import CyclicPeptideDataset
from script.general_utils import (
    METRIC_NAMES,
    REGRESSION_METRIC_NAMES,
    compute_metrics,
    compute_regression_metrics,
    load_model,
    save_model,
    seed_worker,
    set_seed,
)
from script.model import (
    CONTRASTIVE_COMPONENT_NAMES,
    GraphormerConfig,
    GraphormerModelForCL,
    REGRESSION_INTRA_MODES,
    is_contrastive_learning_active,
)
from utils.graph_algorithms import backend_name as graph_backend_name
try:
    from utils.preprocess_molecules import process_one
except ModuleNotFoundError as exc:
    if exc.name != "rdkit" and not str(exc.name).startswith("rdkit."):
        raise
    # Loading an existing feature cache does not require RDKit. Cache creation
    # checks this explicitly below and reports the missing dependency.
    process_one = None


CACHE_VERSION = 5
TRAINING_STATE_VERSION = 1
LR_SCHEDULERS = {"cosine", "none"}
CONFORMER_POOLING_MODES = {"single", "mean", "attention"}
GRAPH_2D_MODELS = {"graphormer", "graphgps"}
GRAPH_3D_MODELS = {"graphormer", "graphgps", "torchmd_et"}
CL_LOSS_REDUCTIONS = {"legacy", "mean"}
CL_CROSS_MODAL_SCOPES = {"all", "positive"}
CL_REGRESSION_INTRA_MODES = REGRESSION_INTRA_MODES
CONFIG_FIELDS = {
    "experiment": {
        "name": "experiment_name",
        "seed": "seed",
        "deterministic": "deterministic",
    },
    "task": {
        "type": "task_type",
        "classification_target": "classification_target",
        "regression_target": "regression_target",
    },
    "modalities": {
        "sequence": "sequence_enabled",
        "graph_2d": "graph_2d_enabled",
        "graph_3d": "graph_3d_enabled",
        "helm": "helm_enabled",
    },
    "language_model": {
        "model_name": "model_name",
        "revision": "model_revision",
        "tokenizer_name": "tokenizer_name",
        "trust_remote_code": "trust_remote_code",
        "use_safetensors": "use_safetensors",
    },
    "helm_model": {
        "column": "helm_column",
        "model_name": "helm_model_name",
        "revision": "helm_model_revision",
        "tokenizer_name": "helm_tokenizer_name",
        "max_len": "helm_max_len",
        "trust_remote_code": "helm_trust_remote_code",
        "use_safetensors": "helm_use_safetensors",
        "freeze_encoder": "helm_freeze_encoder",
    },
    "data": {
        "train_csv_path": "train_csv_path",
        "test_csv_path": "test_csv_path",
        "feature_csv_path": "feature_csv_path",
        "conformer_dir": "conformer_dir",
        "cache_path": "cache_path",
        "rebuild_cache": "rebuild_cache",
        "strict_preprocessing": "strict_preprocessing",
        "max_conformers": "max_conformers",
    },
    "training": {
        "num_epochs": "num_epochs",
        "batch_size": "batch_size",
        "learning_rate": "learning_rate",
        "lr_scheduler": "lr_scheduler",
        "min_learning_rate": "min_learning_rate",
        "weight_decay": "weight_decay",
        "max_grad_norm": "max_grad_norm",
        "patience": "patience",
        "min_delta": "min_delta",
        "num_folds": "num_folds",
        "fold": "fold",
        "num_workers": "num_workers",
        "device": "device",
        "amp": "amp",
        "log_every": "log_every",
    },
    "model": {
        "max_len": "max_len",
        "gnn_hidden_size": "gnn_hidden_size",
        "graph_2d_model": "graph_2d_model",
        "graph_3d_model": "graph_3d_model",
        "graph_num_layers": "graph_num_layers",
        "graph_num_heads": "graph_num_heads",
        "graph_intermediate_size": "graph_intermediate_size",
        "graph_dropout": "graph_dropout",
        "torchmd_num_rbf": "torchmd_num_rbf",
        "torchmd_cutoff_lower": "torchmd_cutoff_lower",
        "torchmd_cutoff_upper": "torchmd_cutoff_upper",
        "torchmd_max_neighbors": "torchmd_max_neighbors",
        "torchmd_max_z": "torchmd_max_z",
        "train_max_atoms": "train_max_atoms",
        "max_degree": "max_degree",
        "multi_hop_max_dist": "multi_hop_max_dist",
        "max_spd": "max_spd",
        "cl_enabled": "cl_enabled",
        "cl_intra_enabled": "cl_intra_enabled",
        "cl_cross_enabled": "cl_cross_enabled",
        "cl_projection_dim": "cl_projection_dim",
        "cl_temperature": "cl_temperature",
        "cl_loss_weight": "cl_loss_weight",
        "cl_loss_reduction": "cl_loss_reduction",
        "cl_cross_modal_scope": "cl_cross_modal_scope",
        "cl_intra_weight": "cl_intra_weight",
        "cl_cross_weight": "cl_cross_weight",
        "cl_regression_target_scale": "cl_regression_target_scale",
        "cl_regression_label_temperature": "cl_regression_label_temperature",
        "cl_regression_intra_mode": "cl_regression_intra_mode",
        "cl_regression_threshold": "cl_regression_threshold",
        "cl_regression_continuous_weight": "cl_regression_continuous_weight",
        "cl_regression_threshold_weight": "cl_regression_threshold_weight",
        "conformer_pooling": "conformer_pooling",
        "conformer_attention_hidden_size": "conformer_attention_hidden_size",
    },
    "output": {
        "runs_dir": "runs_dir",
        "backup_code": "backup_code",
    },
    "logging": {
        "level": "log_level",
        "rotation": "log_rotation",
        "retention": "log_retention",
    },
}

# Defaults are used only when reading configs written before these keys were
# introduced. New runs write every field into config_resolved.yaml. Keeping the
# legacy default continuous-only preserves old checkpoint behavior.
OPTIONAL_CONFIG_DEFAULTS = {
    "model": {
        "graph_2d_model": "graphormer",
        "graph_3d_model": "graphormer",
        "graph_num_layers": 4,
        "graph_num_heads": 8,
        "graph_intermediate_size": 768,
        "graph_dropout": 0.1,
        "torchmd_num_rbf": 50,
        "torchmd_cutoff_lower": 0.0,
        "torchmd_cutoff_upper": 5.0,
        "torchmd_max_neighbors": 64,
        "torchmd_max_z": 120,
        "cl_regression_intra_mode": "continuous",
        "cl_regression_threshold": -5.5,
        "cl_regression_continuous_weight": 1.0,
        "cl_regression_threshold_weight": 0.25,
    }
}

PATH_ATTRIBUTES = {
    "train_csv_path",
    "test_csv_path",
    "feature_csv_path",
    "conformer_dir",
    "cache_path",
    "runs_dir",
}
SOURCE_SNAPSHOT_DIRECTORIES = ("script", "utils", "tests")
SOURCE_SNAPSHOT_ROOT_FILES = (
    ".gitattributes",
    ".gitignore",
    "config.yaml",
    "environment.yml",
    "LICENSE",
    "README.md",
    "run_train.sh",
)
SOURCE_SNAPSHOT_SUFFIXES = {
    ".json",
    ".md",
    ".py",
    ".pyx",
    ".sh",
    ".toml",
    ".txt",
    ".yaml",
    ".yml",
}
SOURCE_SNAPSHOT_EXCLUDED_DIRECTORIES = {
    ".git",
    ".idea",
    ".mypy_cache",
    ".pytest_cache",
    "__pycache__",
    "checkpoints",
    "logs",
    "results",
    "runs",
}


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def positive_float(value: str) -> float:
    parsed = float(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def nonnegative_float(value: str) -> float:
    parsed = float(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def _load_yaml_config(config_path: Path) -> Mapping[str, object]:
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file does not exist: {config_path}")
    with config_path.open("r", encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    if not isinstance(config, Mapping):
        raise ValueError("The YAML root must be a mapping")

    # ``config_resolved.yaml`` adds runtime metadata and can also be reused by
    # the evaluation script.
    unknown_sections = set(config).difference({*CONFIG_FIELDS, "runtime"})
    if unknown_sections:
        raise ValueError(f"Unknown config section(s): {sorted(unknown_sections)}")
    for section_name, fields in CONFIG_FIELDS.items():
        section = config.get(section_name)
        if not isinstance(section, Mapping):
            raise ValueError(f"Config section '{section_name}' must be a mapping")
        optional_fields = set(OPTIONAL_CONFIG_DEFAULTS.get(section_name, {}))
        missing = set(fields).difference(section).difference(optional_fields)
        unknown = set(section).difference(fields)
        if missing:
            raise ValueError(
                f"Config section '{section_name}' is missing: {sorted(missing)}"
            )
        if unknown:
            raise ValueError(
                f"Config section '{section_name}' has unknown keys: {sorted(unknown)}"
            )
    return config


def _resolve_path(value, base_dir: Path):
    if value is None:
        return None
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = base_dir / path
    return path.resolve()


def _resolve_local_artifact(value: str, base_dir: Path) -> str:
    """Resolve an existing local model/tokenizer directory, preserving Hub IDs."""
    candidate = _resolve_path(value, base_dir)
    return str(candidate) if candidate.is_dir() else value


def build_args_from_config(
    config_path: Path,
    overrides: Mapping[str, object] | None = None,
) -> argparse.Namespace:
    """Load, flatten, and resolve a validated training configuration."""
    config_path = config_path.expanduser().resolve()
    config = _load_yaml_config(config_path)
    values = {}
    for section_name, fields in CONFIG_FIELDS.items():
        section = config[section_name]
        for key, attribute in fields.items():
            if key in section:
                values[attribute] = section[key]
            else:
                values[attribute] = OPTIONAL_CONFIG_DEFAULTS[section_name][key]

    runtime = config.get("runtime")
    if isinstance(runtime, Mapping) and runtime.get("resolved_cache_path"):
        values["cache_path"] = runtime["resolved_cache_path"]
    overrides = dict(overrides or {})
    for attribute, value in overrides.items():
        if value is not None:
            values[attribute] = value

    if values["helm_model_name"] is not None:
        values["helm_model_name"] = _resolve_local_artifact(
            str(values["helm_model_name"]), config_path.parent
        )
    if values["helm_tokenizer_name"] is None:
        values["helm_tokenizer_name"] = values["helm_model_name"]
    else:
        values["helm_tokenizer_name"] = _resolve_local_artifact(
            str(values["helm_tokenizer_name"]), config_path.parent
        )

    values["task_type"] = str(values["task_type"]).strip().lower()
    values["target_column"] = (
        values["classification_target"]
        if values["task_type"] == "classification"
        else values["regression_target"]
    )

    for attribute in PATH_ATTRIBUTES:
        values[attribute] = _resolve_path(values[attribute], config_path.parent)

    values["model_name"] = _resolve_local_artifact(
        str(values["model_name"]), config_path.parent
    )
    values["tokenizer_name"] = (
        values["model_name"]
        if values["tokenizer_name"] is None
        else _resolve_local_artifact(
            str(values["tokenizer_name"]), config_path.parent
        )
    )

    values["config_path"] = config_path
    values["source_runtime"] = dict(runtime) if isinstance(runtime, Mapping) else {}
    values["resume_run"] = None
    return argparse.Namespace(**values)


def validate_config_args(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
) -> None:
    positive_integer_fields = (
        "num_epochs",
        "batch_size",
        "patience",
        "num_folds",
        "max_len",
        "gnn_hidden_size",
        "graph_num_layers",
        "graph_num_heads",
        "graph_intermediate_size",
        "torchmd_num_rbf",
        "torchmd_max_neighbors",
        "torchmd_max_z",
        "train_max_atoms",
        "max_degree",
        "multi_hop_max_dist",
        "max_spd",
        "cl_projection_dim",
        "helm_max_len",
        "log_every",
        "max_conformers",
        "conformer_attention_hidden_size",
    )
    for field in positive_integer_fields:
        value = getattr(args, field)
        if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
            parser.error(f"'{field}' must be a positive integer")
    if isinstance(args.num_workers, bool) or not isinstance(args.num_workers, int):
        parser.error("'num_workers' must be an integer")
    if args.num_workers < 0:
        parser.error("'num_workers' must be zero or greater")
    for field in (
        "learning_rate",
        "max_grad_norm",
        "cl_temperature",
        "cl_regression_label_temperature",
        "cl_regression_continuous_weight",
        "cl_regression_threshold_weight",
    ):
        value = getattr(args, field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
            or value <= 0
        ):
            parser.error(f"'{field}' must be greater than zero")
    for field in (
        "weight_decay",
        "min_delta",
        "cl_loss_weight",
        "min_learning_rate",
        "cl_intra_weight",
        "cl_cross_weight",
    ):
        value = getattr(args, field)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or value < 0:
            parser.error(f"'{field}' must be zero or greater")
    args.graph_2d_model = str(args.graph_2d_model).strip().lower()
    if args.graph_2d_model not in GRAPH_2D_MODELS:
        parser.error(
            "'model.graph_2d_model' must be one of "
            f"{sorted(GRAPH_2D_MODELS)}"
        )
    args.graph_3d_model = str(args.graph_3d_model).strip().lower()
    if args.graph_3d_model not in GRAPH_3D_MODELS:
        parser.error(
            "'model.graph_3d_model' must be one of "
            f"{sorted(GRAPH_3D_MODELS)}"
        )
    if (
        isinstance(args.graph_dropout, bool)
        or not isinstance(args.graph_dropout, (int, float))
        or not math.isfinite(float(args.graph_dropout))
        or not 0 <= args.graph_dropout < 1
    ):
        parser.error("'model.graph_dropout' must be in [0, 1)")
    args.graph_dropout = float(args.graph_dropout)
    for field in ("torchmd_cutoff_lower", "torchmd_cutoff_upper"):
        value = getattr(args, field)
        if (
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            or not math.isfinite(float(value))
        ):
            parser.error(f"'model.{field}' must be a finite number")
        setattr(args, field, float(value))
    if args.torchmd_cutoff_lower < 0:
        parser.error("'model.torchmd_cutoff_lower' must be zero or greater")
    if args.torchmd_cutoff_upper <= args.torchmd_cutoff_lower:
        parser.error(
            "'model.torchmd_cutoff_upper' must exceed torchmd_cutoff_lower"
        )
    args.lr_scheduler = str(args.lr_scheduler).strip().lower()
    if args.lr_scheduler not in LR_SCHEDULERS:
        parser.error(
            f"'training.lr_scheduler' must be one of {sorted(LR_SCHEDULERS)}"
        )
    if args.min_learning_rate > args.learning_rate:
        parser.error(
            "'training.min_learning_rate' cannot exceed "
            "'training.learning_rate'"
        )
    args.conformer_pooling = str(args.conformer_pooling).strip().lower()
    if args.conformer_pooling not in CONFORMER_POOLING_MODES:
        parser.error(
            "'model.conformer_pooling' must be one of "
            f"{sorted(CONFORMER_POOLING_MODES)}"
        )
    args.cl_loss_reduction = str(args.cl_loss_reduction).strip().lower()
    if args.cl_loss_reduction not in CL_LOSS_REDUCTIONS:
        parser.error(
            "'model.cl_loss_reduction' must be one of "
            f"{sorted(CL_LOSS_REDUCTIONS)}"
        )
    args.cl_cross_modal_scope = str(args.cl_cross_modal_scope).strip().lower()
    if args.cl_cross_modal_scope not in CL_CROSS_MODAL_SCOPES:
        parser.error(
            "'model.cl_cross_modal_scope' must be one of "
            f"{sorted(CL_CROSS_MODAL_SCOPES)}"
        )
    args.cl_regression_intra_mode = str(
        args.cl_regression_intra_mode
    ).strip().lower()
    if args.cl_regression_intra_mode not in CL_REGRESSION_INTRA_MODES:
        parser.error(
            "'model.cl_regression_intra_mode' must be one of "
            f"{sorted(CL_REGRESSION_INTRA_MODES)}"
        )
    if (
        isinstance(args.cl_regression_threshold, bool)
        or not isinstance(args.cl_regression_threshold, (int, float))
        or not math.isfinite(float(args.cl_regression_threshold))
    ):
        parser.error("'model.cl_regression_threshold' must be a finite number")
    args.cl_regression_threshold = float(args.cl_regression_threshold)
    if isinstance(args.cl_regression_target_scale, str):
        normalized_target_scale = args.cl_regression_target_scale.strip().lower()
        if normalized_target_scale == "auto":
            args.cl_regression_target_scale = normalized_target_scale
        else:
            try:
                args.cl_regression_target_scale = float(normalized_target_scale)
            except ValueError:
                parser.error(
                    "'model.cl_regression_target_scale' must be 'auto' or "
                    "a positive number"
                )
    if (
        isinstance(args.cl_regression_target_scale, bool)
        or not isinstance(args.cl_regression_target_scale, (int, float, str))
        or (
            isinstance(args.cl_regression_target_scale, (int, float))
            and (
                not math.isfinite(float(args.cl_regression_target_scale))
                or args.cl_regression_target_scale <= 0
            )
        )
    ):
        parser.error(
            "'model.cl_regression_target_scale' must be 'auto' or a positive "
            "number"
        )
    if isinstance(args.cl_regression_target_scale, (int, float)):
        args.cl_regression_target_scale = float(args.cl_regression_target_scale)
    active_modality_count = sum(
        (
            args.sequence_enabled,
            args.graph_2d_enabled,
            args.graph_3d_enabled,
            args.helm_enabled,
        )
    )
    contrastive_is_active = is_contrastive_learning_active(
        enabled=args.cl_enabled,
        intra_enabled=args.cl_intra_enabled,
        cross_enabled=args.cl_cross_enabled,
        loss_weight=args.cl_loss_weight,
        task_type=args.task_type,
        modality_count=active_modality_count,
        intra_weight=args.cl_intra_weight,
        cross_weight=args.cl_cross_weight,
    )
    if args.cl_enabled and args.cl_loss_weight > 0 and not contrastive_is_active:
        parser.error(
            "The selected task/modalities cannot form an active contrastive "
            "objective with the configured family switches and weights"
        )
    if args.fold is not None and (
        isinstance(args.fold, bool) or not isinstance(args.fold, int) or args.fold <= 0
    ):
        parser.error("'fold' must be null or a positive integer")
    if args.fold is not None and args.fold > args.num_folds:
        parser.error("'fold' cannot be greater than 'num_folds'")
    if args.num_folds < 2:
        parser.error("'num_folds' must be at least 2")
    if args.gnn_hidden_size % args.graph_num_heads != 0:
        parser.error(
            "'model.gnn_hidden_size' must be divisible by "
            "'model.graph_num_heads'"
        )
    graphgps_is_active = (
        args.graph_2d_enabled and args.graph_2d_model == "graphgps"
    ) or (
        args.graph_3d_enabled and args.graph_3d_model == "graphgps"
    )
    if graphgps_is_active and args.max_spd < 3:
        parser.error(
            "GraphGPS reconstructs direct bonds from spatial_pos; "
            "'model.max_spd' must be at least 3"
        )
    for field in (
        "deterministic",
        "rebuild_cache",
        "strict_preprocessing",
        "trust_remote_code",
        "cl_enabled",
        "cl_intra_enabled",
        "cl_cross_enabled",
        "sequence_enabled",
        "graph_2d_enabled",
        "graph_3d_enabled",
        "helm_enabled",
        "helm_trust_remote_code",
        "helm_freeze_encoder",
        "amp",
        "backup_code",
    ):
        if not isinstance(getattr(args, field), bool):
            parser.error(f"'{field}' must be true or false")
    if not any(
        (
            args.sequence_enabled,
            args.graph_2d_enabled,
            args.graph_3d_enabled,
            args.helm_enabled,
        )
    ):
        parser.error("At least one entry in 'modalities' must be true")
    if not isinstance(args.experiment_name, str) or not args.experiment_name.strip():
        parser.error("'experiment.name' must be a non-empty string")
    if args.task_type not in {"classification", "regression"}:
        parser.error("'task.type' must be 'classification' or 'regression'")
    for field in ("classification_target", "regression_target"):
        value = getattr(args, field)
        if not isinstance(value, str) or not value.strip():
            parser.error(f"'task.{field}' must be a non-empty string")
        setattr(args, field, value.strip())
    args.target_column = (
        args.classification_target
        if args.task_type == "classification"
        else args.regression_target
    )
    if args.target_column == "SMILES":
        parser.error("The task target column cannot be 'SMILES'")
    if args.train_csv_path == args.test_csv_path:
        parser.error("Training and test CSV paths must be different")
    if isinstance(args.seed, bool) or not isinstance(args.seed, int):
        parser.error("'experiment.seed' must be an integer")
    if not isinstance(args.device, str) or not args.device.strip():
        parser.error("'training.device' must be a non-empty string")
    if args.sequence_enabled:
        if not isinstance(args.model_name, str) or not args.model_name.strip():
            parser.error("'language_model.model_name' must be a non-empty string")
        if args.model_revision is not None and not isinstance(
            args.model_revision, str
        ):
            parser.error(
                "'language_model.revision' must be null or a string"
            )
        if not isinstance(args.tokenizer_name, str) or not args.tokenizer_name.strip():
            parser.error("'language_model.tokenizer_name' must resolve to a name")
        if args.use_safetensors is not None and not isinstance(
            args.use_safetensors, bool
        ):
            parser.error(
                "'language_model.use_safetensors' must be null, true, or false"
            )
    if args.helm_enabled:
        helm_text_fields = {
            "helm_column": "column",
            "helm_model_name": "model_name",
            "helm_tokenizer_name": "tokenizer_name",
        }
        for field, config_key in helm_text_fields.items():
            value = getattr(args, field)
            if not isinstance(value, str) or not value.strip():
                parser.error(
                    f"'helm_model.{config_key}' must be a non-empty string"
                )
            setattr(args, field, value.strip())
        if args.helm_column in {"SMILES", args.target_column}:
            parser.error(
                "'helm_model.column' must differ from SMILES and the task target"
            )
        if not args.helm_freeze_encoder:
            parser.error(
                "HELM-BERT is a fixed feature encoder; "
                "'helm_model.freeze_encoder' must be true"
            )
    if args.helm_model_revision is not None and not isinstance(
        args.helm_model_revision, str
    ):
        parser.error("'helm_model.revision' must be null or a string")
    if args.helm_use_safetensors is not None and not isinstance(
        args.helm_use_safetensors, bool
    ):
        parser.error("'helm_model.use_safetensors' must be null, true, or false")
    args.log_level = str(args.log_level).upper()
    try:
        logger.level(args.log_level)
    except ValueError:
        parser.error(f"Unknown logging level: {args.log_level}")


def get_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train MCPerm using config.yaml with optional key overrides."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help=(
            "Training YAML file. Defaults to <resume-run>/config_resolved.yaml "
            "when resuming, otherwise project-root config.yaml."
        ),
    )
    parser.add_argument(
        "--resume-run",
        type=Path,
        help="Existing run directory to continue in place.",
    )
    parser.add_argument("--run-name", dest="experiment_name")
    parser.add_argument(
        "--task-type", choices=("classification", "regression")
    )
    parser.add_argument("--classification-target")
    parser.add_argument("--regression-target")
    parser.add_argument("--device")
    parser.add_argument("--fold", type=positive_int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--num-epochs", type=positive_int)
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--learning-rate", type=positive_float)
    parser.add_argument("--lr-scheduler", choices=sorted(LR_SCHEDULERS))
    parser.add_argument("--min-learning-rate", type=nonnegative_float)
    parser.add_argument("--num-workers", type=int)
    parser.add_argument("--model-name")
    parser.add_argument("--tokenizer-name")
    parser.add_argument("--model-revision")
    parser.add_argument(
        "--sequence-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--graph-2d-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--graph-3d-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--graph-2d-model", choices=sorted(GRAPH_2D_MODELS))
    parser.add_argument("--graph-3d-model", choices=sorted(GRAPH_3D_MODELS))
    parser.add_argument("--graph-num-layers", type=positive_int)
    parser.add_argument("--graph-num-heads", type=positive_int)
    parser.add_argument("--graph-intermediate-size", type=positive_int)
    parser.add_argument("--graph-dropout", type=nonnegative_float)
    parser.add_argument("--torchmd-num-rbf", type=positive_int)
    parser.add_argument("--torchmd-cutoff-lower", type=nonnegative_float)
    parser.add_argument("--torchmd-cutoff-upper", type=positive_float)
    parser.add_argument("--torchmd-max-neighbors", type=positive_int)
    parser.add_argument("--torchmd-max-z", type=positive_int)
    parser.add_argument(
        "--trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--helm-enabled",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--helm-column")
    parser.add_argument("--helm-model-name")
    parser.add_argument("--helm-tokenizer-name")
    parser.add_argument("--helm-model-revision")
    parser.add_argument("--helm-max-len", type=positive_int)
    parser.add_argument(
        "--helm-trust-remote-code",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--helm-use-safetensors",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument("--train-csv-path", type=Path)
    parser.add_argument("--test-csv-path", type=Path)
    parser.add_argument("--feature-csv-path", type=Path)
    parser.add_argument("--conformer-dir", type=Path)
    parser.add_argument("--max-conformers", type=positive_int)
    parser.add_argument(
        "--conformer-pooling", choices=sorted(CONFORMER_POOLING_MODES)
    )
    parser.add_argument(
        "--conformer-attention-hidden-size", type=positive_int
    )
    parser.add_argument(
        "--cl-loss-reduction", choices=sorted(CL_LOSS_REDUCTIONS)
    )
    parser.add_argument(
        "--cl-cross-modal-scope", choices=sorted(CL_CROSS_MODAL_SCOPES)
    )
    parser.add_argument("--cl-regression-target-scale")
    parser.add_argument(
        "--cl-regression-label-temperature", type=positive_float
    )
    parser.add_argument(
        "--cl-regression-intra-mode",
        choices=sorted(CL_REGRESSION_INTRA_MODES),
    )
    parser.add_argument("--cl-regression-threshold", type=float)
    parser.add_argument(
        "--cl-regression-continuous-weight", type=positive_float
    )
    parser.add_argument(
        "--cl-regression-threshold-weight", type=positive_float
    )
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument("--runs-dir", type=Path)
    parser.add_argument(
        "--backup-code", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--rebuild-cache", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--strict-preprocessing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )
    parser.add_argument(
        "--deterministic", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument("--amp", action=argparse.BooleanOptionalAction, default=None)

    cli_args = parser.parse_args(argv)
    resume_run = (
        cli_args.resume_run.expanduser().resolve()
        if cli_args.resume_run is not None
        else None
    )
    if resume_run is not None and not resume_run.is_dir():
        parser.error(f"Resume run directory does not exist: {resume_run}")
    config_path = cli_args.config
    if config_path is None:
        if resume_run is None:
            config_path = PROJECT_ROOT / "config.yaml"
        else:
            config_path = resume_run / "config_resolved.yaml"

    operational_fields = {
        "config",
        "resume_run",
    }
    overrides = {
        key: value
        for key, value in vars(cli_args).items()
        if key not in operational_fields and value is not None
    }
    try:
        args = build_args_from_config(config_path, overrides)
    except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
        parser.error(str(exc))
    args.resume_run = resume_run
    if resume_run is not None:
        if cli_args.rebuild_cache is True:
            parser.error("'--rebuild-cache' cannot be used with '--resume-run'")
        args.rebuild_cache = False
    validate_config_args(args, parser)
    return args


def create_run_directory(args: argparse.Namespace) -> Path:
    """Create a unique ``<experiment>_<timestamp>_<task_type>`` directory."""
    args.runs_dir.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^\w.-]+", "_", args.experiment_name.strip()).strip("._")
    if not safe_name:
        raise ValueError("The experiment name is not usable as a directory name")

    started_at = datetime.now().astimezone()
    args.run_started_at = started_at.isoformat(timespec="seconds")
    timestamp = started_at.strftime("%Y%m%d_%H%M%S")
    base_name = f"{safe_name}_{timestamp}"
    for suffix in range(1_000):
        unique_suffix = "" if suffix == 0 else f"_{suffix:02d}"
        directory_name = f"{base_name}{unique_suffix}_{args.task_type}"
        run_dir = args.runs_dir / directory_name
        try:
            run_dir.mkdir(exist_ok=False)
            break
        except FileExistsError:
            continue
    else:
        raise RuntimeError(f"Cannot allocate a unique run directory in {args.runs_dir}")

    args.run_dir = run_dir.resolve()
    args.output_dir = args.run_dir / "checkpoints"
    args.log_dir = args.run_dir / "tensorboard"
    args.results_dir = args.run_dir / "results"
    args.output_dir.mkdir()
    args.log_dir.mkdir()
    args.results_dir.mkdir()
    return args.run_dir


def open_run_directory(args: argparse.Namespace) -> Path:
    """Attach runtime paths to an existing run without creating a new run."""
    run_dir = args.resume_run.expanduser().resolve()
    args.run_dir = run_dir
    args.output_dir = run_dir / "checkpoints"
    args.log_dir = run_dir / "tensorboard"
    args.results_dir = run_dir / "results"
    for directory in (args.output_dir, args.log_dir, args.results_dir):
        directory.mkdir(parents=True, exist_ok=True)

    source_runtime = getattr(args, "source_runtime", {})
    args.run_started_at = source_runtime.get(
        "started_at", datetime.now().astimezone().isoformat(timespec="seconds")
    )
    source_snapshot_dir = run_dir / "source_snapshot"
    source_manifest_path = source_snapshot_dir / "manifest.yaml"
    args.source_snapshot_dir = (
        source_snapshot_dir.resolve() if source_snapshot_dir.is_dir() else None
    )
    args.source_manifest_path = (
        source_manifest_path.resolve() if source_manifest_path.is_file() else None
    )
    args.source_snapshot_file_count = source_runtime.get(
        "source_snapshot_file_count", 0
    )
    return run_dir


def configure_logging(args: argparse.Namespace) -> Path:
    """Route Loguru records to the console and this run's log file."""
    log_path = args.run_dir / "train.log"
    log_format = (
        "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
        "<level>{level: <8}</level> | <level>{message}</level>"
    )
    logger.remove()
    logger.add(sys.stderr, level=args.log_level, format=log_format, colorize=True)
    logger.add(
        log_path,
        level=args.log_level,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        encoding="utf-8",
        rotation=args.log_rotation,
        retention=args.log_retention,
        enqueue=True,
        backtrace=True,
        diagnose=False,
    )
    return log_path


def _snapshot_destination(source_path: Path, config_path: Path) -> Path | None:
    """Map an eligible project file to its location inside the source snapshot."""
    if source_path == config_path:
        try:
            relative_path = source_path.relative_to(PROJECT_ROOT)
        except ValueError:
            return Path("external_config") / source_path.name
        if any(
            part in SOURCE_SNAPSHOT_EXCLUDED_DIRECTORIES
            for part in relative_path.parts[:-1]
        ):
            return Path("external_config") / source_path.name
        return relative_path

    try:
        relative_path = source_path.relative_to(PROJECT_ROOT)
    except ValueError:
        return None
    if any(
        part in SOURCE_SNAPSHOT_EXCLUDED_DIRECTORIES
        for part in relative_path.parts[:-1]
    ):
        return None
    return relative_path


def _source_snapshot_files(config_path: Path) -> List[Tuple[Path, Path]]:
    """Return deterministic ``(snapshot_path, source_path)`` pairs."""
    candidates: Dict[Path, Path] = {}

    for filename in SOURCE_SNAPSHOT_ROOT_FILES:
        source_path = PROJECT_ROOT / filename
        if source_path.is_file():
            candidates[Path(filename)] = source_path

    for directory_name in SOURCE_SNAPSHOT_DIRECTORIES:
        source_directory = PROJECT_ROOT / directory_name
        if not source_directory.is_dir():
            continue
        for source_path in source_directory.rglob("*"):
            if not source_path.is_file():
                continue
            if source_path.suffix.lower() not in SOURCE_SNAPSHOT_SUFFIXES:
                continue
            destination = _snapshot_destination(source_path, config_path)
            if destination is not None:
                candidates[destination] = source_path

    destination = _snapshot_destination(config_path, config_path)
    if destination is not None:
        candidates[destination] = config_path

    return sorted(candidates.items(), key=lambda item: item[0].as_posix())


def backup_source_code(args: argparse.Namespace) -> Path | None:
    """Copy training-related source files and a hash manifest into this run."""
    args.source_snapshot_dir = None
    args.source_manifest_path = None
    args.source_snapshot_file_count = 0
    if not args.backup_code:
        logger.info("Source-code snapshot disabled by configuration")
        return None

    snapshot_dir = args.run_dir / "source_snapshot"
    temporary_dir = args.run_dir / ".source_snapshot.tmp"
    temporary_dir.mkdir(exist_ok=False)

    manifest_files: List[Dict[str, object]] = []
    for destination, source_path in _source_snapshot_files(args.config_path):
        copied_path = temporary_dir / destination
        copied_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source_path, copied_path)
        manifest_files.append(
            {
                "path": destination.as_posix(),
                "source": str(source_path),
                "size_bytes": copied_path.stat().st_size,
                "sha256": sha256_file(copied_path),
            }
        )

    manifest_path = temporary_dir / "manifest.yaml"
    with manifest_path.open("w", encoding="utf-8") as handle:
        yaml.safe_dump(
            {
                "created_at": datetime.now().astimezone().isoformat(
                    timespec="seconds"
                ),
                "project_root": str(PROJECT_ROOT),
                "source_config": str(args.config_path),
                "file_count": len(manifest_files),
                "files": manifest_files,
            },
            handle,
            allow_unicode=True,
            sort_keys=False,
        )

    temporary_dir.rename(snapshot_dir)
    args.source_snapshot_dir = snapshot_dir.resolve()
    args.source_manifest_path = (snapshot_dir / "manifest.yaml").resolve()
    args.source_snapshot_file_count = len(manifest_files)
    logger.info(
        "Backed up {} source file(s): {}",
        args.source_snapshot_file_count,
        args.source_snapshot_dir,
    )
    return args.source_snapshot_dir


def installed_package_versions() -> Dict[str, str | None]:
    """Collect relevant package versions without importing each package."""
    distributions = (
        "numpy",
        "pandas",
        "scikit-learn",
        "torch",
        "transformers",
        "rdkit",
        "loguru",
        "PyYAML",
        "pytorch-metric-learning",
    )
    result: Dict[str, str | None] = {}
    for distribution in distributions:
        try:
            result[distribution] = version(distribution)
        except PackageNotFoundError:
            result[distribution] = None
    return result


def resolved_config_dict(
    args: argparse.Namespace,
    device: torch.device,
    cache_path: Path | None,
) -> Dict[str, object]:
    """Return the effective config plus runtime details needed for auditing."""
    snapshot: Dict[str, object] = {}
    for section_name, fields in CONFIG_FIELDS.items():
        snapshot[section_name] = {
            key: str(getattr(args, attribute))
            if isinstance(getattr(args, attribute), Path)
            else getattr(args, attribute)
            for key, attribute in fields.items()
        }

    cuda_devices = []
    if torch.cuda.is_available():
        cuda_devices = [
            torch.cuda.get_device_name(index)
            for index in range(torch.cuda.device_count())
        ]
    snapshot["runtime"] = {
        "started_at": args.run_started_at,
        "source_config": str(args.config_path),
        "source_config_sha256": sha256_file(args.config_path),
        "train_csv_sha256": sha256_file(args.train_csv_path)
        if args.train_csv_path.is_file()
        else None,
        "test_csv_sha256": sha256_file(args.test_csv_path)
        if args.test_csv_path.is_file()
        else None,
        "feature_csv_sha256": sha256_file(args.feature_csv_path)
        if args.feature_csv_path.is_file()
        else None,
        "run_dir": str(args.run_dir),
        "checkpoint_dir": str(args.output_dir),
        "tensorboard_dir": str(args.log_dir),
        "results_dir": str(args.results_dir),
        "source_snapshot_dir": str(args.source_snapshot_dir)
        if getattr(args, "source_snapshot_dir", None)
        else None,
        "source_snapshot_manifest": str(args.source_manifest_path)
        if getattr(args, "source_manifest_path", None)
        else None,
        "source_snapshot_file_count": getattr(
            args, "source_snapshot_file_count", 0
        ),
        "split_strategy": "predefined_csv_holdout_then_"
        + (
            "stratified_k_fold"
            if args.task_type == "classification"
            else "k_fold"
        ),
        "holdout_split_path": str(args.holdout_split_path)
        if getattr(args, "holdout_split_path", None)
        else None,
        "training_pool_size": getattr(args, "training_pool_size", None),
        "test_sample_count": getattr(args, "test_sample_count", None),
        "resolved_cache_path": str(cache_path) if cache_path else None,
        "training_state_version": TRAINING_STATE_VERSION,
        "resolved_device": str(device),
        "python_version": platform.python_version(),
        "python_hash_seed": os.environ.get("PYTHONHASHSEED"),
        "torch_version": str(torch.__version__),
        "cuda_version": torch.version.cuda,
        "cudnn_version": torch.backends.cudnn.version(),
        "cuda_devices": cuda_devices,
        "configured_model_revision": args.model_revision,
        "resolved_model_revision": getattr(args, "resolved_model_revision", None),
        "active_model_name": args.model_name,
        "active_tokenizer_name": args.tokenizer_name,
        "tokenizer_vocab_size": getattr(args, "tokenizer_vocab_size", None),
        "tokenizer_max_token_id": getattr(args, "tokenizer_max_token_id", None),
        "active_modalities": [
            name
            for name, enabled in (
                ("sequence", args.sequence_enabled),
                ("graph_2d", args.graph_2d_enabled),
                ("graph_3d", args.graph_3d_enabled),
                ("helm", args.helm_enabled),
            )
            if enabled
        ],
        "graphormer_backbone_sharing": "independent",
        "helm_enabled": args.helm_enabled,
        "configured_helm_model_revision": args.helm_model_revision,
        "resolved_helm_model_revision": getattr(
            args, "resolved_helm_model_revision", None
        ),
        "helm_model_name": args.helm_model_name,
        "helm_tokenizer_name": args.helm_tokenizer_name,
        "helm_tokenizer_vocab_size": getattr(
            args, "helm_tokenizer_vocab_size", None
        ),
        "helm_tokenizer_max_token_id": getattr(
            args, "helm_tokenizer_max_token_id", None
        ),
        "task_type": args.task_type,
        "active_target_column": args.target_column,
        "package_versions": installed_package_versions(),
        "fold_seed_rule": "experiment.seed + zero_based_fold_index",
    }
    return snapshot


def write_resolved_config(
    args: argparse.Namespace,
    device: torch.device,
    cache_path: Path | None = None,
) -> Path:
    """Atomically write the complete effective configuration into the run."""
    output_path = args.run_dir / "config_resolved.yaml"
    temporary = output_path.with_name(f".{output_path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                resolved_config_dict(args, device, cache_path),
                handle,
                allow_unicode=True,
                sort_keys=False,
            )
        temporary.replace(output_path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return output_path


def resolve_device(requested: str) -> torch.device:
    """Resolve and validate the requested compute device."""
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")

    device = torch.device(requested)
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("A CUDA device was requested, but CUDA is unavailable")
        if device.index is not None and device.index >= torch.cuda.device_count():
            raise RuntimeError(
                f"Requested {device}, but only {torch.cuda.device_count()} "
                "CUDA device(s) are visible"
            )
    return device


def create_graphormer_config(args: argparse.Namespace) -> GraphormerConfig:
    """Build the shared graph-backbone dimensions and Graphormer settings."""
    return GraphormerConfig(
        max_degree=args.max_degree,
        multi_hop_max_dist=args.multi_hop_max_dist,
        max_spd=args.max_spd,
        hidden_size=args.gnn_hidden_size,
        num_hidden_layers=getattr(args, "graph_num_layers", 4),
        num_attention_heads=getattr(args, "graph_num_heads", 8),
        intermediate_size=getattr(args, "graph_intermediate_size", 768),
        hidden_dropout_prob=getattr(args, "graph_dropout", 0.1),
        embedding_dropout_prob=getattr(args, "graph_dropout", 0.1),
        attention_probs_dropout_prob=getattr(args, "graph_dropout", 0.1),
    )


def load_training_frame(
    csv_path: Path,
    target_column: str = "label",
    task_type: str = "classification",
    helm_enabled: bool = False,
    helm_column: str = "HELM",
) -> pd.DataFrame:
    """Read molecular representations and normalize the task target."""
    csv_path = csv_path.expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Training CSV does not exist: {csv_path}")
    if task_type not in {"classification", "regression"}:
        raise ValueError(f"Unsupported task_type: {task_type}")

    frame = pd.read_csv(csv_path)
    required_columns = {"SMILES", target_column}
    if helm_enabled:
        required_columns.add(helm_column)
    missing_columns = required_columns.difference(frame.columns)
    if missing_columns:
        raise ValueError(f"CSV is missing required columns: {sorted(missing_columns)}")

    selected_columns = ["SMILES", target_column]
    if helm_enabled:
        selected_columns.append(helm_column)
    frame = frame.loc[:, selected_columns].copy()
    rename_columns = {target_column: "target"}
    if helm_enabled:
        rename_columns[helm_column] = "helm"
    frame = frame.rename(columns=rename_columns)
    if frame.isna().any(axis=1).any():
        count = int(frame.isna().any(axis=1).sum())
        raise ValueError(
            f"CSV contains {count} row(s) with a missing required value"
        )
    frame["SMILES"] = frame["SMILES"].astype(str).str.strip()
    if frame["SMILES"].eq("").any():
        raise ValueError("CSV contains an empty SMILES value")
    if helm_enabled:
        frame["helm"] = frame["helm"].astype(str).str.strip()
        if frame["helm"].eq("").any():
            raise ValueError(f"CSV contains an empty {helm_column} value")

    numeric_targets = pd.to_numeric(frame["target"], errors="raise")
    if not np.isfinite(numeric_targets.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Target column {target_column!r} contains non-finite values")
    if task_type == "classification":
        if not numeric_targets.isin([0, 1]).all():
            invalid = sorted(
                numeric_targets.loc[~numeric_targets.isin([0, 1])]
                .unique()
                .tolist()
            )
            raise ValueError(f"Classification targets must be binary 0/1; found: {invalid}")
        frame["target"] = numeric_targets.astype("int64")
    else:
        frame["target"] = numeric_targets.astype("float32")

    duplicate_count = int(frame["SMILES"].duplicated(keep=False).sum())
    if duplicate_count:
        raise ValueError(
            f"CSV contains {duplicate_count} rows with duplicated SMILES. "
            "Deduplicate them before cross-validation to avoid train/validation leakage."
        )
    return frame.reset_index(drop=True)


def load_training_partitions(
    args: argparse.Namespace,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Load the fixed train/test CSVs and their combined training view.

    Returns ``(train_frame, test_frame, combined_frame)``. The combined frame
    is ordered as train followed by test so a shared feature cache can
    materialize one dataset while the fixed partition remains recoverable by
    SMILES after any failed feature rows are omitted.
    """
    train_frame = load_training_frame(
        args.train_csv_path,
        args.target_column,
        args.task_type,
        True,
        args.helm_column,
    )
    test_frame = load_training_frame(
        args.test_csv_path,
        args.target_column,
        args.task_type,
        True,
        args.helm_column,
    )
    overlap = sorted(set(train_frame["SMILES"]) & set(test_frame["SMILES"]))
    if overlap:
        raise ValueError(
            "Predefined train and test CSVs overlap by "
            f"{len(overlap)} SMILES; example: {overlap[0]}"
        )
    combined_frame = pd.concat(
        [train_frame, test_frame], ignore_index=True
    )
    return train_frame, test_frame, combined_frame


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def default_cache_path(args: argparse.Namespace) -> Path:
    feature_csv_path = args.feature_csv_path.expanduser().resolve()
    stem = feature_csv_path.stem
    conformer_suffix = (
        f"_conf{args.max_conformers}" if args.max_conformers > 1 else ""
    )
    filename = (
        f"{stem}_features_helm_"
        f"atom{args.train_max_atoms}_degree{args.max_degree}_"
        f"dist{args.multi_hop_max_dist}_spd{args.max_spd}"
        f"{conformer_suffix}_v{CACHE_VERSION}.pt"
    )
    # Anchor the cache beside the feature CSV, not beside train.py. This keeps
    # source snapshots and copied scripts pointed at the same shared cache.
    return feature_csv_path.parent / "cache" / filename


def load_feature_frame(csv_path: Path, helm_column: str = "HELM") -> pd.DataFrame:
    """Load the assay-union structures used to build a reusable feature cache."""
    csv_path = csv_path.expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Feature CSV does not exist: {csv_path}")
    try:
        frame = pd.read_csv(csv_path, usecols=["SMILES", helm_column])
    except ValueError as exc:
        raise ValueError(
            f"Feature CSV must contain 'SMILES' and {helm_column!r}: {csv_path}"
        ) from exc

    frame = frame.rename(columns={helm_column: "helm"})
    if frame.isna().any(axis=1).any():
        count = int(frame.isna().any(axis=1).sum())
        raise ValueError(
            f"Feature CSV contains {count} row(s) with a missing SMILES or "
            f"{helm_column} value"
        )
    frame["SMILES"] = frame["SMILES"].astype(str).str.strip()
    frame["helm"] = frame["helm"].astype(str).str.strip()
    if frame["SMILES"].eq("").any() or frame["helm"].eq("").any():
        raise ValueError("Feature CSV contains an empty SMILES or HELM value")
    duplicate_count = int(frame["SMILES"].duplicated(keep=False).sum())
    if duplicate_count:
        raise ValueError(
            f"Feature CSV contains {duplicate_count} rows with duplicated SMILES"
        )
    return frame.reset_index(drop=True)


def cache_metadata(
    args: argparse.Namespace,
    feature_frame: pd.DataFrame,
) -> Dict[str, object]:
    feature_csv_path = args.feature_csv_path.expanduser().resolve()
    metadata = {
        "cache_version": CACHE_VERSION,
        "feature_csv_path": str(feature_csv_path),
        "feature_csv_sha256": sha256_file(feature_csv_path),
        "source_rows": len(feature_frame),
        # Graph/HELM fields are shared across modality ablations whenever the
        # existing cache contains the requested capabilities.
        "helm_enabled": True,
        "helm_column": args.helm_column,
        "max_atom": args.train_max_atoms,
        "max_degree": args.max_degree,
        "multi_hop_max_dist": args.multi_hop_max_dist,
        "max_spd": args.max_spd,
    }
    if args.graph_3d_enabled:
        metadata.update(
            {
                "contains_graph_3d": True,
                "conformer_dir": str(
                    args.conformer_dir.expanduser().resolve()
                ),
                "max_conformers": args.max_conformers,
            }
        )
    return metadata


def metadata_matches(actual: Mapping[str, object], expected: Mapping[str, object]) -> bool:
    return bool(actual) and all(actual.get(key) == value for key, value in expected.items())


def read_cache_metadata(path: Path) -> Dict[str, object]:
    """Read cache metadata without initializing tokenizers or a dataset view."""
    payload = torch.load(path, map_location="cpu", weights_only=True)
    if isinstance(payload, dict) and "items" in payload:
        metadata = payload.get("metadata", {})
        return dict(metadata) if isinstance(metadata, Mapping) else {}
    return {}


def save_cache(payload: Mapping[str, object], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(dict(payload), temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()


def write_preprocessing_failures(failures: List[Dict[str, object]], cache_path: Path) -> Path:
    failure_path = cache_path.with_name(f"{cache_path.stem}_failures.csv")
    failure_path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(failures, columns=["row", "SMILES", "target", "error"]).to_csv(
        failure_path, index=False
    )
    return failure_path


def load_cached_dataset(
    args: argparse.Namespace,
    cache_path: Path,
    frame: pd.DataFrame,
) -> CyclicPeptideDataset:
    """Load shared features, select active SMILES, and attach runtime targets."""
    sample_targets = list(zip(frame["SMILES"], frame["target"]))
    dataset = CyclicPeptideDataset(
        cache_path,
        tokenizer_name=args.tokenizer_name,
        max_length=args.max_len,
        tokenizer_revision=args.model_revision,
        trust_remote_code=args.trust_remote_code,
        sequence_enabled=args.sequence_enabled,
        graph_2d_enabled=args.graph_2d_enabled,
        graph_3d_enabled=args.graph_3d_enabled,
        graph_2d_model=args.graph_2d_model,
        graph_3d_model=args.graph_3d_model,
        helm_enabled=args.helm_enabled,
        helm_tokenizer_name=args.helm_tokenizer_name,
        helm_max_length=args.helm_max_len,
        helm_tokenizer_revision=args.helm_model_revision,
        helm_trust_remote_code=args.helm_trust_remote_code,
        sample_targets=sample_targets,
        task_type=args.task_type,
    )
    # These runtime values let the model reject tokenizer/model vocabulary
    # mismatches before the first training batch reaches the embedding layer.
    args.tokenizer_vocab_size = dataset.tokenizer_vocab_size
    args.tokenizer_max_token_id = dataset.max_token_id
    args.helm_tokenizer_vocab_size = dataset.helm_tokenizer_vocab_size
    args.helm_tokenizer_max_token_id = dataset.helm_max_token_id
    return dataset


def load_or_preprocess(
    args: argparse.Namespace,
    frame: pd.DataFrame | None = None,
) -> Tuple[CyclicPeptideDataset, Path, Path]:
    """Load a matching cache or build one while preserving row alignment."""
    if frame is None:
        _, _, frame = load_training_partitions(args)
    feature_csv_path = args.feature_csv_path.expanduser().resolve()
    feature_frame = load_feature_frame(feature_csv_path, args.helm_column)
    explicit_cache_path = args.cache_path is not None
    cache_path = (args.cache_path or default_cache_path(args)).expanduser().resolve()
    expected_metadata = cache_metadata(args, feature_frame)

    if args.resume_run is not None and not cache_path.is_file():
        raise FileNotFoundError(
            "The cache recorded by the resumed run does not exist: "
            f"{cache_path}. Resume mode will not rebuild it automatically."
        )

    if cache_path.is_file() and not args.rebuild_cache:
        actual_metadata = read_cache_metadata(cache_path)
        successful_rows = int(actual_metadata.get("successful_rows", -1))
        failed_rows = int(actual_metadata.get("failed_rows", -1))
        cache_is_consistent = (
            successful_rows >= 0
            and failed_rows >= 0
            and successful_rows + failed_rows == len(feature_frame)
        )
        if metadata_matches(actual_metadata, expected_metadata) and cache_is_consistent:
            cached_dataset = load_cached_dataset(args, cache_path, frame)
            missing_requested_rows = int(
                cached_dataset.metadata.get("missing_requested_rows", 0)
            )
            if args.strict_preprocessing and missing_requested_rows:
                raise RuntimeError(
                    "The matching feature cache excludes "
                    f"{missing_requested_rows} requested training row(s). "
                    "Use --rebuild-cache after correcting the conformers."
                )
            logger.info(
                "Loading matching assay-union feature cache: {}", cache_path
            )
            if missing_requested_rows:
                logger.warning(
                    "The feature cache is missing {}/{} requested training "
                    "SMILES; those rows are excluded. Failure report: {}",
                    missing_requested_rows,
                    len(frame),
                    cache_path.with_name(f"{cache_path.stem}_failures.csv"),
                )
            if (
                not args.graph_3d_enabled
                and actual_metadata.get("contains_graph_3d", False)
            ):
                logger.info(
                    "Reusing a 3D-capable cache; 3D tensors were removed from "
                    "the active in-memory dataset"
                )
            available_max = actual_metadata.get("max_available_conformers")
            if available_max is not None:
                logger.info(
                    "Cached available conformers min/mean/max={}/{:.2f}/{}",
                    actual_metadata.get("min_available_conformers"),
                    float(
                        actual_metadata.get(
                            "mean_available_conformers", available_max
                        )
                    ),
                    available_max,
                )
            if (
                args.graph_3d_enabled
                and args.max_conformers > 1
                and available_max == 1
            ):
                logger.warning(
                    "The cache contains only one valid conformer per sample; "
                    "this run is not a multi-conformer experiment"
                )
            failure_path = cache_path.with_name(f"{cache_path.stem}_failures.csv")
            return cached_dataset, cache_path, failure_path
        if args.resume_run is not None:
            mismatched_keys = sorted(
                key
                for key, value in expected_metadata.items()
                if actual_metadata.get(key) != value
            )
            raise RuntimeError(
                "The recorded cache is incompatible with the resumed run; "
                f"mismatched metadata keys={mismatched_keys}. Resume mode will "
                "not overwrite or rebuild the cache."
            )
        if explicit_cache_path:
            mismatched_keys = sorted(
                key
                for key, value in expected_metadata.items()
                if actual_metadata.get(key) != value
            )
            if not cache_is_consistent:
                mismatched_keys.append("successful_rows/failed_rows")
            raise RuntimeError(
                "The explicit shared cache is incompatible with the current "
                f"feature inputs: {cache_path}; mismatched metadata "
                f"keys={sorted(set(mismatched_keys))}. Refusing to rebuild an "
                "explicit cache automatically because it may be shared by "
                "multiple assays. Keep feature_csv_path pointed to the All "
                "assay-union CSV, select another cache_path, or intentionally "
                "request --rebuild-cache."
            )
        logger.warning(
            "Cache metadata does not match current inputs; rebuilding: {}",
            cache_path,
        )

    if process_one is None:
        raise ModuleNotFoundError(
            "Building or rebuilding a feature cache requires the 'rdkit' "
            "package; install RDKit or reuse a matching existing cache"
        )

    conformer_dir = args.conformer_dir.expanduser().resolve()
    if args.graph_3d_enabled:
        if not conformer_dir.is_dir():
            raise FileNotFoundError(
                f"Conformer directory does not exist: {conformer_dir}"
            )
    else:
        logger.info(
            "3D modality is disabled; building cache from SMILES without "
            "reading conformer files"
        )

    logger.info(
        "Building assay-union multimodal feature cache from {} row(s): {}",
        len(feature_frame),
        cache_path,
    )
    items: List[Dict[str, object]] = []
    failures: List[Dict[str, object]] = []
    for row_number, row in enumerate(feature_frame.itertuples(index=False), start=2):
        try:
            item = process_one(
                row.SMILES,
                0,
                conformer_dir,
                args.train_max_atoms,
                args.max_degree,
                args.multi_hop_max_dist,
                args.max_spd,
                task_type="classification",
                max_conformers=args.max_conformers,
                include_3d=args.graph_3d_enabled,
            )
            # Targets are assay-specific and are attached only after the
            # requested assay view is selected from this union cache.
            item.pop("target", None)
            # HELM is tokenized independently by CyclicPeptideDataset and is
            # unrelated to SMILES/SDF graph construction. Attach it only after
            # graph preprocessing so process_one keeps its original API.
            item["helm"] = row.helm
            items.append(item)
        except Exception as exc:  # Preserve usable rows and report the exact failure.
            failures.append(
                {
                    "row": row_number,
                    "SMILES": row.SMILES,
                    "target": None,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            )
        processed = row_number - 1
        if processed % 100 == 0 or processed == len(feature_frame):
            logger.info(
                "Preprocessed {}/{} row(s); failures={}",
                processed,
                len(feature_frame),
                len(failures),
            )

    failure_path = write_preprocessing_failures(failures, cache_path)
    if not items:
        raise RuntimeError(f"No molecules were preprocessed successfully. Details: {failure_path}")

    complete_metadata = dict(expected_metadata)
    complete_metadata["successful_rows"] = len(items)
    complete_metadata["failed_rows"] = len(failures)
    complete_metadata["contains_graph_3d"] = args.graph_3d_enabled
    if args.graph_3d_enabled:
        conformer_counts = [
            int(item["conformer_mask"].sum().item()) for item in items
        ]
        complete_metadata["min_available_conformers"] = min(conformer_counts)
        complete_metadata["max_available_conformers"] = max(conformer_counts)
        complete_metadata["mean_available_conformers"] = float(
            np.mean(conformer_counts)
        )
        if (
            args.max_conformers > 1
            and complete_metadata["max_available_conformers"] == 1
        ):
            logger.warning(
                "Every processed sample contains only one valid conformer; "
                "regenerate the SDF files before treating this as a "
                "multi-conformer experiment"
            )
    save_cache({"metadata": complete_metadata, "items": items}, cache_path)
    if args.graph_3d_enabled:
        logger.info(
            "Saved {} molecule(s) to {}; failures={} ({}); "
            "available conformers min/mean/max={}/{:.2f}/{}",
            len(items),
            cache_path,
            len(failures),
            failure_path,
            complete_metadata["min_available_conformers"],
            complete_metadata["mean_available_conformers"],
            complete_metadata["max_available_conformers"],
        )
    else:
        logger.info(
            "Saved {} molecule(s) to {}; failures={} ({}); 3D fields omitted",
            len(items),
            cache_path,
            len(failures),
            failure_path,
        )
    dataset = load_cached_dataset(args, cache_path, frame)
    missing_requested_rows = int(dataset.metadata.get("missing_requested_rows", 0))
    if args.strict_preprocessing and missing_requested_rows:
        raise RuntimeError(
            "The new feature cache excludes "
            f"{missing_requested_rows} requested training row(s). "
            f"Details: {failure_path}"
        )
    return dataset, cache_path, failure_path


def validate_cross_validation(
    targets: Sequence[float | int],
    num_folds: int,
    task_type: str = "classification",
) -> None:
    if num_folds < 2:
        raise ValueError("num_folds must be at least 2")
    target_array = np.asarray(targets)
    if target_array.ndim != 1 or len(target_array) < num_folds:
        raise ValueError(
            f"Cross-validation requires at least num_folds={num_folds} samples"
        )
    if not np.isfinite(target_array.astype(np.float64)).all():
        raise ValueError("Cross-validation targets must be finite")
    if task_type == "classification":
        unique, counts = np.unique(target_array, return_counts=True)
        if set(unique.tolist()) != {0, 1}:
            raise ValueError(
                "Classification data must contain both labels 0 and 1; "
                f"found {unique.tolist()}"
            )
        smallest_class = int(counts.min())
        if smallest_class < num_folds:
            raise ValueError(
                f"The smallest class has {smallest_class} samples, "
                f"fewer than num_folds={num_folds}"
            )
    elif task_type != "regression":
        raise ValueError(f"Unsupported task_type: {task_type}")


def describe_targets(
    targets: Sequence[float | int], task_type: str
) -> Dict[str, object]:
    """Return compact target statistics suitable for logging."""
    values = np.asarray(targets)
    if task_type == "classification":
        unique, counts = np.unique(values.astype(np.int64), return_counts=True)
        return {
            "class_counts": {
                int(label): int(count) for label, count in zip(unique, counts)
            }
        }
    numeric = values.astype(np.float64)
    return {
        "min": float(numeric.min()),
        "max": float(numeric.max()),
        "mean": float(numeric.mean()),
        "std": float(numeric.std()),
    }


def predefined_split_indices(
    args: argparse.Namespace,
    dataset: CyclicPeptideDataset,
    train_frame: pd.DataFrame,
    test_frame: pd.DataFrame,
) -> Tuple[np.ndarray, np.ndarray]:
    """Map fixed train/test CSV membership onto the materialized dataset."""
    train_smiles = set(train_frame["SMILES"])
    test_smiles = set(test_frame["SMILES"])
    overlap = train_smiles & test_smiles
    if overlap:
        example = next(iter(overlap))
        raise ValueError(
            "Predefined train and test CSVs contain overlapping SMILES; "
            f"example: {example}"
        )

    training_indices = np.asarray(
        [
            index
            for index, smiles in enumerate(dataset.smiles)
            if smiles in train_smiles
        ],
        dtype=np.int64,
    )
    test_indices = np.asarray(
        [
            index
            for index, smiles in enumerate(dataset.smiles)
            if smiles in test_smiles
        ],
        dtype=np.int64,
    )
    assigned_count = len(training_indices) + len(test_indices)
    if assigned_count != len(dataset):
        raise ValueError(
            f"Predefined CSVs assign {assigned_count}/{len(dataset)} cached samples"
        )
    if not len(training_indices) or not len(test_indices):
        raise ValueError("Predefined train and test partitions must both be non-empty")

    target_dtype = np.int64 if args.task_type == "classification" else np.float64
    targets = np.asarray(dataset.targets, dtype=target_dtype)
    training_targets = targets[training_indices]
    test_targets = targets[test_indices]
    validate_cross_validation(training_targets, args.num_folds, args.task_type)
    if (
        args.task_type == "classification"
        and set(np.unique(test_targets).tolist()) != {0, 1}
    ):
        raise ValueError(
            "The predefined test CSV must contain both classification labels 0 and 1"
        )

    logger.info(
        "Predefined independent split | train_pool={} targets={} path={} | "
        "test={} targets={} path={}",
        len(training_indices),
        describe_targets(training_targets, args.task_type),
        args.train_csv_path,
        len(test_indices),
        describe_targets(test_targets, args.task_type),
        args.test_csv_path,
    )
    return training_indices, test_indices


def write_holdout_split(
    args: argparse.Namespace,
    dataset: CyclicPeptideDataset,
    training_indices: np.ndarray,
    test_indices: np.ndarray,
) -> Path:
    """Persist the exact train-pool/test membership for audit and reuse."""
    split_by_index = {
        int(index): "train_pool" for index in training_indices.tolist()
    }
    split_by_index.update({int(index): "test" for index in test_indices.tolist()})
    smiles_values = dataset.smiles
    target_values = dataset.targets
    helm_values = dataset.helm if args.helm_enabled else None
    split_path = args.results_dir / "holdout_split.csv"
    pd.DataFrame(
        [
            {
                "dataset_index": index,
                "SMILES": smiles_values[index],
                "HELM_normalized": (
                    helm_values[index] if helm_values is not None else None
                ),
                "target": target_values[index],
                "target_column": args.target_column,
                "split": split_by_index[index],
            }
            for index in range(len(dataset))
        ]
    ).to_csv(split_path, index=False)
    args.holdout_split_path = split_path.resolve()
    args.training_pool_size = len(training_indices)
    args.test_sample_count = len(test_indices)
    logger.info("Wrote holdout membership: {}", split_path)
    return split_path


def make_data_loader(
    dataset,
    args: argparse.Namespace,
    device: torch.device,
    *,
    shuffle: bool,
    seed: int,
) -> DataLoader:
    generator = torch.Generator()
    generator.manual_seed(seed)
    options = {
        "dataset": dataset,
        "batch_size": args.batch_size,
        "shuffle": shuffle,
        "num_workers": args.num_workers,
        "pin_memory": device.type == "cuda",
        "generator": generator,
    }
    if args.num_workers > 0:
        options.update(
            worker_init_fn=seed_worker,
            prefetch_factor=2,
            persistent_workers=True,
        )
    return DataLoader(**options)


def move_batch(batch: Mapping[str, object], device: torch.device) -> Dict[str, object]:
    return {
        key: value.to(device, non_blocking=device.type == "cuda")
        if torch.is_tensor(value)
        else value
        for key, value in batch.items()
    }


def task_metric_names(task_type: str) -> Tuple[str, ...]:
    if task_type == "classification":
        return METRIC_NAMES
    if task_type == "regression":
        return REGRESSION_METRIC_NAMES
    raise ValueError(f"Unsupported task_type: {task_type}")


def checkpoint_metric_name(task_type: str) -> str:
    """Return the validation metric maximized for checkpoint selection."""
    if task_type == "classification":
        return "AUC_ROC"
    if task_type == "regression":
        return "R2"
    raise ValueError(f"Unsupported task_type: {task_type}")


def create_prediction_criterion(
    task_type: str,
    device: torch.device,
    training_targets: Sequence[float | int] | None = None,
) -> torch.nn.Module:
    """Create a task-appropriate prediction loss."""
    if task_type == "regression":
        return MSELoss()
    if task_type != "classification":
        raise ValueError(f"Unsupported task_type: {task_type}")
    if training_targets is None:
        return CrossEntropyLoss()

    class_weights = compute_class_weight(
        class_weight="balanced",
        classes=np.array([0, 1]),
        y=np.asarray(training_targets, dtype=np.int64),
    )
    return CrossEntropyLoss(
        weight=torch.tensor(class_weights, dtype=torch.float32, device=device)
    )


def create_optimizer(
    model: torch.nn.Module,
    learning_rate: float,
    weight_decay: float,
) -> Tuple[AdamW, List[torch.nn.Parameter]]:
    """Build AdamW without decaying biases, normalization, or scalar terms."""
    decay_parameters: List[torch.nn.Parameter] = []
    no_decay_parameters: List[torch.nn.Parameter] = []
    trainable_parameters: List[torch.nn.Parameter] = []
    for name, parameter in model.named_parameters():
        if not parameter.requires_grad:
            continue
        trainable_parameters.append(parameter)
        if parameter.ndim <= 1 or name.endswith(".bias"):
            no_decay_parameters.append(parameter)
        else:
            decay_parameters.append(parameter)

    if not trainable_parameters:
        raise ValueError("The model does not contain trainable parameters")
    optimizer = AdamW(
        [
            {
                "params": decay_parameters,
                "weight_decay": weight_decay,
            },
            {
                "params": no_decay_parameters,
                "weight_decay": 0.0,
            },
        ],
        lr=learning_rate,
    )
    return optimizer, trainable_parameters


def prediction_values(
    task_type: str, outputs: torch.Tensor
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Return hard predictions and score values used by task metrics."""
    if task_type == "classification":
        return outputs.argmax(dim=1), torch.softmax(outputs, dim=1)[:, 1]
    if task_type == "regression":
        values = outputs.reshape(-1)
        return values, values
    raise ValueError(f"Unsupported task_type: {task_type}")


def compute_task_metrics(
    task_type: str,
    targets: Sequence[float | int],
    predictions: Sequence[float | int],
    scores: Sequence[float],
) -> Dict[str, float]:
    if task_type == "classification":
        return compute_metrics(targets, predictions, scores)
    if task_type == "regression":
        return compute_regression_metrics(targets, predictions)
    raise ValueError(f"Unsupported task_type: {task_type}")


def run_validation(
    model: GraphormerModelForCL,
    loader: DataLoader,
    criterion: torch.nn.Module,
    device: torch.device,
    task_type: str,
) -> Tuple[float, Dict[str, float], List[float | int], List[float]]:
    model.eval()
    total_loss = 0.0
    sample_count = 0
    targets_all: List[float | int] = []
    predictions_all: List[float | int] = []
    scores_all: List[float] = []

    with torch.inference_mode():
        for raw_batch in loader:
            batch = move_batch(raw_batch, device)
            targets = batch["target"]
            outputs = model(batch)
            loss = criterion(outputs, targets)
            batch_size = targets.size(0)
            total_loss += loss.item() * batch_size
            sample_count += batch_size

            predictions, scores = prediction_values(task_type, outputs)
            targets_all.extend(targets.cpu().tolist())
            predictions_all.extend(predictions.cpu().tolist())
            scores_all.extend(scores.cpu().tolist())

    if sample_count == 0:
        raise RuntimeError("Validation loader produced no samples")
    return (
        total_loss / sample_count,
        compute_task_metrics(task_type, targets_all, predictions_all, scores_all),
        targets_all,
        scores_all,
    )


def format_metrics(metrics: Mapping[str, float]) -> str:
    return " ".join(f"{name}={value:.4f}" for name, value in metrics.items())


def _atomic_torch_save(payload: Mapping[str, object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        torch.save(dict(payload), temporary)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _atomic_write_rows(rows: Sequence[Mapping[str, object]], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        pd.DataFrame(rows).to_csv(temporary, index=False)
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _atomic_write_yaml(payload: Mapping[str, object], path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    try:
        with temporary.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                dict(payload), handle, allow_unicode=True, sort_keys=False
            )
        temporary.replace(path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return path


def _split_signature(
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
) -> str:
    digest = hashlib.sha256()
    for name, indices in (
        (b"train", train_indices),
        (b"validation", validation_indices),
    ):
        values = np.asarray(indices, dtype=np.int64)
        digest.update(name)
        digest.update(len(values).to_bytes(8, "little", signed=False))
        digest.update(values.tobytes())
    return digest.hexdigest()


def _capture_rng_state(train_loader: DataLoader) -> Dict[str, object]:
    numpy_state = np.random.get_state()
    return {
        "python": random.getstate(),
        "numpy": {
            "algorithm": numpy_state[0],
            "keys": torch.from_numpy(numpy_state[1].copy()),
            "position": int(numpy_state[2]),
            "has_gauss": int(numpy_state[3]),
            "cached_gaussian": float(numpy_state[4]),
        },
        "torch_cpu": torch.get_rng_state(),
        "torch_cuda": torch.cuda.get_rng_state_all()
        if torch.cuda.is_available()
        else [],
        "train_loader_generator": train_loader.generator.get_state(),
    }


def _restore_rng_state(
    state: Mapping[str, object], train_loader: DataLoader
) -> None:
    random.setstate(state["python"])
    numpy_state = state["numpy"]
    np.random.set_state(
        (
            str(numpy_state["algorithm"]),
            numpy_state["keys"].cpu().numpy().astype(np.uint32, copy=False),
            int(numpy_state["position"]),
            int(numpy_state["has_gauss"]),
            float(numpy_state["cached_gaussian"]),
        )
    )
    torch.set_rng_state(state["torch_cpu"].cpu())
    if torch.cuda.is_available() and state.get("torch_cuda"):
        torch.cuda.set_rng_state_all(
            [value.cpu() for value in state["torch_cuda"]]
        )
    train_loader.generator.set_state(state["train_loader_generator"].cpu())


def _save_training_state(
    path: Path,
    *,
    fold_number: int,
    epoch: int,
    split_signature: str,
    args: argparse.Namespace,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    train_loader: DataLoader,
    best_val_score: float,
    best_val_loss_at_selection: float,
    best_val_metrics: Mapping[str, float],
    best_epoch: int,
    patience_counter: int,
    global_step: int,
) -> Path:
    return _atomic_torch_save(
        {
            "training_state_version": TRAINING_STATE_VERSION,
            "fold": fold_number,
            "epoch": epoch,
            "num_epochs": args.num_epochs,
            "task_type": args.task_type,
            "target_column": args.target_column,
            "split_signature": split_signature,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": (
                scheduler.state_dict() if scheduler is not None else None
            ),
            "scaler_state_dict": scaler.state_dict(),
            "best_val_score": float(best_val_score),
            "best_val_loss_at_selection": float(best_val_loss_at_selection),
            "best_val_metrics": {
                key: float(value) for key, value in best_val_metrics.items()
            },
            "best_epoch": int(best_epoch),
            "patience_counter": int(patience_counter),
            "global_step": int(global_step),
            "rng_state": _capture_rng_state(train_loader),
        },
        path,
    )


def _load_training_state(
    path: Path,
    *,
    fold_number: int,
    split_signature: str,
    args: argparse.Namespace,
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler,
    scaler,
    train_loader: DataLoader,
    device: torch.device,
) -> Mapping[str, object]:
    state = torch.load(path, map_location=device, weights_only=True)
    expected = {
        "training_state_version": TRAINING_STATE_VERSION,
        "fold": fold_number,
        "num_epochs": args.num_epochs,
        "task_type": args.task_type,
        "target_column": args.target_column,
        "split_signature": split_signature,
    }
    mismatches = {
        key: (state.get(key), value)
        for key, value in expected.items()
        if state.get(key) != value
    }
    if mismatches:
        raise ValueError(
            f"Training state is incompatible with fold {fold_number}: {mismatches}"
        )
    model_state_dict = state["model_state_dict"]
    if any(key.startswith("graphormer.") for key in model_state_dict) and any(
        key.startswith(("graphormer_2d.", "graphormer_3d."))
        for key in model.state_dict()
    ):
        raise ValueError(
            "This training state uses the legacy shared 2D/3D Graphormer. Its "
            "optimizer state cannot be resumed after splitting the backbones. "
            "Start a new run from a best_model_foldN.pt checkpoint instead."
        )
    model.load_state_dict(model_state_dict)
    optimizer.load_state_dict(state["optimizer_state_dict"])
    saved_scheduler = state.get("scheduler_state_dict")
    if scheduler is None and saved_scheduler is not None:
        raise ValueError("Training state contains a scheduler, but config disables it")
    if scheduler is not None:
        if saved_scheduler is None:
            raise ValueError("Training state does not contain the configured scheduler")
        scheduler.load_state_dict(saved_scheduler)
    scaler.load_state_dict(state["scaler_state_dict"])
    _restore_rng_state(state["rng_state"], train_loader)
    return state


def _load_fold_result(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        result = yaml.safe_load(handle)
    if not isinstance(result, Mapping):
        raise ValueError(f"Invalid completed-fold record: {path}")
    return dict(result)


def train_one_fold(
    args: argparse.Namespace,
    fold_index: int,
    train_indices: np.ndarray,
    validation_indices: np.ndarray,
    test_indices: np.ndarray,
    dataset: CyclicPeptideDataset,
    device: torch.device,
    *,
    model_setup: Callable[
        [GraphormerModelForCL, int, torch.device, bool], None
    ]
    | None = None,
    train_mode_setup: Callable[[GraphormerModelForCL], None] | None = None,
    contrastive_loss_weight: float | None = None,
) -> Dict[str, object]:
    fold_number = fold_index + 1
    checkpoint_path = args.output_dir / f"best_model_fold{fold_number}.pt"
    training_state_path = (
        args.output_dir / f"training_state_fold{fold_number}.pt"
    )
    epoch_metrics_path = args.results_dir / f"epoch_metrics_fold{fold_number}.csv"
    fold_result_path = args.results_dir / f"fold_result_fold{fold_number}.yaml"
    tensorboard_path = args.log_dir / f"fold_{fold_number}"

    if args.resume_run is not None and fold_result_path.is_file():
        result = _load_fold_result(fold_result_path)
        if int(result.get("fold", -1)) != fold_number:
            raise ValueError(
                f"Completed-fold record has the wrong fold: {fold_result_path}"
            )
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"Fold {fold_number} is marked complete but its best checkpoint "
                f"is missing: {checkpoint_path}"
            )
        logger.info(
            "Skipping completed fold {} using {}", fold_number, fold_result_path
        )
        return result

    if args.resume_run is not None and not training_state_path.is_file():
        logger.info(
            "Fold {} has no completed-epoch state; starting it from epoch 1",
            fold_number,
        )

    fold_seed = args.seed + fold_index
    set_seed(fold_seed, deterministic=args.deterministic)
    logger.info(
        "===== Fold {}/{} | seed={} =====",
        fold_number,
        args.num_folds,
        fold_seed,
    )

    train_subset = Subset(dataset, train_indices.tolist())
    validation_subset = Subset(dataset, validation_indices.tolist())
    test_subset = Subset(dataset, test_indices.tolist())
    train_loader = make_data_loader(
        train_subset, args, device, shuffle=True, seed=fold_seed
    )
    validation_loader = make_data_loader(
        validation_subset, args, device, shuffle=False, seed=fold_seed + 10_000
    )
    test_loader = make_data_loader(
        test_subset, args, device, shuffle=False, seed=args.seed + 20_000
    )

    train_targets = np.asarray(dataset.targets)[train_indices]
    train_criterion = create_prediction_criterion(
        args.task_type,
        device,
        training_targets=train_targets,
    )
    # Validation and test losses use the same unweighted criterion. Class
    # weighting remains a training-only optimization and no longer makes
    # validation/test losses incomparable.
    evaluation_criterion = create_prediction_criterion(args.task_type, device)
    metric_names = task_metric_names(args.task_type)
    selection_metric = checkpoint_metric_name(args.task_type)
    logger.info(
        "Checkpoint selection | maximize validation_{} | min_delta={}",
        selection_metric,
        args.min_delta,
    )

    model = GraphormerModelForCL(create_graphormer_config(args), args).to(device)
    resuming_fold_state = bool(
        args.resume_run is not None and training_state_path.is_file()
    )
    if model_setup is not None:
        model_setup(model, fold_number, device, resuming_fold_state)
    effective_cl_loss_weight = (
        float(args.cl_loss_weight)
        if contrastive_loss_weight is None
        else float(contrastive_loss_weight)
    )
    if not math.isfinite(effective_cl_loss_weight) or effective_cl_loss_weight < 0:
        raise ValueError("contrastive_loss_weight must be finite and non-negative")
    resolved_revision = (
        getattr(model.clm.config, "_commit_hash", None)
        if args.sequence_enabled
        else None
    )
    previous_revision = getattr(args, "resolved_model_revision", None)
    if previous_revision and resolved_revision and previous_revision != resolved_revision:
        raise RuntimeError(
            "The pretrained model revision changed between cross-validation folds"
        )
    if resolved_revision and not previous_revision:
        args.resolved_model_revision = resolved_revision
        logger.info("Resolved pretrained model revision: {}", resolved_revision)

    if args.helm_enabled:
        resolved_helm_revision = getattr(
            model.helm_model.config, "_commit_hash", None
        )
        previous_helm_revision = getattr(
            args, "resolved_helm_model_revision", None
        )
        if (
            previous_helm_revision
            and resolved_helm_revision
            and previous_helm_revision != resolved_helm_revision
        ):
            raise RuntimeError(
                "The HELM-BERT revision changed between cross-validation folds"
            )
        if resolved_helm_revision and not previous_helm_revision:
            args.resolved_helm_model_revision = resolved_helm_revision
            logger.info(
                "Resolved HELM-BERT revision: {}", resolved_helm_revision
            )

    optimizer, trainable_parameters = create_optimizer(
        model,
        learning_rate=args.learning_rate,
        weight_decay=args.weight_decay,
    )
    scheduler = (
        CosineAnnealingLR(
            optimizer,
            T_max=args.num_epochs,
            eta_min=args.min_learning_rate,
        )
        if args.lr_scheduler == "cosine"
        else None
    )
    logger.info(
        "Optimizer learning rate={} | scheduler={} | min_learning_rate={} | "
        "HELM-BERT={} | CL enabled={} modalities={} reduction={} scope={} weight={} "
        "intra_enabled={} intra_weight={} regression_target_scale={} "
        "regression_label_temperature={} regression_intra_mode={} "
        "regression_threshold={} regression_continuous_weight={} "
        "regression_threshold_weight={} cross_enabled={} cross_weight={}",
        args.learning_rate,
        args.lr_scheduler,
        args.min_learning_rate if scheduler is not None else "not used",
        "frozen" if args.helm_enabled else "disabled",
        model.contrastive_enabled,
        ",".join(model.contrastive_modalities) or "none",
        args.cl_loss_reduction,
        args.cl_cross_modal_scope,
        effective_cl_loss_weight,
        args.cl_intra_enabled,
        args.cl_intra_weight,
        args.cl_regression_target_scale,
        args.cl_regression_label_temperature,
        args.cl_regression_intra_mode,
        args.cl_regression_threshold,
        args.cl_regression_continuous_weight,
        args.cl_regression_threshold_weight,
        args.cl_cross_enabled,
        args.cl_cross_weight,
    )
    amp_enabled = bool(args.amp and device.type == "cuda")
    scaler = torch.amp.GradScaler(device.type, enabled=amp_enabled)
    best_val_score = -math.inf
    best_val_loss_at_selection = math.inf
    best_val_metrics: Dict[str, float] = {}
    best_epoch = 0
    patience_counter = 0
    global_step = 0
    epoch_rows: List[Dict[str, object]] = []
    start_epoch = 1
    split_signature = _split_signature(train_indices, validation_indices)

    if args.resume_run is not None and training_state_path.is_file():
        state = _load_training_state(
            training_state_path,
            fold_number=fold_number,
            split_signature=split_signature,
            args=args,
            model=model,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            train_loader=train_loader,
            device=device,
        )
        completed_epoch = int(state["epoch"])
        start_epoch = completed_epoch + 1
        best_val_score = float(state["best_val_score"])
        best_val_loss_at_selection = float(
            state["best_val_loss_at_selection"]
        )
        best_val_metrics = {
            key: float(value)
            for key, value in state["best_val_metrics"].items()
        }
        best_epoch = int(state["best_epoch"])
        patience_counter = int(state["patience_counter"])
        global_step = int(state["global_step"])
        if epoch_metrics_path.is_file():
            epoch_rows = [
                row
                for row in pd.read_csv(epoch_metrics_path).to_dict("records")
                if int(row["epoch"]) <= completed_epoch
            ]
        logger.info(
            "Resuming fold {} from epoch {} using {}",
            fold_number,
            start_epoch,
            training_state_path,
        )
        if patience_counter >= args.patience:
            logger.info(
                "Fold {} had already reached early-stopping patience; "
                "finalizing its completed-fold record",
                fold_number,
            )
            start_epoch = args.num_epochs + 1

    if SummaryWriter is None:
        raise ModuleNotFoundError(
            "Training requires the 'tensorboard' package; install it before "
            "starting or resuming a training run"
        )
    writer = SummaryWriter(log_dir=str(tensorboard_path))

    try:
        for epoch in range(start_epoch, args.num_epochs + 1):
            epoch_learning_rate = float(optimizer.param_groups[0]["lr"])
            model.train()
            if train_mode_setup is not None:
                train_mode_setup(model)
            train_loss_sum = 0.0
            train_prediction_loss_sum = 0.0
            train_contrastive_loss_sum = 0.0
            train_weighted_contrastive_loss_sum = 0.0
            contrastive_component_sums = {
                name: 0.0 for name in CONTRASTIVE_COMPONENT_NAMES
            }
            contrastive_active_batch_count = 0
            train_batch_count = 0
            train_sample_count = 0
            epoch_targets: List[float | int] = []
            epoch_predictions: List[float | int] = []
            epoch_scores: List[float] = []

            for raw_batch in train_loader:
                batch = move_batch(raw_batch, device)
                targets = batch["target"]
                optimizer.zero_grad(set_to_none=True)

                with torch.autocast(device_type=device.type, enabled=amp_enabled):
                    outputs, contrastive_loss, loss_components = model(
                        batch, return_loss_components=True
                    )
                    prediction_loss = train_criterion(outputs, targets)
                    weighted_contrastive_loss = (
                        effective_cl_loss_weight * contrastive_loss
                    )
                    loss = prediction_loss + weighted_contrastive_loss

                if not torch.isfinite(loss):
                    raise FloatingPointError(
                        f"Non-finite training loss in fold {fold_number}, "
                        f"epoch {epoch}, step {global_step}: "
                        f"prediction={prediction_loss.detach().item()} "
                        f"contrastive={contrastive_loss.detach().item()}"
                    )

                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    trainable_parameters, args.max_grad_norm
                )
                scaler.step(optimizer)
                scaler.update()

                batch_size = targets.size(0)
                train_loss_sum += loss.detach().item() * batch_size
                train_prediction_loss_sum += (
                    prediction_loss.detach().item() * batch_size
                )
                train_contrastive_loss_sum += (
                    contrastive_loss.detach().item() * batch_size
                )
                train_weighted_contrastive_loss_sum += (
                    weighted_contrastive_loss.detach().item() * batch_size
                )
                for name in contrastive_component_sums:
                    contrastive_component_sums[name] += (
                        loss_components[name].detach().item() * batch_size
                    )
                contrastive_active_batch_count += int(
                    loss_components["active"].detach().item() > 0
                )
                train_batch_count += 1
                train_sample_count += batch_size
                predictions, scores = prediction_values(
                    args.task_type, outputs.detach()
                )
                epoch_targets.extend(targets.detach().cpu().tolist())
                epoch_predictions.extend(predictions.cpu().tolist())
                epoch_scores.extend(scores.cpu().tolist())

                if global_step % args.log_every == 0:
                    writer.add_scalar("batch/total_loss", loss.detach().item(), global_step)
                    writer.add_scalar(
                        "batch/prediction_loss",
                        prediction_loss.detach().item(),
                        global_step,
                    )
                    writer.add_scalar(
                        "batch/contrastive_loss", contrastive_loss.detach().item(), global_step
                    )
                    writer.add_scalar(
                        "batch/weighted_contrastive_loss",
                        weighted_contrastive_loss.detach().item(),
                        global_step,
                    )
                    for name, value in loss_components.items():
                        writer.add_scalar(
                            f"batch/{name}", value.detach().item(), global_step
                        )
                    writer.add_scalar(
                        "batch/temperature", model.log_temp.detach().exp().item(), global_step
                    )
                global_step += 1

            if train_sample_count == 0:
                raise RuntimeError("Training loader produced no samples")
            train_loss = train_loss_sum / train_sample_count
            train_prediction_loss = (
                train_prediction_loss_sum / train_sample_count
            )
            train_contrastive_loss = (
                train_contrastive_loss_sum / train_sample_count
            )
            train_weighted_contrastive_loss = (
                train_weighted_contrastive_loss_sum / train_sample_count
            )
            epoch_contrastive_components = {
                name: value / train_sample_count
                for name, value in contrastive_component_sums.items()
            }
            contrastive_active_batch_fraction = (
                contrastive_active_batch_count / train_batch_count
            )
            train_metrics = compute_task_metrics(
                args.task_type,
                epoch_targets,
                epoch_predictions,
                epoch_scores,
            )
            val_loss, val_metrics, _, _ = run_validation(
                model,
                validation_loader,
                evaluation_criterion,
                device,
                args.task_type,
            )
            test_loss, test_metrics, _, _ = run_validation(
                model,
                test_loader,
                evaluation_criterion,
                device,
                args.task_type,
            )
            selection_score = float(val_metrics[selection_metric])

            writer.add_scalar("epoch/train_loss", train_loss, epoch)
            writer.add_scalar(
                "epoch/train_prediction_loss", train_prediction_loss, epoch
            )
            writer.add_scalar(
                "epoch/train_contrastive_loss", train_contrastive_loss, epoch
            )
            writer.add_scalar(
                "epoch/train_weighted_contrastive_loss",
                train_weighted_contrastive_loss,
                epoch,
            )
            for name, value in epoch_contrastive_components.items():
                writer.add_scalar(f"epoch/{name}", value, epoch)
            writer.add_scalar(
                "epoch/contrastive_active_batch_fraction",
                contrastive_active_batch_fraction,
                epoch,
            )
            writer.add_scalar("epoch/validation_loss", val_loss, epoch)
            writer.add_scalar("epoch/test_loss", test_loss, epoch)
            writer.add_scalar(
                "epoch/learning_rate", epoch_learning_rate, epoch
            )
            writer.add_scalar(
                f"checkpoint/validation_{selection_metric}", selection_score, epoch
            )
            for metric_name in metric_names:
                writer.add_scalar(f"train/{metric_name}", train_metrics[metric_name], epoch)
                writer.add_scalar(f"validation/{metric_name}", val_metrics[metric_name], epoch)
                writer.add_scalar(f"test/{metric_name}", test_metrics[metric_name], epoch)

            epoch_rows.append(
                {
                    "fold": fold_number,
                    "task_type": args.task_type,
                    "target_column": args.target_column,
                    "epoch": epoch,
                    "learning_rate": epoch_learning_rate,
                    "selection_metric": selection_metric,
                    "validation_selection_score": selection_score,
                    "train_loss": train_loss,
                    "train_prediction_loss": train_prediction_loss,
                    "train_contrastive_loss": train_contrastive_loss,
                    "train_weighted_contrastive_loss": (
                        train_weighted_contrastive_loss
                    ),
                    **{
                        f"train_{name}": value
                        for name, value in epoch_contrastive_components.items()
                    },
                    "contrastive_active_batch_fraction": (
                        contrastive_active_batch_fraction
                    ),
                    "validation_loss": val_loss,
                    "test_loss": test_loss,
                    **{
                        f"train_{name}": train_metrics[name]
                        for name in metric_names
                    },
                    **{
                        f"validation_{name}": val_metrics[name]
                        for name in metric_names
                    },
                    **{
                        f"test_{name}": test_metrics[name]
                        for name in metric_names
                    },
                }
            )

            logger.info(
                "Fold {} | Epoch {}/{} | lr={:.8g} | "
                "train_loss={:.4f} (pred={:.4f}, cl={:.4f}, "
                "intra={:.4f}, intra_cont={:.4f}, intra_threshold={:.4f}, "
                "cross={:.4f}, cl_modalities={:.1f}, "
                "pairs={:.1f}, "
                "weighted_cl={:.4f}, cl_active={:.1%}) {} | "
                "val_loss={:.4f} {} | test_loss={:.4f} {}",
                fold_number,
                epoch,
                args.num_epochs,
                epoch_learning_rate,
                train_loss,
                train_prediction_loss,
                train_contrastive_loss,
                epoch_contrastive_components["within_modal_loss"],
                epoch_contrastive_components["within_modal_continuous_loss"],
                epoch_contrastive_components["within_modal_threshold_loss"],
                epoch_contrastive_components["cross_modal_loss"],
                epoch_contrastive_components["active_metric_modalities"],
                epoch_contrastive_components["active_cross_modal_pairs"],
                train_weighted_contrastive_loss,
                contrastive_active_batch_fraction,
                format_metrics(train_metrics),
                val_loss,
                format_metrics(val_metrics),
                test_loss,
                format_metrics(test_metrics),
            )

            if scheduler is not None:
                scheduler.step()

            should_stop = False
            if math.isfinite(selection_score) and (
                best_epoch == 0
                or selection_score > best_val_score + args.min_delta
            ):
                best_val_score = selection_score
                best_val_loss_at_selection = val_loss
                best_val_metrics = dict(val_metrics)
                best_epoch = epoch
                patience_counter = 0
                save_model(model, checkpoint_path)
                logger.info(
                    "Saved improved checkpoint | validation_{}={:.6f} | path={}",
                    selection_metric,
                    selection_score,
                    checkpoint_path,
                )
            else:
                if not math.isfinite(selection_score):
                    logger.warning(
                        "Fold {} | Epoch {}/{} | validation_{} is not finite; "
                        "checkpoint was not updated",
                        fold_number,
                        epoch,
                        args.num_epochs,
                        selection_metric,
                    )
                patience_counter += 1
                if patience_counter >= args.patience:
                    logger.info(
                        "Fold {} early-stopped at epoch {}/{} after no "
                        "validation_{} improvement for {} epochs",
                        fold_number,
                        epoch,
                        args.num_epochs,
                        selection_metric,
                        args.patience,
                    )
                    should_stop = True

            _atomic_write_rows(epoch_rows, epoch_metrics_path)
            _save_training_state(
                training_state_path,
                fold_number=fold_number,
                epoch=epoch,
                split_signature=split_signature,
                args=args,
                model=model,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                train_loader=train_loader,
                best_val_score=best_val_score,
                best_val_loss_at_selection=best_val_loss_at_selection,
                best_val_metrics=best_val_metrics,
                best_epoch=best_epoch,
                patience_counter=patience_counter,
                global_step=global_step,
            )

            if should_stop:
                break
    finally:
        writer.close()
        if epoch_rows:
            _atomic_write_rows(epoch_rows, epoch_metrics_path)
            logger.info("Wrote per-epoch metrics: {}", epoch_metrics_path)

    if not best_val_metrics:
        raise RuntimeError(
            f"Fold {fold_number} did not produce a finite validation "
            f"{selection_metric}, so no checkpoint was saved"
        )
    result = {
        "fold": fold_number,
        "task_type": args.task_type,
        "target_column": args.target_column,
        "best_epoch": best_epoch,
        "train_samples": len(train_subset),
        "validation_samples": len(validation_subset),
        "test_samples": len(test_subset),
        "checkpoint_selection_metric": selection_metric,
        "best_validation_score": best_val_score,
        "best_validation_loss": best_val_loss_at_selection,
        **best_val_metrics,
        "checkpoint": str(checkpoint_path.resolve()),
    }
    _atomic_write_yaml(result, fold_result_path)
    logger.info("Marked fold {} complete: {}", fold_number, fold_result_path)
    return result


def selected_splits(
    args: argparse.Namespace,
    dataset: CyclicPeptideDataset,
    training_pool_indices: np.ndarray | None = None,
) -> Iterable[Tuple[int, np.ndarray, np.ndarray]]:
    all_targets = np.asarray(dataset.targets)
    if training_pool_indices is None:
        training_pool_indices = np.arange(len(all_targets), dtype=np.int64)
    else:
        training_pool_indices = np.asarray(training_pool_indices, dtype=np.int64)
    if training_pool_indices.ndim != 1 or len(training_pool_indices) == 0:
        raise ValueError("training_pool_indices must be a non-empty 1D array")
    if len(np.unique(training_pool_indices)) != len(training_pool_indices):
        raise ValueError("training_pool_indices contains duplicate indices")
    if (
        training_pool_indices.min() < 0
        or training_pool_indices.max() >= len(all_targets)
    ):
        raise IndexError("training_pool_indices contains an out-of-range index")

    targets = all_targets[training_pool_indices]
    validate_cross_validation(targets, args.num_folds, args.task_type)
    if args.task_type == "classification":
        splitter = StratifiedKFold(
            n_splits=args.num_folds, shuffle=True, random_state=args.seed
        )
        split_iterator = splitter.split(
            np.asarray(dataset.smiles)[training_pool_indices], targets
        )
    else:
        splitter = KFold(
            n_splits=args.num_folds, shuffle=True, random_state=args.seed
        )
        split_iterator = splitter.split(training_pool_indices)
    for fold_index, (relative_train, relative_validation) in enumerate(
        split_iterator
    ):
        fold_number = fold_index + 1
        selected = args.fold is None or args.fold == fold_number
        if selected:
            yield (
                fold_index,
                training_pool_indices[relative_train],
                training_pool_indices[relative_validation],
            )


def binary_log_loss(labels: Sequence[int], probabilities: Sequence[float]) -> float:
    """Compute binary cross-entropy from positive-class probabilities."""
    labels_array = np.asarray(labels, dtype=np.float64)
    probabilities_array = np.asarray(probabilities, dtype=np.float64)
    if (
        labels_array.shape != probabilities_array.shape
        or labels_array.size == 0
    ):
        raise ValueError("labels and probabilities must be non-empty and equally shaped")
    epsilon = np.finfo(np.float64).eps
    clipped = np.clip(probabilities_array, epsilon, 1.0 - epsilon)
    return float(
        -np.mean(
            labels_array * np.log(clipped)
            + (1.0 - labels_array) * np.log(1.0 - clipped)
        )
    )


def evaluate_ensemble_on_test(
    args: argparse.Namespace,
    dataset: CyclicPeptideDataset,
    test_indices: np.ndarray,
    device: torch.device,
    checkpoints: Sequence[Tuple[int, Path]],
    results_dir: Path | None = None,
) -> Dict[str, object]:
    """Evaluate best fold checkpoints and average their task outputs."""
    if len(checkpoints) != args.num_folds:
        raise ValueError(
            f"Ensemble requires {args.num_folds} checkpoints, found {len(checkpoints)}"
        )
    fold_numbers = [fold_number for fold_number, _ in checkpoints]
    expected_folds = set(range(1, args.num_folds + 1))
    if set(fold_numbers) != expected_folds:
        raise ValueError(
            "Ensemble checkpoints must contain each fold exactly once; "
            f"expected={sorted(expected_folds)} found={sorted(fold_numbers)}"
        )

    output_dir = (results_dir or args.results_dir).expanduser().resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    test_indices = np.asarray(test_indices, dtype=np.int64)
    test_subset = Subset(dataset, test_indices.tolist())
    test_loader = make_data_loader(
        test_subset,
        args,
        device,
        shuffle=False,
        seed=args.seed + 20_000,
    )
    criterion = create_prediction_criterion(args.task_type, device)
    reference_targets: np.ndarray | None = None
    fold_outputs: Dict[int, np.ndarray] = {}
    fold_metric_rows: List[Dict[str, object]] = []

    for fold_number, checkpoint_path in sorted(checkpoints):
        checkpoint_path = checkpoint_path.expanduser().resolve()
        if not checkpoint_path.is_file():
            raise FileNotFoundError(f"Checkpoint does not exist: {checkpoint_path}")

        model = GraphormerModelForCL(create_graphormer_config(args), args).to(device)
        load_model(model, checkpoint_path, device)
        test_loss, metrics, targets, values = run_validation(
            model, test_loader, criterion, device, args.task_type
        )
        target_dtype = (
            np.int64 if args.task_type == "classification" else np.float64
        )
        targets_array = np.asarray(targets, dtype=target_dtype)
        values_array = np.asarray(values, dtype=np.float64)
        if reference_targets is None:
            reference_targets = targets_array
        elif not np.array_equal(reference_targets, targets_array):
            raise RuntimeError("Test sample order changed between ensemble models")
        fold_outputs[fold_number] = values_array
        fold_metric_rows.append(
            {
                "fold": fold_number,
                "task_type": args.task_type,
                "target_column": args.target_column,
                "test_loss": test_loss,
                **metrics,
                "checkpoint": str(checkpoint_path),
            }
        )
        logger.info(
            "Best checkpoint fold {} | test_loss={:.4f} {}",
            fold_number,
            test_loss,
            format_metrics(metrics),
        )
        del model
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if reference_targets is None:
        raise RuntimeError("No fold predictions were produced for the ensemble")
    output_matrix = np.stack(
        [
            fold_outputs[fold_number]
            for fold_number in sorted(fold_outputs)
        ],
        axis=0,
    )
    ensemble_values = output_matrix.mean(axis=0)
    if args.task_type == "classification":
        ensemble_predictions = (ensemble_values >= 0.5).astype(np.int64)
        ensemble_loss = binary_log_loss(reference_targets, ensemble_values)
    else:
        ensemble_predictions = ensemble_values
        ensemble_loss = float(
            np.mean((reference_targets - ensemble_predictions) ** 2)
        )
    ensemble_metrics = compute_task_metrics(
        args.task_type,
        reference_targets,
        ensemble_predictions,
        ensemble_values,
    )
    ensemble_row: Dict[str, object] = {
        "task_type": args.task_type,
        "target_column": args.target_column,
        "models": len(checkpoints),
        "test_samples": len(reference_targets),
        "test_loss": ensemble_loss,
        **ensemble_metrics,
    }

    smiles_values = dataset.smiles
    prediction_data: Dict[str, object] = {
        "dataset_index": test_indices,
        "SMILES": [smiles_values[index] for index in test_indices],
        "target": reference_targets,
        "target_column": [args.target_column] * len(test_indices),
    }
    if args.helm_enabled:
        helm_values = dataset.helm
        prediction_data["HELM_normalized"] = [
            helm_values[index] for index in test_indices
        ]
    value_name = "probability" if args.task_type == "classification" else "prediction"
    for fold_number in sorted(fold_outputs):
        prediction_data[f"fold_{fold_number}_{value_name}"] = fold_outputs[fold_number]
    if args.task_type == "classification":
        prediction_data["ensemble_probability"] = ensemble_values
    prediction_data["ensemble_prediction"] = ensemble_predictions

    fold_metrics_path = output_dir / "best_checkpoint_test_metrics.csv"
    ensemble_metrics_path = output_dir / "ensemble_test_metrics.csv"
    predictions_path = output_dir / "ensemble_test_predictions.csv"
    pd.DataFrame(fold_metric_rows).to_csv(fold_metrics_path, index=False)
    pd.DataFrame([ensemble_row]).to_csv(ensemble_metrics_path, index=False)
    pd.DataFrame(prediction_data).to_csv(predictions_path, index=False)
    logger.success(
        "{}-fold ensemble | test_loss={:.4f} {}",
        args.num_folds,
        ensemble_loss,
        format_metrics(ensemble_metrics),
    )
    logger.info(
        "Wrote ensemble outputs | metrics={} predictions={}",
        ensemble_metrics_path,
        predictions_path,
    )
    return ensemble_row


def write_run_outputs(
    args: argparse.Namespace,
    rows: List[Dict[str, object]],
) -> None:
    args.results_dir.mkdir(parents=True, exist_ok=True)
    result_suffix = "" if args.fold is None else f"_fold{args.fold}"
    metrics_path = args.results_dir / f"fold_metrics{result_suffix}.csv"
    pd.DataFrame(rows).to_csv(metrics_path, index=False)

    metric_frame = pd.DataFrame(rows).loc[
        :, list(task_metric_names(args.task_type))
    ]
    summary = pd.DataFrame(
        {
            "mean": metric_frame.mean(axis=0, skipna=True),
            "std": metric_frame.std(axis=0, skipna=True, ddof=1),
        }
    )
    summary.index.name = "metric"
    summary.to_csv(
        args.results_dir / f"cross_validation_summary{result_suffix}.csv"
    )

    logger.info("Wrote fold metrics: {}", metrics_path)


def main(argv: Sequence[str] | None = None) -> None:
    args = get_args(argv)
    run_dir = (
        open_run_directory(args)
        if args.resume_run is not None
        else create_run_directory(args)
    )
    log_path = configure_logging(args)

    try:
        if args.resume_run is None:
            backup_source_code(args)
        else:
            logger.info("Resuming existing run in place: {}", run_dir)
        set_seed(args.seed, deterministic=args.deterministic)
        device = resolve_device(args.device)
        initial_cache_path = args.cache_path or default_cache_path(args)
        resolved_config_path = (
            write_resolved_config(args, device, initial_cache_path)
            if args.resume_run is None
            else args.config_path
        )
        logger.info("Run directory: {}", run_dir)
        logger.info("Log file: {}", log_path)
        logger.info("Source config: {}", args.config_path)
        logger.info("Resolved config: {}", resolved_config_path)
        logger.info(
            "Task settings | type={} target_column={}",
            args.task_type,
            args.target_column,
        )
        logger.info(
            "Language model | enabled={} model={} tokenizer={} revision={} "
            "trust_remote_code={}",
            args.sequence_enabled,
            args.model_name,
            args.tokenizer_name,
            args.model_revision or "main/default",
            args.trust_remote_code,
        )
        logger.info(
            "Active modalities | sequence={} graph_2d={} graph_3d={} helm={}",
            args.sequence_enabled,
            args.graph_2d_enabled,
            args.graph_3d_enabled,
            args.helm_enabled,
        )
        logger.info(
            "Graph encoders | 2D={} 3D={} hidden_size={} layers={} heads={}",
            args.graph_2d_model,
            args.graph_3d_model,
            args.gnn_hidden_size,
            args.graph_num_layers,
            args.graph_num_heads,
        )
        logger.info(
            "3D conformers | max_conformers={} pooling={} "
            "attention_hidden_size={}",
            args.max_conformers,
            args.conformer_pooling,
            args.conformer_attention_hidden_size,
        )
        logger.info(
            "HELM branch | enabled={} column={} model={} tokenizer={} "
            "max_len={} revision={} frozen={}",
            args.helm_enabled,
            args.helm_column,
            args.helm_model_name,
            args.helm_tokenizer_name,
            args.helm_max_len,
            args.helm_model_revision or "local/main/default",
            args.helm_freeze_encoder,
        )
        logger.info(
            "Reproducibility settings | seed={} deterministic={} fold_rule='{}'",
            args.seed,
            args.deterministic,
            "seed + zero_based_fold_index",
        )
        logger.info(
            "Training settings | device={} folds={} selected_fold={} "
            "epochs={} batch_size={} workers={} amp={}",
            device,
            args.num_folds,
            args.fold or "all",
            args.num_epochs,
            args.batch_size,
            args.num_workers,
            bool(args.amp and device.type == "cuda"),
        )
        logger.info("Graph preprocessing backend: {}", graph_backend_name())

        train_frame, test_frame, frame = load_training_partitions(args)
        target_summary = describe_targets(frame["target"], args.task_type)
        logger.info(
            "Loaded training data | rows={} targets={} train_path={} test_path={}",
            len(frame),
            target_summary,
            args.train_csv_path,
            args.test_csv_path,
        )
        dataset, cache_path, failure_path = load_or_preprocess(args, frame)
        if len(dataset) != len(frame):
            logger.warning(
                "Training with {}/{} successfully preprocessed row(s); "
                "cross-validation indices are derived from the cache. "
                "Failure report: {}",
                len(dataset),
                len(frame),
                failure_path,
            )

        training_indices, test_indices = predefined_split_indices(
            args,
            dataset,
            train_frame,
            test_frame,
        )
        write_holdout_split(args, dataset, training_indices, test_indices)
        if args.resume_run is None:
            write_resolved_config(args, device, cache_path)
        logger.info(
            "Independent-test metrics are monitoring outputs only; "
            "checkpoint selection and early stopping maximize validation {}",
            checkpoint_metric_name(args.task_type),
        )

        fold_splits = list(selected_splits(args, dataset, training_indices))
        fold_rows: List[Dict[str, object]] = []
        for fold_index, train_indices, validation_indices in fold_splits:
            fold_rows.append(
                train_one_fold(
                    args,
                    fold_index,
                    train_indices,
                    validation_indices,
                    test_indices,
                    dataset,
                    device,
                )
            )
        write_run_outputs(args, fold_rows)

        checkpoints = [
            (fold_number, args.output_dir / f"best_model_fold{fold_number}.pt")
            for fold_number in range(1, args.num_folds + 1)
        ]
        if all(path.is_file() for _, path in checkpoints):
            evaluate_ensemble_on_test(
                args,
                dataset,
                test_indices,
                device,
                checkpoints,
            )
        else:
            available = [
                fold_number
                for fold_number, path in checkpoints
                if path.is_file()
            ]
            logger.warning(
                "Skipped final ensemble because checkpoints exist for folds {} "
                "instead of all {} folds",
                available,
                args.num_folds,
            )
        if args.resume_run is None:
            write_resolved_config(args, device, cache_path)
        logger.success("Training completed successfully: {}", run_dir)
    except Exception:
        logger.exception("Training failed: {}", run_dir)
        raise
    finally:
        logger.complete()
        logger.remove()


if __name__ == "__main__":
    main()
