"""Create persistent train/test CSV files for MCPerm experiments."""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


DEFAULT_TEST_SIZE = 0.1
DEFAULT_SEED = 42
SPLIT_METHODS = ("random", "scaffold")


def default_split_paths(
    input_path: Path,
    split_method: str = "random",
) -> Tuple[Path, Path]:
    """Return persistent split paths beside the input file.

    Random splitting retains the historical ``*_train.csv``/``*_test.csv``
    names.  Scaffold outputs include ``_scaffold`` so they cannot silently
    overwrite an existing random split.
    """
    suffix = input_path.suffix or ".csv"
    method_suffix = "" if split_method == "random" else f"_{split_method}"
    return (
        input_path.with_name(
            f"{input_path.stem}{method_suffix}_train{suffix}"
        ),
        input_path.with_name(
            f"{input_path.stem}{method_suffix}_test{suffix}"
        ),
    )


def _random_split_indices(
    indices: np.ndarray,
    targets: pd.Series,
    *,
    task_type: str,
    test_size: float,
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    try:
        train_indices, test_indices = train_test_split(
            indices,
            test_size=float(test_size),
            random_state=int(seed),
            shuffle=True,
            stratify=targets if task_type == "classification" else None,
        )
    except ValueError as exc:
        raise ValueError(
            "Unable to create the requested train/test split; check test_size "
            "and target counts"
        ) from exc
    return (
        np.sort(np.asarray(train_indices, dtype=np.int64)),
        np.sort(np.asarray(test_indices, dtype=np.int64)),
        {"method": "random"},
    )


def split_dataset_file(
    input_path: Path,
    *,
    target_column: str,
    task_type: str = "regression",
    train_output: Optional[Path] = None,
    test_output: Optional[Path] = None,
    test_size: float = DEFAULT_TEST_SIZE,
    seed: int = DEFAULT_SEED,
    smiles_column: str = "SMILES",
    split_method: str = "random",
    composition_columns: Optional[Sequence[str]] = None,
    invalid_threshold: float = -10.0,
) -> Tuple[Path, Path]:
    """Split one processed dataset once and persist both partitions.

    ``random`` classification uses target stratification, while random
    regression reproduces the previous seeded holdout. ``scaffold`` follows
    HELM-BERT's achiral Murcko-scaffold grouping and multi-candidate greedy
    partitioning. Rows retain their original relative order in every output.
    """
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_path}")
    if task_type not in {"classification", "regression"}:
        raise ValueError("task_type must be classification or regression")
    if split_method not in SPLIT_METHODS:
        raise ValueError(f"split_method must be one of {SPLIT_METHODS}")
    if isinstance(test_size, bool) or not 0 < float(test_size) < 1:
        raise ValueError("test_size must be greater than 0 and less than 1")

    default_train, default_test = default_split_paths(input_path, split_method)
    train_output = (
        default_train
        if train_output is None
        else Path(train_output).expanduser().resolve()
    )
    test_output = (
        default_test
        if test_output is None
        else Path(test_output).expanduser().resolve()
    )
    if train_output == test_output:
        raise ValueError("Train and test output paths must be different")
    if input_path in {train_output, test_output}:
        raise ValueError("Split outputs must not overwrite the input CSV")

    frame = pd.read_csv(input_path, low_memory=False)
    missing_columns = {
        smiles_column,
        target_column,
    }.difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Input CSV is missing required columns: {sorted(missing_columns)}"
        )
    if frame.empty:
        raise ValueError("Input CSV is empty")

    smiles = frame[smiles_column].astype("string").str.strip()
    invalid_smiles = smiles.isna() | smiles.eq("")
    if invalid_smiles.any():
        raise ValueError(
            f"Input CSV contains {int(invalid_smiles.sum())} blank SMILES value(s)"
        )
    duplicate_count = int(smiles.duplicated(keep=False).sum())
    if duplicate_count:
        raise ValueError(
            f"Input CSV contains {duplicate_count} rows with duplicated SMILES"
        )

    targets = pd.to_numeric(frame[target_column], errors="raise")
    if not np.isfinite(targets.to_numpy(dtype=np.float64)).all():
        raise ValueError(f"Target column {target_column!r} contains non-finite values")
    if task_type == "classification" and not targets.isin([0, 1]).all():
        invalid = sorted(targets.loc[~targets.isin([0, 1])].unique().tolist())
        raise ValueError(f"Classification targets must be binary 0/1; found: {invalid}")

    indices = np.arange(len(frame), dtype=np.int64)
    diagnostics: Dict[str, object]
    if split_method == "random":
        train_indices, test_indices, diagnostics = _random_split_indices(
            indices,
            targets,
            task_type=task_type,
            test_size=test_size,
            seed=seed,
        )
    else:
        try:
            try:
                from utils.scaffold_split import (
                    helm_bert_scaffold_split_indices,
                )
            except ModuleNotFoundError as exc:
                # ``python utils/split_dataset.py`` places ``utils`` itself,
                # rather than the repository root, on sys.path.
                if exc.name != "utils":
                    raise
                from scaffold_split import helm_bert_scaffold_split_indices
        except ImportError as exc:
            if exc.name and exc.name.startswith("rdkit"):
                raise ValueError(
                    "Scaffold splitting requires RDKit. Install the project "
                    "environment from environment.yml first."
                ) from exc
            raise
        selected_composition_columns = list(
            composition_columns or [target_column]
        )
        train_indices, test_indices, diagnostics = (
            helm_bert_scaffold_split_indices(
                frame,
                smiles_column=smiles_column,
                test_size=test_size,
                seed=seed,
                composition_columns=selected_composition_columns,
                invalid_threshold=invalid_threshold,
            )
        )
    if set(train_indices.tolist()) & set(test_indices.tolist()):
        raise RuntimeError("Generated train and test indices overlap")
    if len(train_indices) + len(test_indices) != len(frame):
        raise RuntimeError("Generated split does not cover every input row")

    train_output.parent.mkdir(parents=True, exist_ok=True)
    test_output.parent.mkdir(parents=True, exist_ok=True)
    frame.iloc[train_indices].to_csv(train_output, index=False)
    frame.iloc[test_indices].to_csv(test_output, index=False)

    print(f"Input file: {input_path}")
    print(f"Task: {task_type}; target: {target_column}")
    print(
        f"Split method: {split_method}; seed: {seed}; "
        f"test_size: {float(test_size):g}"
    )
    if split_method == "scaffold":
        print(
            "Scaffold candidate: "
            f"{diagnostics['selected_strategy']}; "
            f"groups train/test/total="
            f"{diagnostics['train_scaffolds']}/"
            f"{diagnostics['test_scaffolds']}/"
            f"{diagnostics['total_scaffolds']}"
        )
        print(
            "Test-to-train scaffold similarity: "
            f"mean nearest="
            f"{diagnostics['mean_nearest_scaffold_similarity']:.4f}; "
            f"worst nearest="
            f"{diagnostics['worst_nearest_scaffold_similarity']:.4f}"
        )
    print(f"Train rows: {len(train_indices)}; output: {train_output}")
    print(f"Test rows: {len(test_indices)}; output: {test_output}")
    return train_output, test_output


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Persist a reproducible MCPerm train/test CSV split."
    )
    parser.add_argument("input", type=Path)
    parser.add_argument("--target-column", required=True)
    parser.add_argument(
        "--task-type",
        choices=("classification", "regression"),
        default="regression",
    )
    parser.add_argument("--train-output", type=Path)
    parser.add_argument("--test-output", type=Path)
    parser.add_argument("--test-size", type=float, default=DEFAULT_TEST_SIZE)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument(
        "--split-method",
        choices=SPLIT_METHODS,
        default="random",
        help=(
            "random keeps the historical split; scaffold uses HELM-BERT-style "
            "Murcko-scaffold partitioning"
        ),
    )
    parser.add_argument(
        "--composition-columns",
        nargs="+",
        help=(
            "columns whose measurement-availability composition is balanced "
            "during scaffold assignment; defaults to the target column"
        ),
    )
    parser.add_argument(
        "--invalid-threshold",
        type=float,
        default=-10.0,
        help=(
            "values at or below this threshold count as unavailable in "
            "--composition-columns (default: -10)"
        ),
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        split_dataset_file(
            args.input,
            target_column=args.target_column,
            task_type=args.task_type,
            train_output=args.train_output,
            test_output=args.test_output,
            test_size=args.test_size,
            seed=args.seed,
            smiles_column=args.smiles_column,
            split_method=args.split_method,
            composition_columns=args.composition_columns,
            invalid_threshold=args.invalid_threshold,
        )
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
