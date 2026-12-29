"""Re-predict a test set with five regression folds and evaluate it two ways.

The model configuration and best checkpoints are loaded from a completed
MCPerm run. Each fold predicts the supplied test CSV, the five predictions are
averaged, and both regression and threshold-derived binary metrics are saved.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Sequence

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)


DEFAULT_THRESHOLD = -5.5
EXPECTED_FOLDS = tuple(range(1, 6))
FOLD_PREDICTION_PATTERN = re.compile(r"^fold_(\d+)_prediction$")
SUMMARY_METRICS = (
    "ACC",
    "Balanced_ACC",
    "Precision",
    "Recall_Sensitivity",
    "Specificity",
    "NPV",
    "F1_Score",
    "AUC_ROC",
    "AUC_PR",
    "MCC",
)
REGRESSION_METRICS = ("MAE", "RMSE", "R2", "Pearson")


def positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Re-predict a test CSV with MCPerm's five regression checkpoints, "
            "then report regression and threshold-derived binary metrics."
        )
    )
    parser.add_argument(
        "--test-csv",
        type=Path,
        required=True,
        help="Test dataset containing SMILES and the continuous target column.",
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        required=True,
        help="Completed training run containing config and five checkpoints.",
    )
    parser.add_argument(
        "--target-column",
        help=(
            "Continuous target column in the test CSV. If omitted, use the "
            "regression target recorded in the training configuration."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        help="Configuration file (default: <run-dir>/config_resolved.yaml).",
    )
    parser.add_argument(
        "--checkpoint-dir",
        type=Path,
        help="Checkpoint directory (default: <run-dir>/checkpoints).",
    )
    parser.add_argument(
        "--feature-csv-path",
        type=Path,
        help=(
            "Optional feature-union CSV containing test SMILES and HELM. "
            "Omit it to reuse the feature CSV/cache recorded by training."
        ),
    )
    parser.add_argument(
        "--cache-path",
        type=Path,
        help=(
            "Optional feature cache. With a new feature CSV and no cache path, "
            "a cache path is derived beside that CSV."
        ),
    )
    parser.add_argument(
        "--conformer-dir",
        type=Path,
        help="Optional 3D conformer directory override for new test molecules.",
    )
    parser.add_argument(
        "--rebuild-cache",
        action="store_true",
        help="Intentionally rebuild the selected feature cache.",
    )
    parser.add_argument(
        "--device",
        help="Inference device override, for example cpu, cuda, or cuda:0.",
    )
    parser.add_argument("--batch-size", type=positive_int)
    parser.add_argument("--num-workers", type=int)
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=(
            "Permeability threshold; values >= threshold are positive "
            f"(default: {DEFAULT_THRESHOLD:g})."
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help=(
            "Output directory (default: "
            "<run-dir>/external_test_evaluation/<test-stem>)."
        ),
    )
    args = parser.parse_args(argv)
    if not np.isfinite(args.threshold):
        parser.error("--threshold must be finite")
    if args.num_workers is not None and args.num_workers < 0:
        parser.error("--num-workers must be zero or greater")
    return args


def find_checkpoints(checkpoint_dir: Path) -> list[tuple[int, Path]]:
    """Require one best checkpoint for each of folds 1 through 5."""
    checkpoint_dir = checkpoint_dir.expanduser().resolve()
    if not checkpoint_dir.is_dir():
        raise NotADirectoryError(
            f"Checkpoint directory does not exist: {checkpoint_dir}"
        )
    checkpoints = [
        (fold, checkpoint_dir / f"best_model_fold{fold}.pt")
        for fold in EXPECTED_FOLDS
    ]
    missing = [str(path) for _, path in checkpoints if not path.is_file()]
    if missing:
        raise FileNotFoundError(
            "The five-fold ensemble is incomplete; missing checkpoint(s): "
            + ", ".join(missing)
        )
    return checkpoints


def predict_test_set(
    *,
    test_csv: Path,
    run_dir: Path,
    output_dir: Path,
    target_column: str | None = None,
    config_path: Path | None = None,
    checkpoint_dir: Path | None = None,
    feature_csv_path: Path | None = None,
    cache_path: Path | None = None,
    conformer_dir: Path | None = None,
    rebuild_cache: bool = False,
    device_name: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> Dict[str, object]:
    """Load five trained folds and generate fresh predictions for ``test_csv``."""
    run_dir = run_dir.expanduser().resolve()
    test_csv = test_csv.expanduser().resolve()
    output_dir = output_dir.expanduser().resolve()
    if not run_dir.is_dir():
        raise NotADirectoryError(f"Training run directory does not exist: {run_dir}")
    if not test_csv.is_file():
        raise FileNotFoundError(f"Test CSV does not exist: {test_csv}")

    feature_csv_path = (
        feature_csv_path.expanduser().resolve()
        if feature_csv_path is not None
        else None
    )
    cache_path = (
        cache_path.expanduser().resolve() if cache_path is not None else None
    )
    conformer_dir = (
        conformer_dir.expanduser().resolve()
        if conformer_dir is not None
        else None
    )

    config_path = (
        config_path.expanduser().resolve()
        if config_path is not None
        else run_dir / "config_resolved.yaml"
    )
    checkpoint_dir = (
        checkpoint_dir.expanduser().resolve()
        if checkpoint_dir is not None
        else run_dir / "checkpoints"
    )
    checkpoints = find_checkpoints(checkpoint_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Import the training stack lazily so --help and binary-metric unit tests
    # do not initialize tokenizers, graph libraries, or pretrained models.
    from script.general_utils import set_seed
    from script.train import (
        build_args_from_config,
        evaluate_ensemble_on_test,
        load_or_preprocess,
        load_training_frame,
        resolve_device,
    )

    overrides = {
        "test_csv_path": test_csv,
        "rebuild_cache": bool(rebuild_cache),
    }
    optional_overrides = {
        "regression_target": target_column,
        "feature_csv_path": feature_csv_path,
        "cache_path": cache_path,
        "conformer_dir": conformer_dir,
        "device": device_name,
        "batch_size": batch_size,
        "num_workers": num_workers,
    }
    overrides.update(
        {key: value for key, value in optional_overrides.items() if value is not None}
    )
    args = build_args_from_config(config_path, overrides)
    if args.task_type != "regression":
        raise ValueError(
            "This evaluator requires a regression training run; configured "
            f"task type is {args.task_type!r}"
        )
    if args.num_folds != len(EXPECTED_FOLDS):
        raise ValueError(
            f"This evaluator requires exactly five folds; config has {args.num_folds}"
        )

    # A custom feature CSV must use a separate/derived cache unless the caller
    # explicitly selected a cache that matches it.
    if feature_csv_path is not None and cache_path is None:
        args.cache_path = None
    args.run_dir = run_dir
    args.results_dir = output_dir
    args.checkpoint_dir = checkpoint_dir
    args.resume_run = None
    args.strict_preprocessing = True

    test_frame = load_training_frame(
        test_csv,
        target_column=args.target_column,
        task_type="regression",
        helm_enabled=False,
        helm_column=args.helm_column,
    )
    dataset, resolved_cache_path, _ = load_or_preprocess(args, test_frame)
    requested_smiles = set(test_frame["SMILES"])
    materialized_smiles = set(dataset.smiles)
    if requested_smiles != materialized_smiles or len(dataset) != len(test_frame):
        missing = sorted(requested_smiles - materialized_smiles)
        unexpected = sorted(materialized_smiles - requested_smiles)
        raise RuntimeError(
            "The feature cache does not exactly cover the supplied test CSV: "
            f"missing={missing[:5]}, unexpected={unexpected[:5]}. For new "
            "molecules, supply --feature-csv-path (including SMILES and HELM), "
            "--conformer-dir when 3D is enabled, and optionally --cache-path."
        )

    device = resolve_device(args.device)
    set_seed(args.seed, deterministic=args.deterministic)
    test_indices = np.arange(len(dataset), dtype=np.int64)
    evaluate_ensemble_on_test(
        args,
        dataset,
        test_indices,
        device,
        checkpoints,
        results_dir=output_dir,
    )
    prediction_path = output_dir / "ensemble_test_predictions.csv"
    if not prediction_path.is_file():
        raise RuntimeError(f"Prediction output was not created: {prediction_path}")
    return {
        "prediction_path": prediction_path,
        "target_column": args.target_column,
        "cache_path": resolved_cache_path,
        "fold_regression_metrics": output_dir / "best_checkpoint_test_metrics.csv",
        "ensemble_regression_metrics": output_dir / "ensemble_test_metrics.csv",
    }


def discover_fold_columns(predictions: pd.DataFrame) -> Dict[int, str]:
    """Return the five fold prediction columns indexed by fold number."""
    fold_columns: Dict[int, str] = {}
    for column in predictions.columns:
        match = FOLD_PREDICTION_PATTERN.fullmatch(str(column))
        if match is None:
            continue
        fold_number = int(match.group(1))
        if fold_number in fold_columns:
            raise ValueError(f"Duplicate prediction column for fold {fold_number}")
        fold_columns[fold_number] = str(column)

    found_folds = tuple(sorted(fold_columns))
    if found_folds != EXPECTED_FOLDS:
        raise ValueError(
            "Prediction file must contain exactly fold_1_prediction through "
            f"fold_5_prediction; found folds {list(found_folds)}"
        )
    return {fold: fold_columns[fold] for fold in EXPECTED_FOLDS}


def infer_target_column(
    predictions: pd.DataFrame,
    requested_target_column: str | None,
) -> str:
    if requested_target_column is not None:
        target_column = requested_target_column.strip()
        if not target_column:
            raise ValueError("--target-column cannot be empty")
        return target_column

    if "target_column" not in predictions.columns:
        raise ValueError(
            "Cannot infer the target column because the prediction file has no "
            "target_column field; pass --target-column explicitly"
        )
    values = (
        predictions["target_column"]
        .dropna()
        .astype(str)
        .str.strip()
    )
    unique_values = sorted(value for value in values.unique() if value)
    if len(unique_values) != 1:
        raise ValueError(
            "Prediction file must identify exactly one target column; found "
            f"{unique_values}. Pass --target-column explicitly."
        )
    return unique_values[0]


def _require_unique_nonempty_identifiers(
    frame: pd.DataFrame,
    column: str,
    source_name: str,
) -> pd.Series:
    if column not in frame.columns:
        raise ValueError(f"{source_name} is missing required column {column!r}")
    identifiers = frame[column].astype("string").str.strip()
    if identifiers.isna().any() or identifiers.eq("").any():
        raise ValueError(f"{source_name} contains an empty {column} value")
    duplicates = identifiers[identifiers.duplicated(keep=False)].unique().tolist()
    if duplicates:
        preview = duplicates[:5]
        raise ValueError(
            f"{source_name} contains duplicate {column} values: {preview}"
        )
    return identifiers


def align_test_and_predictions(
    test_csv: Path,
    predictions: pd.DataFrame,
    target_column: str,
    smiles_column: str,
    fold_columns: Dict[int, str],
) -> pd.DataFrame:
    """Align test targets and fold predictions by a unique SMILES key."""
    test_csv = test_csv.expanduser().resolve()
    if not test_csv.is_file():
        raise FileNotFoundError(f"Test CSV does not exist: {test_csv}")
    test_frame = pd.read_csv(test_csv)
    if test_frame.empty:
        raise ValueError(f"Test CSV is empty: {test_csv}")
    if target_column not in test_frame.columns:
        raise ValueError(
            f"Test CSV does not contain target column {target_column!r}: {test_csv}"
        )

    test_frame = test_frame.copy()
    predictions = predictions.copy()
    test_frame["__smiles_key"] = _require_unique_nonempty_identifiers(
        test_frame, smiles_column, "test CSV"
    )
    predictions["__smiles_key"] = _require_unique_nonempty_identifiers(
        predictions, "SMILES", "prediction file"
    )

    test_keys = set(test_frame["__smiles_key"])
    prediction_keys = set(predictions["__smiles_key"])
    missing_predictions = sorted(test_keys - prediction_keys)
    unexpected_predictions = sorted(prediction_keys - test_keys)
    if missing_predictions or unexpected_predictions:
        raise ValueError(
            "Test/prediction SMILES sets differ: "
            f"missing predictions={missing_predictions[:5]}, "
            f"unexpected predictions={unexpected_predictions[:5]}"
        )

    prediction_columns = ["__smiles_key", *fold_columns.values()]
    if "ensemble_prediction" in predictions.columns:
        prediction_columns.append("ensemble_prediction")
    aligned = test_frame.loc[
        :, [smiles_column, "__smiles_key", target_column]
    ].merge(
        predictions.loc[:, prediction_columns],
        on="__smiles_key",
        how="left",
        validate="one_to_one",
        sort=False,
    )
    aligned = aligned.drop(columns="__smiles_key")
    aligned = aligned.rename(
        columns={smiles_column: "SMILES", target_column: "target_value"}
    )

    numeric_columns = ["target_value", *fold_columns.values()]
    if "ensemble_prediction" in aligned.columns:
        numeric_columns.append("ensemble_prediction")
    for column in numeric_columns:
        try:
            aligned[column] = pd.to_numeric(aligned[column], errors="raise")
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Column {column!r} contains non-numeric values") from exc
        if not np.isfinite(aligned[column].to_numpy(dtype=np.float64)).all():
            raise ValueError(f"Column {column!r} contains non-finite values")
    return aligned


def _safe_ratio(numerator: int, denominator: int) -> float:
    return float(numerator / denominator) if denominator else float("nan")


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    scores: np.ndarray,
) -> Dict[str, float | int]:
    """Compute hard-label and score-based binary classification metrics."""
    y_true = np.asarray(y_true, dtype=np.int64)
    y_pred = np.asarray(y_pred, dtype=np.int64)
    scores = np.asarray(scores, dtype=np.float64)
    if not (y_true.shape == y_pred.shape == scores.shape):
        raise ValueError("y_true, y_pred, and scores must have equal shapes")
    if y_true.ndim != 1 or y_true.size == 0:
        raise ValueError("Binary metrics require non-empty one-dimensional inputs")
    if not np.isfinite(scores).all():
        raise ValueError("Binary metric scores must be finite")

    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    if np.unique(y_true).size == 2:
        auc_roc = float(roc_auc_score(y_true, scores))
        auc_pr = float(average_precision_score(y_true, scores))
    else:
        auc_roc = float("nan")
        auc_pr = float("nan")

    return {
        "Samples": int(y_true.size),
        "Positive_Samples": int(y_true.sum()),
        "Negative_Samples": int((y_true == 0).sum()),
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "ACC": float(accuracy_score(y_true, y_pred)),
        "Balanced_ACC": float(balanced_accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall_Sensitivity": float(
            recall_score(y_true, y_pred, zero_division=0)
        ),
        "Specificity": _safe_ratio(int(tn), int(tn + fp)),
        "NPV": _safe_ratio(int(tn), int(tn + fn)),
        "F1_Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "AUC_ROC": auc_roc,
        "AUC_PR": auc_pr,
        "MCC": float(matthews_corrcoef(y_true, y_pred)),
    }


def evaluate_binary_predictions(
    *,
    test_csv: Path,
    prediction_path: Path,
    output_dir: Path,
    target_column: str | None = None,
    smiles_column: str = "SMILES",
    threshold: float = DEFAULT_THRESHOLD,
) -> Dict[str, Path]:
    """Threshold fresh regression predictions and write binary artifacts."""
    if not np.isfinite(threshold):
        raise ValueError("threshold must be finite")
    prediction_path = prediction_path.expanduser().resolve()
    if not prediction_path.is_file():
        raise FileNotFoundError(f"Prediction CSV does not exist: {prediction_path}")
    predictions = pd.read_csv(prediction_path)
    if predictions.empty:
        raise ValueError(f"Prediction file is empty: {prediction_path}")
    fold_columns = discover_fold_columns(predictions)
    target_column = infer_target_column(predictions, target_column)
    aligned = align_test_and_predictions(
        test_csv,
        predictions,
        target_column,
        smiles_column,
        fold_columns,
    )

    y_true = (aligned["target_value"].to_numpy(dtype=np.float64) >= threshold).astype(
        np.int64
    )
    output_predictions = aligned.loc[:, ["SMILES", "target_value"]].copy()
    output_predictions.insert(2, "threshold", threshold)
    output_predictions.insert(3, "true_label", y_true)

    metric_rows = []
    fold_score_arrays = []
    for fold_number, column in fold_columns.items():
        scores = aligned[column].to_numpy(dtype=np.float64)
        y_pred = (scores >= threshold).astype(np.int64)
        fold_score_arrays.append(scores)
        metric_rows.append(
            {
                "model": f"fold_{fold_number}",
                "threshold": threshold,
                **compute_binary_metrics(y_true, y_pred, scores),
            }
        )
        output_predictions[column] = scores
        output_predictions[f"fold_{fold_number}_label"] = y_pred

    ensemble_scores = np.stack(fold_score_arrays, axis=0).mean(axis=0)
    if "ensemble_prediction" in aligned.columns:
        recorded_ensemble = aligned["ensemble_prediction"].to_numpy(
            dtype=np.float64
        )
        if not np.allclose(
            ensemble_scores, recorded_ensemble, rtol=1e-7, atol=1e-9
        ):
            max_difference = float(
                np.max(np.abs(ensemble_scores - recorded_ensemble))
            )
            raise ValueError(
                "Recorded ensemble_prediction does not equal the mean of the "
                f"five fold predictions; maximum difference={max_difference:g}"
            )
    ensemble_labels = (ensemble_scores >= threshold).astype(np.int64)
    metric_rows.append(
        {
            "model": "ensemble_5fold_mean",
            "threshold": threshold,
            **compute_binary_metrics(y_true, ensemble_labels, ensemble_scores),
        }
    )
    output_predictions["ensemble_prediction"] = ensemble_scores
    output_predictions["ensemble_label"] = ensemble_labels

    metrics = pd.DataFrame(metric_rows)
    fold_metrics = metrics.loc[metrics["model"].str.startswith("fold_")]
    summary = pd.DataFrame(
        {
            "metric": SUMMARY_METRICS,
            "fold_mean": [
                fold_metrics[metric].mean(skipna=True) for metric in SUMMARY_METRICS
            ],
            "fold_std": [
                fold_metrics[metric].std(skipna=True, ddof=1)
                for metric in SUMMARY_METRICS
            ],
        }
    )

    resolved_output_dir = output_dir.expanduser().resolve()
    resolved_output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = resolved_output_dir / "binary_classification_metrics.csv"
    summary_path = resolved_output_dir / "binary_classification_fold_summary.csv"
    predictions_path = (
        resolved_output_dir / "binary_classification_predictions.csv"
    )
    metrics.to_csv(metrics_path, index=False)
    summary.to_csv(summary_path, index=False)
    output_predictions.to_csv(predictions_path, index=False)

    return {
        "source_predictions": prediction_path,
        "binary_metrics": metrics_path,
        "binary_summary": summary_path,
        "binary_predictions": predictions_path,
    }


def evaluate(
    *,
    test_csv: Path,
    run_dir: Path,
    target_column: str | None = None,
    threshold: float = DEFAULT_THRESHOLD,
    output_dir: Path | None = None,
    config_path: Path | None = None,
    checkpoint_dir: Path | None = None,
    feature_csv_path: Path | None = None,
    cache_path: Path | None = None,
    conformer_dir: Path | None = None,
    rebuild_cache: bool = False,
    device_name: str | None = None,
    batch_size: int | None = None,
    num_workers: int | None = None,
) -> Dict[str, object]:
    """Re-predict the supplied test set, then compute regression/binary metrics."""
    run_dir = run_dir.expanduser().resolve()
    test_csv = test_csv.expanduser().resolve()
    resolved_output_dir = (
        output_dir.expanduser().resolve()
        if output_dir is not None
        else run_dir / "external_test_evaluation" / test_csv.stem
    )
    inference_paths = predict_test_set(
        test_csv=test_csv,
        run_dir=run_dir,
        output_dir=resolved_output_dir,
        target_column=target_column,
        config_path=config_path,
        checkpoint_dir=checkpoint_dir,
        feature_csv_path=feature_csv_path,
        cache_path=cache_path,
        conformer_dir=conformer_dir,
        rebuild_cache=rebuild_cache,
        device_name=device_name,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    binary_paths = evaluate_binary_predictions(
        test_csv=test_csv,
        prediction_path=inference_paths["prediction_path"],
        output_dir=resolved_output_dir,
        target_column=str(inference_paths["target_column"]),
        threshold=threshold,
    )
    return {**inference_paths, **binary_paths, "output_dir": resolved_output_dir}


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    paths = evaluate(
        test_csv=args.test_csv,
        run_dir=args.run_dir,
        target_column=args.target_column,
        threshold=args.threshold,
        output_dir=args.output_dir,
        config_path=args.config,
        checkpoint_dir=args.checkpoint_dir,
        feature_csv_path=args.feature_csv_path,
        cache_path=args.cache_path,
        conformer_dir=args.conformer_dir,
        rebuild_cache=args.rebuild_cache,
        device_name=args.device,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
    )
    fold_regression = pd.read_csv(paths["fold_regression_metrics"])
    ensemble_regression = pd.read_csv(paths["ensemble_regression_metrics"])
    fold_regression.insert(
        0, "model", fold_regression["fold"].map(lambda fold: f"fold_{int(fold)}")
    )
    ensemble_regression.insert(0, "model", "ensemble_5fold_mean")
    regression_metrics = pd.concat(
        [fold_regression, ensemble_regression], ignore_index=True, sort=False
    )
    binary_metrics = pd.read_csv(paths["binary_metrics"])
    display_columns = ["model", *SUMMARY_METRICS]
    print(f"Fresh prediction output: {paths['source_predictions']}")
    print(f"Feature cache: {paths['cache_path']}")
    print("Regression metrics:")
    print(
        regression_metrics.loc[:, ["model", *REGRESSION_METRICS]].to_string(
            index=False, float_format="%.4f"
        )
    )
    print(
        f"Positive/permeable rule: target and prediction >= {args.threshold:g}"
    )
    print("Binary classification metrics:")
    print(
        binary_metrics.loc[:, display_columns].to_string(
            index=False, float_format="%.4f"
        )
    )
    print(f"All outputs: {paths['output_dir']}")


if __name__ == "__main__":
    main()
