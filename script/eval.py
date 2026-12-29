"""Evaluate MCPerm fold checkpoints and their holdout-test ensemble."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Dict, List, Sequence

import pandas as pd
import torch
from loguru import logger
from torch.utils.data import Subset


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script.general_utils import load_model, set_seed
from script.model import GraphormerModelForCL
from script.train import (
    CL_CROSS_MODAL_SCOPES,
    CL_LOSS_REDUCTIONS,
    CONFORMER_POOLING_MODES,
    build_args_from_config,
    create_graphormer_config,
    create_prediction_criterion,
    evaluate_ensemble_on_test,
    load_or_preprocess,
    load_training_partitions,
    make_data_loader,
    positive_int,
    predefined_split_indices,
    resolve_device,
    run_validation,
    selected_splits,
    task_metric_names,
    validate_config_args,
)


def get_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate MCPerm checkpoints using YAML configuration."
    )
    parser.add_argument(
        "--run-dir",
        type=Path,
        help="Training run directory; uses its config_resolved.yaml and checkpoints.",
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Config override. Defaults to <run-dir>/config_resolved.yaml or config.yaml.",
    )
    parser.add_argument("--checkpoint-dir", type=Path)
    parser.add_argument("--results-dir", type=Path)

    parser.add_argument("--device")
    parser.add_argument(
        "--task-type", choices=("classification", "regression")
    )
    parser.add_argument("--classification-target")
    parser.add_argument("--regression-target")
    parser.add_argument("--fold", type=positive_int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--batch-size", type=positive_int)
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
    parser.add_argument("--cache-path", type=Path)
    parser.add_argument(
        "--rebuild-cache", action=argparse.BooleanOptionalAction, default=None
    )
    parser.add_argument(
        "--strict-preprocessing",
        action=argparse.BooleanOptionalAction,
        default=None,
    )

    cli_args = parser.parse_args(argv)
    run_dir = cli_args.run_dir.expanduser().resolve() if cli_args.run_dir else None
    if run_dir is not None and not run_dir.is_dir():
        parser.error(f"Run directory does not exist: {run_dir}")

    config_path = cli_args.config
    if config_path is None:
        config_path = (
            run_dir / "config_resolved.yaml"
            if run_dir is not None
            else PROJECT_ROOT / "config.yaml"
        )
    overrides = {
        key: value
        for key, value in vars(cli_args).items()
        if key
        not in {"run_dir", "config", "checkpoint_dir", "results_dir"}
        and value is not None
    }
    try:
        args = build_args_from_config(config_path, overrides)
    except (OSError, TypeError, ValueError) as exc:
        parser.error(str(exc))
    validate_config_args(args, parser)

    args.run_dir = run_dir
    checkpoint_dir = cli_args.checkpoint_dir
    if checkpoint_dir is None:
        checkpoint_dir = (
            run_dir / "checkpoints"
            if run_dir is not None
            else PROJECT_ROOT / "script" / "checkpoints"
        )
    results_dir = cli_args.results_dir
    if results_dir is None:
        results_dir = (
            run_dir / "evaluation"
            if run_dir is not None
            else PROJECT_ROOT / "script" / "results"
        )
    args.checkpoint_dir = checkpoint_dir.expanduser().resolve()
    args.results_dir = results_dir.expanduser().resolve()
    return args


def configure_evaluation_logging(results_dir: Path, level: str) -> Path:
    results_dir.mkdir(parents=True, exist_ok=True)
    log_path = results_dir / "eval.log"
    logger.remove()
    logger.add(
        sys.stderr,
        level=level,
        format=(
            "<green>{time:YYYY-MM-DD HH:mm:ss.SSS}</green> | "
            "<level>{level: <8}</level> | <level>{message}</level>"
        ),
        colorize=True,
    )
    logger.add(
        log_path,
        level=level,
        format="{time:YYYY-MM-DD HH:mm:ss.SSS} | {level: <8} | {message}",
        encoding="utf-8",
        enqueue=True,
    )
    return log_path


def main(argv: Sequence[str] | None = None) -> None:
    args = get_args(argv)
    log_path = configure_evaluation_logging(args.results_dir, args.log_level)
    try:
        device = resolve_device(args.device)
        set_seed(args.seed, deterministic=args.deterministic)
        logger.info("Evaluation log: {}", log_path)
        logger.info("Config: {}", args.config_path)
        logger.info("Checkpoints: {}", args.checkpoint_dir)

        train_frame, test_frame, frame = load_training_partitions(args)
        dataset, _, _ = load_or_preprocess(args, frame)
        metric_rows: List[Dict[str, object]] = []
        prediction_rows: List[Dict[str, object]] = []
        plotting_data = {"Our": []}
        criterion = create_prediction_criterion(args.task_type, device)
        metric_names = task_metric_names(args.task_type)
        training_indices, test_indices = predefined_split_indices(
            args,
            dataset,
            train_frame,
            test_frame,
        )
        checkpoints = []
        smiles_values = dataset.smiles
        helm_values = dataset.helm if args.helm_enabled else None

        for fold_index, _, validation_indices in selected_splits(
            args, dataset, training_indices
        ):
            fold_number = fold_index + 1
            checkpoint_path = (
                args.checkpoint_dir / f"best_model_fold{fold_number}.pt"
            )
            if not checkpoint_path.is_file():
                raise FileNotFoundError(
                    f"Checkpoint does not exist: {checkpoint_path}"
                )
            checkpoints.append((fold_number, checkpoint_path))

            validation_subset = Subset(dataset, validation_indices.tolist())
            validation_loader = make_data_loader(
                validation_subset,
                args,
                device,
                shuffle=False,
                seed=args.seed + 10_000 + fold_index,
            )
            model = GraphormerModelForCL(create_graphormer_config(args), args).to(
                device
            )
            load_model(model, checkpoint_path, device)
            validation_loss, metrics, targets, values = run_validation(
                model, validation_loader, criterion, device, args.task_type
            )

            metric_rows.append(
                {
                    "fold": fold_number,
                    "task_type": args.task_type,
                    "target_column": args.target_column,
                    "validation_loss": validation_loss,
                    **metrics,
                }
            )
            plotting_data["Our"].append(
                {
                    "true": targets,
                    "prob" if args.task_type == "classification" else "pred": values,
                }
            )
            value_column = (
                "probability" if args.task_type == "classification" else "prediction"
            )
            for dataset_index, target, value in zip(
                validation_indices.tolist(), targets, values
            ):
                row = {
                    "fold": fold_number,
                    "dataset_index": dataset_index,
                    "SMILES": smiles_values[dataset_index],
                    "target": target,
                    "target_column": args.target_column,
                    value_column: value,
                }
                if helm_values is not None:
                    row["HELM_normalized"] = helm_values[dataset_index]
                if args.task_type == "classification":
                    row["prediction"] = int(value >= 0.5)
                prediction_rows.append(row)
            logger.info(
                "Fold {} | validation_loss={:.4f} {}",
                fold_number,
                validation_loss,
                " ".join(
                    f"{name}={metrics[name]:.4f}" for name in metric_names
                ),
            )

        result_suffix = "" if args.fold is None else f"_fold{args.fold}"
        pd.DataFrame(metric_rows).to_csv(
            args.results_dir / f"fold_metrics_eval{result_suffix}.csv",
            index=False,
        )
        pd.DataFrame(prediction_rows).to_csv(
            args.results_dir / f"fold_predictions_eval{result_suffix}.csv",
            index=False,
        )
        torch.save(
            plotting_data,
            args.results_dir / f"cv_results_for_plotting{result_suffix}.pt",
        )
        if len(checkpoints) == args.num_folds:
            evaluate_ensemble_on_test(
                args,
                dataset,
                test_indices,
                device,
                checkpoints,
                results_dir=args.results_dir,
            )
        else:
            logger.warning(
                "Skipped ensemble evaluation because only {}/{} fold(s) were selected",
                len(checkpoints),
                args.num_folds,
            )
        logger.success("Evaluation completed: {}", args.results_dir)
    except Exception:
        logger.exception("Evaluation failed")
        raise
    finally:
        logger.complete()
        logger.remove()


if __name__ == "__main__":
    main()
