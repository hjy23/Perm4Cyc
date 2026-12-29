"""Fine-tune a trained PAMPA MCPerm ensemble on another permeability assay.

The default transfer strategy keeps fold identities aligned: target fold N is
initialized from ``best_model_foldN.pt`` in the PAMPA source run.  A single
explicit checkpoint can be supplied when the same source model should
initialize every target fold.
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, Mapping, Sequence

import torch
import yaml
from loguru import logger


PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from script import train as training
from script.general_utils import load_model, set_seed
from script.model import GraphormerModelForCL
from utils.graph_algorithms import backend_name as graph_backend_name


FINETUNING_CONFIG_VERSION = 1
FINETUNE_MODES = ("full", "heads", "head")
ASSAY_ALIASES = {
    "caco2": "Caco2",
    "caco-2": "Caco2",
    "mdck": "MDCK",
    "rrck": "RRCK",
}
ARCHITECTURE_ATTRIBUTES = (
    "task_type",
    "sequence_enabled",
    "graph_2d_enabled",
    "graph_3d_enabled",
    "helm_enabled",
    "model_name",
    "helm_model_name",
    "gnn_hidden_size",
    "graph_2d_model",
    "graph_3d_model",
    "graph_num_layers",
    "graph_num_heads",
    "graph_intermediate_size",
    "graph_dropout",
    "torchmd_num_rbf",
    "torchmd_cutoff_lower",
    "torchmd_cutoff_upper",
    "torchmd_max_neighbors",
    "torchmd_max_z",
    "max_degree",
    "multi_hop_max_dist",
    "max_spd",
    "cl_enabled",
    "cl_intra_enabled",
    "cl_cross_enabled",
    "cl_projection_dim",
    "conformer_pooling",
    "conformer_attention_hidden_size",
)


def assay_name(value: str) -> str:
    """Normalize CLI assay spellings to the dataset column/file convention."""
    normalized = str(value).strip().lower()
    try:
        return ASSAY_ALIASES[normalized]
    except KeyError as exc:
        supported = ", ".join(sorted(set(ASSAY_ALIASES.values())))
        raise argparse.ArgumentTypeError(
            f"unsupported target assay {value!r}; choose one of: {supported}"
        ) from exc


def _resolved_path(value: str | Path) -> Path:
    return Path(value).expanduser().resolve()


def _load_finetuning_metadata(run_dir: Path) -> Mapping[str, object]:
    metadata_path = run_dir / "finetuning_resolved.yaml"
    if not metadata_path.is_file():
        raise FileNotFoundError(
            "Fine-tuning resume metadata does not exist: " f"{metadata_path}"
        )
    with metadata_path.open("r", encoding="utf-8") as handle:
        metadata = yaml.safe_load(handle)
    if not isinstance(metadata, Mapping):
        raise ValueError(f"Invalid fine-tuning metadata: {metadata_path}")
    if metadata.get("finetuning_config_version") != FINETUNING_CONFIG_VERSION:
        raise ValueError(
            "Unsupported fine-tuning metadata version: "
            f"{metadata.get('finetuning_config_version')}"
        )
    return metadata


def _validate_resume_value(
    parser: argparse.ArgumentParser,
    name: str,
    supplied,
    recorded,
) -> None:
    if supplied is None:
        return
    if name.endswith("run") or name.endswith("checkpoint"):
        supplied = str(_resolved_path(supplied))
        recorded = str(_resolved_path(recorded)) if recorded is not None else None
    if supplied != recorded:
        parser.error(
            f"Resume override for {name!r} does not match the recorded value: "
            f"supplied={supplied!r}, recorded={recorded!r}"
        )


def get_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse transfer-specific arguments and all regular ``train.py`` overrides."""
    parser = argparse.ArgumentParser(
        description=(
            "Fine-tune PAMPA fold checkpoints on Caco2, MDCK, or RRCK. "
            "Unrecognized options are forwarded to script/train.py."
        ),
        epilog=(
            "Examples: --num-epochs 50 --learning-rate 1e-5 --device cuda:0 "
            "--fold 1. Use script/train.py --help for the complete shared "
            "override list."
        ),
    )
    parser.add_argument(
        "--source-run",
        type=Path,
        help="Completed PAMPA run containing config_resolved.yaml and checkpoints/.",
    )
    parser.add_argument(
        "--source-checkpoint",
        type=Path,
        help=(
            "Optional state-dict checkpoint used for every target fold. By "
            "default, target fold N uses source-run/checkpoints/best_model_foldN.pt."
        ),
    )
    parser.add_argument(
        "--target-assay",
        type=assay_name,
        help="Target assay: Caco2 (or Caco-2), MDCK, or RRCK.",
    )
    parser.add_argument(
        "--finetune-mode",
        choices=FINETUNE_MODES,
        help=(
            "full updates all normally trainable parameters; heads updates the "
            "prediction and contrastive projection heads; head updates only the "
            "prediction head and optimizes no contrastive loss. Default: full."
        ),
    )
    parser.add_argument(
        "--config",
        type=Path,
        help=(
            "Target training config. Defaults to the PAMPA source run's "
            "config_resolved.yaml for a new transfer run."
        ),
    )
    parser.add_argument(
        "--resume-run",
        type=Path,
        help="Existing fine-tuning run directory to continue in place.",
    )

    transfer_args, training_argv = parser.parse_known_args(argv)
    resume_run = (
        _resolved_path(transfer_args.resume_run)
        if transfer_args.resume_run is not None
        else None
    )

    if resume_run is not None:
        if not resume_run.is_dir():
            parser.error(f"Fine-tuning run directory does not exist: {resume_run}")
        try:
            metadata = _load_finetuning_metadata(resume_run)
        except (OSError, TypeError, ValueError, yaml.YAMLError) as exc:
            parser.error(str(exc))

        recorded_source_run = metadata.get("source_run")
        recorded_source_checkpoint = metadata.get("source_checkpoint")
        recorded_target_assay = metadata.get("target_assay")
        recorded_mode = metadata.get("finetune_mode")
        _validate_resume_value(
            parser, "source_run", transfer_args.source_run, recorded_source_run
        )
        _validate_resume_value(
            parser,
            "source_checkpoint",
            transfer_args.source_checkpoint,
            recorded_source_checkpoint,
        )
        _validate_resume_value(
            parser,
            "target_assay",
            transfer_args.target_assay,
            recorded_target_assay,
        )
        _validate_resume_value(
            parser, "finetune_mode", transfer_args.finetune_mode, recorded_mode
        )

        source_run = _resolved_path(str(recorded_source_run))
        source_checkpoint = (
            _resolved_path(str(recorded_source_checkpoint))
            if recorded_source_checkpoint is not None
            else None
        )
        target_assay = assay_name(str(recorded_target_assay))
        finetune_mode = str(recorded_mode)
        shared_argv = ["--resume-run", str(resume_run)]
        if transfer_args.config is not None:
            shared_argv.extend(["--config", str(transfer_args.config)])
        shared_argv.extend(training_argv)
    else:
        if transfer_args.source_run is None:
            parser.error("--source-run is required for a new fine-tuning run")
        if transfer_args.target_assay is None:
            parser.error("--target-assay is required for a new fine-tuning run")

        source_run = _resolved_path(transfer_args.source_run)
        source_checkpoint = (
            _resolved_path(transfer_args.source_checkpoint)
            if transfer_args.source_checkpoint is not None
            else None
        )
        target_assay = transfer_args.target_assay
        finetune_mode = transfer_args.finetune_mode or "full"
        config_path = (
            _resolved_path(transfer_args.config)
            if transfer_args.config is not None
            else source_run / "config_resolved.yaml"
        )
        target_prefix = f"CycPeptMPDB_Peptide_Assay_{target_assay}_processed"
        shared_argv = [
            "--config",
            str(config_path),
            "--run-name",
            f"MCPerm_{target_assay}_from_PAMPA_{finetune_mode}",
            "--train-csv-path",
            str(PROJECT_ROOT / "data" / f"{target_prefix}_train.csv"),
            "--test-csv-path",
            str(PROJECT_ROOT / "data" / f"{target_prefix}_test.csv"),
            "--regression-target",
            target_assay,
            *training_argv,
        ]

    if not source_run.is_dir():
        parser.error(f"PAMPA source run directory does not exist: {source_run}")
    source_config_path = source_run / "config_resolved.yaml"
    if not source_config_path.is_file():
        parser.error(f"PAMPA source config does not exist: {source_config_path}")
    if finetune_mode not in FINETUNE_MODES:
        parser.error(f"Unknown fine-tuning mode: {finetune_mode}")

    try:
        args = training.get_args(shared_argv)
    except SystemExit:
        raise
    args.finetune_source_run = source_run
    args.finetune_source_config = source_config_path.resolve()
    args.finetune_source_checkpoint = source_checkpoint
    args.finetune_target_assay = target_assay
    args.finetune_mode = finetune_mode
    args.finetune_cl_loss_weight = (
        0.0 if finetune_mode == "head" else float(args.cl_loss_weight)
    )
    return args


def source_checkpoint_path(args: argparse.Namespace, fold_number: int) -> Path:
    """Resolve the source checkpoint for one target fold."""
    if args.finetune_source_checkpoint is not None:
        return args.finetune_source_checkpoint.expanduser().resolve()
    return (
        args.finetune_source_run / "checkpoints" / f"best_model_fold{fold_number}.pt"
    ).resolve()


def selected_fold_numbers(args: argparse.Namespace) -> Sequence[int]:
    if args.fold is not None:
        return (int(args.fold),)
    return tuple(range(1, args.num_folds + 1))


def validate_source_checkpoints(args: argparse.Namespace) -> None:
    """Fail before allocating a run directory when source weights are missing."""
    missing = [
        path
        for path in (
            source_checkpoint_path(args, fold_number)
            for fold_number in selected_fold_numbers(args)
        )
        if not path.is_file()
    ]
    if missing:
        formatted = "\n".join(f"  - {path}" for path in missing)
        raise FileNotFoundError(f"Source checkpoint(s) do not exist:\n{formatted}")


def validate_architecture_compatibility(args: argparse.Namespace) -> None:
    """Check cheap config-level invariants before strict checkpoint loading."""
    source_args = training.build_args_from_config(args.finetune_source_config)
    mismatches = {}
    for attribute in ARCHITECTURE_ATTRIBUTES:
        source_value = getattr(source_args, attribute)
        target_value = getattr(args, attribute)
        if source_value != target_value:
            mismatches[attribute] = {
                "source": source_value,
                "target": target_value,
            }

    source_cl_structure = (
        bool(source_args.cl_loss_weight > 0),
        bool(source_args.cl_intra_weight > 0),
        bool(source_args.cl_cross_weight > 0),
    )
    target_cl_structure = (
        bool(args.cl_loss_weight > 0),
        bool(args.cl_intra_weight > 0),
        bool(args.cl_cross_weight > 0),
    )
    if source_cl_structure != target_cl_structure:
        mismatches["contrastive_head_structure"] = {
            "source": source_cl_structure,
            "target": target_cl_structure,
        }
    if mismatches:
        details = "; ".join(
            f"{name}: {values['source']!r} -> {values['target']!r}"
            for name, values in mismatches.items()
        )
        raise ValueError(
            "Target model architecture is incompatible with the PAMPA "
            f"checkpoints ({details}). Use the source run's resolved config and "
            "override only data/training settings."
        )


def configure_trainable_parameters(
    model: GraphormerModelForCL,
    mode: str,
) -> Dict[str, int]:
    """Apply a fine-tuning scope and report parameter counts."""
    if mode not in FINETUNE_MODES:
        raise ValueError(f"Unsupported fine-tuning mode: {mode}")

    if mode != "full":
        model.requires_grad_(False)
        model.classifier.requires_grad_(True)
        if mode == "heads":
            model.intra_projection_heads.requires_grad_(True)
            model.cross_projection_heads.requires_grad_(True)
            model.log_temp.requires_grad_(bool(model.contrastive_enabled))

    total_parameters = sum(parameter.numel() for parameter in model.parameters())
    trainable_parameters = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    if trainable_parameters == 0:
        raise ValueError(f"Fine-tuning mode {mode!r} selected no parameters")
    return {
        "total_parameters": total_parameters,
        "trainable_parameters": trainable_parameters,
        "frozen_parameters": total_parameters - trainable_parameters,
    }


def keep_frozen_backbones_in_eval_mode(
    model: GraphormerModelForCL,
    mode: str,
) -> None:
    """Disable encoder dropout/state updates while training frozen heads."""
    if mode == "full":
        return
    for module_name in (
        "graphormer_2d",
        "graphgps_2d",
        "graphormer_3d",
        "graphgps_3d",
        "torchmd_et_3d",
        "clm",
        "helm_model",
        "conformer_pool",
    ):
        module = getattr(model, module_name, None)
        if module is not None:
            module.eval()


def make_model_setup(args: argparse.Namespace):
    """Create the fold initializer consumed by the shared training loop."""

    def setup(
        model: GraphormerModelForCL,
        fold_number: int,
        device: torch.device,
        resuming_fold_state: bool,
    ) -> None:
        checkpoint_path = source_checkpoint_path(args, fold_number)
        if not resuming_fold_state:
            load_model(model, checkpoint_path, device)
            logger.info(
                "Initialized target fold {} from PAMPA checkpoint: {}",
                fold_number,
                checkpoint_path,
            )
        else:
            logger.info(
                "Target fold {} will restore its fine-tuning state; PAMPA "
                "initialization is not reapplied",
                fold_number,
            )

        counts = configure_trainable_parameters(model, args.finetune_mode)
        trainable_percent = (
            100.0 * counts["trainable_parameters"] / counts["total_parameters"]
        )
        logger.info(
            "Fine-tuning scope | mode={} trainable={}/{} ({:.2f}%) frozen={}",
            args.finetune_mode,
            counts["trainable_parameters"],
            counts["total_parameters"],
            trainable_percent,
            counts["frozen_parameters"],
        )

    return setup


def _checkpoint_inventory(args: argparse.Namespace) -> Dict[str, object]:
    inventory: Dict[str, object] = {}
    for fold_number in selected_fold_numbers(args):
        checkpoint_path = source_checkpoint_path(args, fold_number)
        inventory[f"fold_{fold_number}"] = {
            "path": str(checkpoint_path),
            "sha256": training.sha256_file(checkpoint_path),
        }
    return inventory


def write_finetuning_metadata(args: argparse.Namespace) -> Path:
    """Persist the transfer lineage separately from the shared train config."""
    metadata_path = args.run_dir / "finetuning_resolved.yaml"
    temporary_path = metadata_path.with_name(f".{metadata_path.name}.tmp")
    payload = {
        "finetuning_config_version": FINETUNING_CONFIG_VERSION,
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "source_run": str(args.finetune_source_run),
        "source_config": str(args.finetune_source_config),
        "source_config_sha256": training.sha256_file(args.finetune_source_config),
        "source_checkpoint": (
            str(args.finetune_source_checkpoint)
            if args.finetune_source_checkpoint is not None
            else None
        ),
        "checkpoint_strategy": (
            "single_checkpoint_for_all_target_folds"
            if args.finetune_source_checkpoint is not None
            else "matching_source_and_target_fold_numbers"
        ),
        "source_checkpoints": _checkpoint_inventory(args),
        "target_assay": args.finetune_target_assay,
        "finetune_mode": args.finetune_mode,
        "configured_contrastive_loss_weight": float(args.cl_loss_weight),
        "effective_contrastive_loss_weight": float(args.finetune_cl_loss_weight),
    }
    try:
        with temporary_path.open("w", encoding="utf-8") as handle:
            yaml.safe_dump(
                payload,
                handle,
                allow_unicode=True,
                sort_keys=False,
            )
        temporary_path.replace(metadata_path)
    finally:
        if temporary_path.exists():
            temporary_path.unlink()
    return metadata_path


def main(argv: Sequence[str] | None = None) -> None:
    args = get_args(argv)
    validate_architecture_compatibility(args)
    validate_source_checkpoints(args)
    run_dir = (
        training.open_run_directory(args)
        if args.resume_run is not None
        else training.create_run_directory(args)
    )
    log_path = training.configure_logging(args)

    try:
        if args.resume_run is None:
            training.backup_source_code(args)
        else:
            logger.info("Resuming fine-tuning run in place: {}", run_dir)
        set_seed(args.seed, deterministic=args.deterministic)
        device = training.resolve_device(args.device)
        initial_cache_path = args.cache_path or training.default_cache_path(args)
        resolved_config_path = (
            training.write_resolved_config(args, device, initial_cache_path)
            if args.resume_run is None
            else args.config_path
        )
        finetuning_metadata_path = (
            write_finetuning_metadata(args)
            if args.resume_run is None
            else args.run_dir / "finetuning_resolved.yaml"
        )

        logger.info("Fine-tuning run directory: {}", run_dir)
        logger.info("Log file: {}", log_path)
        logger.info("Resolved target config: {}", resolved_config_path)
        logger.info("Transfer metadata: {}", finetuning_metadata_path)
        logger.info(
            "Transfer settings | source_run={} target_assay={} mode={} "
            "configured_cl_weight={} effective_cl_weight={}",
            args.finetune_source_run,
            args.finetune_target_assay,
            args.finetune_mode,
            args.cl_loss_weight,
            args.finetune_cl_loss_weight,
        )
        logger.info(
            "Target task | type={} target_column={} train={} test={}",
            args.task_type,
            args.target_column,
            args.train_csv_path,
            args.test_csv_path,
        )
        logger.info(
            "Training settings | device={} folds={} selected_fold={} epochs={} "
            "batch_size={} learning_rate={} workers={} amp={}",
            device,
            args.num_folds,
            args.fold or "all",
            args.num_epochs,
            args.batch_size,
            args.learning_rate,
            args.num_workers,
            bool(args.amp and device.type == "cuda"),
        )
        logger.info("Graph preprocessing backend: {}", graph_backend_name())

        train_frame, test_frame, frame = training.load_training_partitions(args)
        logger.info(
            "Loaded target assay | rows={} targets={} train_rows={} test_rows={}",
            len(frame),
            training.describe_targets(frame["target"], args.task_type),
            len(train_frame),
            len(test_frame),
        )
        dataset, cache_path, failure_path = training.load_or_preprocess(args, frame)
        if len(dataset) != len(frame):
            logger.warning(
                "Fine-tuning with {}/{} successfully preprocessed row(s); "
                "failure report: {}",
                len(dataset),
                len(frame),
                failure_path,
            )

        training_indices, test_indices = training.predefined_split_indices(
            args,
            dataset,
            train_frame,
            test_frame,
        )
        training.write_holdout_split(
            args,
            dataset,
            training_indices,
            test_indices,
        )
        if args.resume_run is None:
            training.write_resolved_config(args, device, cache_path)

        fold_rows = []
        model_setup = make_model_setup(args)
        train_mode_setup = lambda model: keep_frozen_backbones_in_eval_mode(
            model, args.finetune_mode
        )
        for fold_index, train_indices, validation_indices in training.selected_splits(
            args,
            dataset,
            training_indices,
        ):
            fold_rows.append(
                training.train_one_fold(
                    args,
                    fold_index,
                    train_indices,
                    validation_indices,
                    test_indices,
                    dataset,
                    device,
                    model_setup=model_setup,
                    train_mode_setup=train_mode_setup,
                    contrastive_loss_weight=args.finetune_cl_loss_weight,
                )
            )
        training.write_run_outputs(args, fold_rows)

        checkpoints = [
            (fold_number, args.output_dir / f"best_model_fold{fold_number}.pt")
            for fold_number in range(1, args.num_folds + 1)
        ]
        if all(path.is_file() for _, path in checkpoints):
            training.evaluate_ensemble_on_test(
                args,
                dataset,
                test_indices,
                device,
                checkpoints,
            )
        else:
            available = [
                fold_number for fold_number, path in checkpoints if path.is_file()
            ]
            logger.warning(
                "Skipped final ensemble because fine-tuned checkpoints exist "
                "for folds {} instead of all {} folds",
                available,
                args.num_folds,
            )
        if args.resume_run is None:
            training.write_resolved_config(args, device, cache_path)
        logger.success("Fine-tuning completed successfully: {}", run_dir)
    except Exception:
        logger.exception("Fine-tuning failed: {}", run_dir)
        raise
    finally:
        logger.complete()
        logger.remove()


if __name__ == "__main__":
    main()
