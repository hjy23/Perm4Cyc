"""Build trainable assay datasets from CycPeptMPDB data.

By default, the script reads ``CycPeptMPDB_Peptide_All.csv`` once and creates
separate PAMPA, Caco2, MDCK, and RRCK training CSV files. It can also process a
single assay file when ``--value-column`` is supplied or inferred. The
``--combine-assays`` mode produces one assay-agnostic dataset by averaging all
available assay measurements for each unique SMILES.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path
from typing import Dict, Iterable, Optional, Sequence, Tuple

import pandas as pd


DEFAULT_THRESHOLD = -6.0
DEFAULT_MISSING_VALUE = -10.0
DEFAULT_ASSAYS = ("PAMPA", "Caco2", "MDCK", "RRCK")
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "CycPeptMPDB_Peptide_All.csv"
_ASSAY_FILENAME = re.compile(
    r"^CycPeptMPDB_Peptide_Assay_(?P<assay>.+?)(?:_processed)?$"
)


def _require_columns(df: pd.DataFrame, columns: Iterable[str]) -> None:
    """Raise a useful error when required input columns are absent."""
    missing = [column for column in columns if column not in df.columns]
    if missing:
        available = ", ".join(map(str, df.columns))
        raise ValueError(
            f"Missing required column(s): {', '.join(missing)}. "
            f"Available columns: {available}"
        )


def _numeric_series(df: pd.DataFrame, column: str) -> pd.Series:
    """Convert a column to numeric values without modifying the input frame."""
    converted = pd.to_numeric(df[column], errors="coerce")
    invalid = df[column].notna() & converted.isna()
    if invalid.any():
        examples = df.loc[invalid, column].astype(str).head(3).tolist()
        raise ValueError(
            f"Column {column!r} contains {int(invalid.sum())} non-numeric "
            f"value(s), for example: {examples}"
        )
    return converted


def check_duplicates(
    df: pd.DataFrame,
    value_column: str = "PAMPA",
    *,
    smiles_column: str = "SMILES",
    year_column: str = "Year",
    missing_value: float = DEFAULT_MISSING_VALUE,
) -> pd.DataFrame:
    """Clean invalid samples and keep the newest row for each SMILES.

    Rows with a missing target, a target equal to ``missing_value``, or a blank
    SMILES are not usable for supervised training and are removed. If multiple
    rows have the same SMILES and year, the first row from the input is retained
    deterministically.

    Args:
        df: Input assay data.
        value_column: Numeric permeability column used for filtering.
        smiles_column: Column containing SMILES strings.
        year_column: Publication year used to choose the newest duplicate.
        missing_value: Sentinel used by CycPeptMPDB for unavailable measurements.

    Returns:
        A cleaned copy sorted by descending year with unique SMILES values.
    """
    _require_columns(df, (value_column, smiles_column, year_column))

    cleaned = df.copy()
    target = _numeric_series(cleaned, value_column)
    smiles = cleaned[smiles_column].astype("string").str.strip()
    invalid_smiles = smiles.isna() | smiles.eq("")
    missing_targets = target.isna()
    sentinel_targets = target.eq(missing_value)
    keep = ~(invalid_smiles | missing_targets | sentinel_targets)

    # Validate years only for rows that can enter this assay dataset. An All
    # file may contain unrelated rows with no value for the selected assay.
    years = _numeric_series(cleaned.loc[keep], year_column)
    if years.isna().any():
        raise ValueError(
            f"Column {year_column!r} contains {int(years.isna().sum())} "
            f"missing value(s) among usable {value_column} samples; the newest "
            "duplicate cannot be selected."
        )

    print(f"Input samples: {len(cleaned)}")
    print(
        "Removed samples: "
        f"blank SMILES={int(invalid_smiles.sum())}, "
        f"missing {value_column}={int(missing_targets.sum())}, "
        f"{value_column}={missing_value:g}={int(sentinel_targets.sum())}"
    )

    cleaned = cleaned.loc[keep].copy()
    cleaned[smiles_column] = smiles.loc[keep]
    cleaned[value_column] = target.loc[keep]
    cleaned[year_column] = years

    duplicate_rows = int(cleaned[smiles_column].duplicated(keep=False).sum())
    duplicate_groups = int(
        cleaned.loc[
            cleaned[smiles_column].duplicated(keep=False), smiles_column
        ].nunique()
    )
    print(
        "Duplicate SMILES before deduplication: "
        f"rows={duplicate_rows}, groups={duplicate_groups}"
    )

    # Stable sorting makes equal-year tie handling deterministic: keep the first
    # matching row in the original input instead of relying on quicksort order.
    cleaned = (
        cleaned.sort_values(year_column, ascending=False, kind="stable")
        .drop_duplicates(subset=smiles_column, keep="first")
        .reset_index(drop=True)
    )

    if cleaned[smiles_column].duplicated().any():
        raise RuntimeError("Duplicate SMILES remain after deduplication.")

    print(f"Samples after cleaning and deduplication: {len(cleaned)}")
    return cleaned


def label_samples(
    df: pd.DataFrame,
    value_column: str = "PAMPA",
    *,
    threshold: float = DEFAULT_THRESHOLD,
    label_column: str = "label",
) -> pd.DataFrame:
    """Return a copy with a binary label derived from ``value_column``.

    Values greater than or equal to ``threshold`` receive label 1; lower values
    receive label 0. The legacy ``Permeability`` column is replaced at the same
    column position so existing downstream code can continue reading ``label``.
    """
    _require_columns(df, (value_column,))
    labeled = df.copy()
    target = _numeric_series(labeled, value_column)
    if target.isna().any():
        raise ValueError(
            f"Column {value_column!r} contains {int(target.isna().sum())} "
            "missing value(s); clean the data before labeling."
        )

    labels = target.ge(threshold).astype("int8")

    # Make repeated preprocessing safe and avoid duplicate ``label`` columns.
    if label_column in labeled.columns:
        labeled = labeled.drop(columns=label_column)

    if "Permeability" in labeled.columns and label_column != "Permeability":
        position = int(labeled.columns.get_loc("Permeability"))
        labeled = labeled.drop(columns="Permeability")
        labeled.insert(position, label_column, labels)
    else:
        labeled[label_column] = labels

    print(f"Positive samples ({value_column} >= {threshold:g}): {int(labels.sum())}")
    print(f"Negative samples ({value_column} < {threshold:g}): {int((labels == 0).sum())}")
    return labeled


def preprocess_dataframe(
    df: pd.DataFrame,
    value_column: str,
    *,
    threshold: float = DEFAULT_THRESHOLD,
    missing_value: float = DEFAULT_MISSING_VALUE,
    smiles_column: str = "SMILES",
    year_column: str = "Year",
    label_column: str = "label",
) -> pd.DataFrame:
    """Run the complete cleaning and labeling pipeline."""
    cleaned = check_duplicates(
        df,
        value_column,
        smiles_column=smiles_column,
        year_column=year_column,
        missing_value=missing_value,
    )
    return label_samples(
        cleaned,
        value_column,
        threshold=threshold,
        label_column=label_column,
    )


def infer_value_column(input_path: Path) -> str:
    """Infer an assay column such as PAMPA or RRCK from a standard filename."""
    match = _ASSAY_FILENAME.match(input_path.stem)
    if not match:
        raise ValueError(
            "Cannot infer the assay column from the input filename. "
            "Pass --value-column explicitly."
        )
    return match.group("assay")


def default_output_path(input_path: Path) -> Path:
    """Build a non-destructive default output path next to the input CSV."""
    suffix = input_path.suffix or ".csv"
    stem = input_path.stem
    if stem.endswith("_processed"):
        stem = f"{stem}_reprocessed"
    else:
        stem = f"{stem}_processed"
    return input_path.with_name(f"{stem}{suffix}")


def assay_output_path(output_dir: Path, assay: str) -> Path:
    """Return the filename expected by the training and evaluation scripts."""
    return output_dir / f"CycPeptMPDB_Peptide_Assay_{assay}_processed.csv"


def combined_output_path(input_path: Path) -> Path:
    """Return the standard path for the assay-agnostic training dataset."""
    return input_path.with_name("CycPeptMPDB_Peptide_Assay_All_processed.csv")


def _normalize_assays(assays: Sequence[str]) -> Tuple[str, ...]:
    """Validate an ordered collection of assay column names."""
    selected = tuple(assay.strip() for assay in assays if assay.strip())
    if not selected:
        raise ValueError("At least one assay column must be selected.")

    duplicates = sorted({assay for assay in selected if selected.count(assay) > 1})
    if duplicates:
        raise ValueError(f"Duplicate assay name(s): {', '.join(duplicates)}")
    return selected


def preprocess_all_assays(
    input_path: Path = DEFAULT_INPUT,
    output_dir: Optional[Path] = None,
    *,
    assays: Sequence[str] = DEFAULT_ASSAYS,
    threshold: float = DEFAULT_THRESHOLD,
    missing_value: float = DEFAULT_MISSING_VALUE,
    smiles_column: str = "SMILES",
    year_column: str = "Year",
    label_column: str = "label",
) -> Dict[str, Path]:
    """Split one CycPeptMPDB All CSV into trainable assay datasets.

    The input file is loaded once. Each assay is then filtered independently,
    deduplicated by SMILES, labeled from that assay's measurement, and written
    using the filename already consumed by ``train.py`` and ``eval.py``.

    Returns:
        A mapping from assay name to the generated CSV path.
    """
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_path}")

    selected_assays = _normalize_assays(assays)
    destination = (
        input_path.parent
        if output_dir is None
        else Path(output_dir).expanduser().resolve()
    )
    if destination.exists() and not destination.is_dir():
        raise ValueError(f"Output directory is not a directory: {destination}")

    print(f"Input file: {input_path}")
    data = pd.read_csv(input_path, low_memory=False)
    _require_columns(data, (smiles_column, year_column, *selected_assays))

    processed_datasets: Dict[str, pd.DataFrame] = {}
    for assay in selected_assays:
        print(f"\n=== Processing {assay} ===")
        processed = preprocess_dataframe(
            data,
            assay,
            threshold=threshold,
            missing_value=missing_value,
            smiles_column=smiles_column,
            year_column=year_column,
            label_column=label_column,
        )
        if processed.empty:
            raise ValueError(
                f"Assay {assay!r} has no usable samples after preprocessing."
            )
        processed_datasets[assay] = processed

    # Do not write any assay until every selected assay has passed validation.
    destination.mkdir(parents=True, exist_ok=True)
    generated: Dict[str, Path] = {}
    for assay, processed in processed_datasets.items():
        output_path = assay_output_path(destination, assay)
        processed.to_csv(output_path, index=False)
        generated[assay] = output_path
        print(f"Output file: {output_path}")

    return generated


def preprocess_combined_assays(
    input_path: Path = DEFAULT_INPUT,
    output_path: Optional[Path] = None,
    *,
    assays: Sequence[str] = DEFAULT_ASSAYS,
    target_column: str = "permeability",
    threshold: float = DEFAULT_THRESHOLD,
    missing_value: float = DEFAULT_MISSING_VALUE,
    smiles_column: str = "SMILES",
    year_column: str = "Year",
    helm_column: str = "HELM",
    label_column: str = "label",
) -> Path:
    """Create one assay-agnostic row for each unique molecular structure.

    Each assay is cleaned independently first, so a molecule contributes at
    most one measurement from each assay. The remaining numeric measurements
    are averaged by SMILES to form ``target_column``. The binary label is then
    derived from that aggregated target, rather than copied from any individual
    assay. No assay identity is written to the output or consumed by training.

    The newest contributing record supplies ``Year`` and ``HELM``. A
    ``measurement_count`` column records how many assay measurements entered
    the mean, which makes the aggregation auditable without identifying the
    originating assays.
    """
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_path}")

    output_path = (
        combined_output_path(input_path)
        if output_path is None
        else Path(output_path).expanduser().resolve()
    )
    if output_path == input_path:
        raise ValueError("Output path must differ from input path.")

    selected_assays = _normalize_assays(assays)
    reserved_columns = {
        smiles_column,
        year_column,
        helm_column,
        label_column,
        "measurement_count",
    }
    if target_column in reserved_columns:
        raise ValueError(
            f"Combined target column {target_column!r} conflicts with a required "
            "output column."
        )

    print(f"Input file: {input_path}")
    print(f"Combined assays: {', '.join(selected_assays)}")
    data = pd.read_csv(input_path, low_memory=False)
    _require_columns(
        data,
        (smiles_column, year_column, helm_column, *selected_assays),
    )

    measurement_frames = []
    for assay in selected_assays:
        print(f"\n=== Collecting {assay} ===")
        cleaned = check_duplicates(
            data,
            assay,
            smiles_column=smiles_column,
            year_column=year_column,
            missing_value=missing_value,
        )
        if cleaned.empty:
            raise ValueError(
                f"Assay {assay!r} has no usable samples after preprocessing."
            )

        helm = cleaned[helm_column].astype("string").str.strip()
        invalid_helm = helm.isna() | helm.eq("")
        if invalid_helm.any():
            raise ValueError(
                f"Column {helm_column!r} contains {int(invalid_helm.sum())} "
                f"missing value(s) among usable {assay} samples."
            )

        measurements = cleaned.loc[
            :, [smiles_column, year_column, helm_column]
        ].copy()
        measurements[helm_column] = helm
        measurements["_target"] = cleaned[assay].astype("float64")
        measurement_frames.append(measurements)

    combined = pd.concat(measurement_frames, ignore_index=True)
    representative = (
        combined.sort_values(year_column, ascending=False, kind="stable")
        .drop_duplicates(subset=smiles_column, keep="first")
        .loc[:, [smiles_column, helm_column, year_column]]
    )
    summary = (
        combined.groupby(smiles_column, sort=False, as_index=False)
        .agg(
            **{
                target_column: ("_target", "mean"),
                "measurement_count": ("_target", "size"),
            }
        )
    )
    result = representative.merge(
        summary,
        on=smiles_column,
        how="left",
        sort=False,
        validate="one_to_one",
    )
    result[label_column] = (
        result[target_column].ge(threshold).astype("int8")
    )
    result = result.loc[
        :,
        [
            smiles_column,
            helm_column,
            year_column,
            target_column,
            label_column,
            "measurement_count",
        ],
    ].reset_index(drop=True)

    if result[smiles_column].duplicated().any():
        raise RuntimeError("Duplicate SMILES remain in the combined dataset.")

    print(f"Combined measurements: {len(combined)}")
    print(f"Unique SMILES: {len(result)}")
    print(
        f"Positive samples ({target_column} >= {threshold:g}): "
        f"{int(result[label_column].sum())}"
    )
    print(
        f"Negative samples ({target_column} < {threshold:g}): "
        f"{int((result[label_column] == 0).sum())}"
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(output_path, index=False)
    print(f"Output file: {output_path}")
    return output_path


def preprocess_file(
    input_path: Path,
    output_path: Optional[Path] = None,
    *,
    value_column: Optional[str] = None,
    threshold: float = DEFAULT_THRESHOLD,
    missing_value: float = DEFAULT_MISSING_VALUE,
    smiles_column: str = "SMILES",
    year_column: str = "Year",
    label_column: str = "label",
) -> Path:
    """Read, preprocess, and write one assay CSV file."""
    input_path = Path(input_path).expanduser().resolve()
    if not input_path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {input_path}")

    output_path = (
        default_output_path(input_path)
        if output_path is None
        else Path(output_path).expanduser().resolve()
    )
    if output_path == input_path:
        raise ValueError("Output path must differ from input path.")

    selected_column = value_column or infer_value_column(input_path)
    print(f"Input file: {input_path}")
    print(f"Target column: {selected_column}")
    data = pd.read_csv(input_path, low_memory=False)
    processed = preprocess_dataframe(
        data,
        selected_column,
        threshold=threshold,
        missing_value=missing_value,
        smiles_column=smiles_column,
        year_column=year_column,
        label_column=label_column,
    )
    if processed.empty:
        raise ValueError(
            f"Column {selected_column!r} has no usable samples after preprocessing."
        )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    processed.to_csv(output_path, index=False)
    print(f"Output file: {output_path}")
    return output_path


def build_parser() -> argparse.ArgumentParser:
    """Create the command-line parser."""
    parser = argparse.ArgumentParser(
        description=(
            "Create trainable assay CSV files from CycPeptMPDB_Peptide_All.csv. "
            "A standard single-assay CSV is also supported."
        )
    )
    parser.add_argument(
        "input",
        nargs="?",
        type=Path,
        default=DEFAULT_INPUT,
        help=f"input CSV (default: {DEFAULT_INPUT})",
    )
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        help="single-assay output CSV (default: <input>_processed.csv)",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        help="directory for assay outputs from the All CSV (default: input directory)",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--value-column",
        help=(
            "process one target column; otherwise a standard assay filename is "
            "inferred, or the All CSV is split into the four default assays"
        ),
    )
    mode.add_argument(
        "--assays",
        nargs="+",
        metavar="COLUMN",
        help=(
            "assay columns to generate from the All CSV "
            f"(default: {' '.join(DEFAULT_ASSAYS)})"
        ),
    )
    mode.add_argument(
        "--combine-assays",
        action="store_true",
        help=(
            "merge PAMPA, Caco2, MDCK, and RRCK into one assay-agnostic "
            "dataset by averaging available measurements per SMILES"
        ),
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=DEFAULT_THRESHOLD,
        help=f"positive-label threshold (default: {DEFAULT_THRESHOLD:g})",
    )
    parser.add_argument(
        "--missing-value",
        type=float,
        default=DEFAULT_MISSING_VALUE,
        help=f"missing-measurement sentinel (default: {DEFAULT_MISSING_VALUE:g})",
    )
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument("--year-column", default="Year")
    parser.add_argument("--helm-column", default="HELM")
    parser.add_argument("--label-column", default="label")
    parser.add_argument(
        "--combined-target-column",
        default="permeability",
        help="target column name written by --combine-assays",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Command-line entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)

    combined_mode = args.combine_assays
    all_assays_mode = args.assays is not None or (
        args.value_column is None and args.input.stem == DEFAULT_INPUT.stem
    )
    if all_assays_mode and not combined_mode and args.output is not None:
        parser.error("--output is only valid in single-assay mode; use --output-dir.")
    if combined_mode and args.output_dir is not None:
        parser.error("--output-dir is not valid with --combine-assays; use --output.")
    if not all_assays_mode and not combined_mode and args.output_dir is not None:
        parser.error("--output-dir is only valid when processing the All CSV.")

    try:
        if combined_mode:
            preprocess_combined_assays(
                args.input,
                args.output,
                target_column=args.combined_target_column,
                threshold=args.threshold,
                missing_value=args.missing_value,
                smiles_column=args.smiles_column,
                year_column=args.year_column,
                helm_column=args.helm_column,
                label_column=args.label_column,
            )
        elif all_assays_mode:
            preprocess_all_assays(
                args.input,
                args.output_dir,
                assays=args.assays or DEFAULT_ASSAYS,
                threshold=args.threshold,
                missing_value=args.missing_value,
                smiles_column=args.smiles_column,
                year_column=args.year_column,
                label_column=args.label_column,
            )
        else:
            preprocess_file(
                args.input,
                args.output,
                value_column=args.value_column,
                threshold=args.threshold,
                missing_value=args.missing_value,
                smiles_column=args.smiles_column,
                year_column=args.year_column,
                label_column=args.label_column,
            )
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as exc:
        parser.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
