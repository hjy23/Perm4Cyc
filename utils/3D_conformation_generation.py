"""Generate reproducible low-energy 3D conformers for MCPerm training."""

from __future__ import annotations

import argparse
import base64
import hashlib
import logging
import math
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import pandas as pd
from rdkit import Chem
from rdkit.Chem import AllChem, MolToMolFile, MolToPDBFile, SDWriter, rdDistGeom


LOGGER = logging.getLogger(__name__)
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATASET = "PAMPA"
DEFAULT_NUM_CONFORMERS = 50
DEFAULT_EMBED_MAX_ITERATIONS = 1000
DEFAULT_OPTIMIZE_MAX_ITERATIONS = 200
DEFAULT_RANDOM_SEED = 42


class ConformerGenerationError(RuntimeError):
    """An expected molecule-level failure with a machine-readable stage."""

    def __init__(self, stage: str, message: str) -> None:
        super().__init__(message)
        self.stage = stage


@dataclass(frozen=True)
class ConformerResult:
    """Result and quality metadata for one selected conformer."""

    mol: Any
    energy: float
    force_field: str
    converged: bool
    embedded_conformers: int


@dataclass(frozen=True)
class GenerationSummary:
    """Aggregate status for a conformer-generation run."""

    total: int
    generated: int
    skipped: int
    failed: int
    nonconverged: int
    failure_csv: Path


def hash_smiles(smiles: str) -> str:
    """Return the filename key used by ``preprocess_molecules.py``."""
    sha = hashlib.sha256(smiles.encode("utf-8")).digest()
    # Keep this representation unchanged: existing training code uses it too.
    return base64.urlsafe_b64encode(sha).decode("ascii")[:64]


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed <= 0:
        raise argparse.ArgumentTypeError("value must be greater than zero")
    return parsed


def _nonnegative_int(value: str) -> int:
    parsed = int(value)
    if parsed < 0:
        raise argparse.ArgumentTypeError("value must be zero or greater")
    return parsed


def _prune_threshold(value: str) -> float:
    parsed = float(value)
    if parsed < 0 and parsed != -1:
        raise argparse.ArgumentTypeError("value must be -1 (disabled) or non-negative")
    return parsed


def _embedding_failure_details(params: Any) -> str:
    """Return RDKit embedding failure counts when the installed build supports it."""
    getter = getattr(params, "GetFailureCounts", None)
    if getter is None:
        return ""
    try:
        counts = tuple(getter())
    except Exception:  # Failure diagnostics must not hide the original error.
        return ""
    return f"; RDKit failure counts={counts}" if any(counts) else ""


def _build_embedding_parameters(
    *,
    random_seed: int,
    max_iterations: int,
    num_threads: int,
    prune_rms_threshold: float,
) -> Any:
    """Configure ETKDGv3 explicitly for cyclic molecules."""
    params = rdDistGeom.ETKDGv3()
    params.randomSeed = random_seed
    params.maxIterations = max_iterations
    params.numThreads = num_threads
    params.pruneRmsThresh = prune_rms_threshold
    params.useRandomCoords = True
    params.enforceChirality = True
    params.useMacrocycleTorsions = True
    params.useMacrocycle14config = True

    # These properties are version-dependent; use them when available.
    if hasattr(params, "onlyHeavyAtomsForRMS"):
        params.onlyHeavyAtomsForRMS = True
    if hasattr(params, "useSymmetryForPruning"):
        params.useSymmetryForPruning = True
    if hasattr(params, "trackFailures"):
        params.trackFailures = True
    return params


def _select_force_field(mol: Any, requested: str) -> str:
    """Choose a force field only when all molecule parameters are available."""
    normalized = requested.lower()
    if normalized in {"mmff94", "mmff94s"}:
        if not AllChem.MMFFHasAllMoleculeParams(mol):
            raise ConformerGenerationError(
                "force_field", f"{normalized.upper()} parameters are unavailable"
            )
        return "MMFF94s" if normalized == "mmff94s" else "MMFF94"
    if normalized == "uff":
        if not AllChem.UFFHasAllMoleculeParams(mol):
            raise ConformerGenerationError("force_field", "UFF parameters are unavailable")
        return "UFF"
    if normalized != "auto":
        raise ValueError(f"Unsupported force field: {requested}")

    if AllChem.MMFFHasAllMoleculeParams(mol):
        return "MMFF94s"
    if AllChem.UFFHasAllMoleculeParams(mol):
        return "UFF"
    raise ConformerGenerationError(
        "force_field", "neither MMFF94s nor UFF has parameters for this molecule"
    )


def _optimize_conformers(
    mol: Any,
    conformer_ids: Sequence[int],
    *,
    force_field: str,
    max_iterations: int,
    num_threads: int,
    require_convergence: bool,
) -> List[Tuple[int, float, bool]]:
    """Optimize and rank usable conformers by ascending force-field energy."""
    if force_field.startswith("MMFF"):
        results = AllChem.MMFFOptimizeMoleculeConfs(
            mol,
            numThreads=num_threads,
            maxIters=max_iterations,
            mmffVariant=force_field,
        )
    else:
        results = AllChem.UFFOptimizeMoleculeConfs(
            mol,
            numThreads=num_threads,
            maxIters=max_iterations,
        )

    if len(results) != len(conformer_ids):
        raise ConformerGenerationError(
            "optimization",
            "force-field result count does not match the embedded conformer count",
        )

    finite = [
        (int(status), float(energy), int(conf_id))
        for conf_id, (status, energy) in zip(conformer_ids, results)
        if math.isfinite(float(energy))
    ]
    if not finite:
        raise ConformerGenerationError(
            "optimization", "no conformer produced a finite force-field energy"
        )

    converged = [candidate for candidate in finite if candidate[0] == 0]
    if require_convergence and not converged:
        raise ConformerGenerationError(
            "optimization", "none of the conformers converged"
        )

    candidates = sorted(converged or finite, key=lambda item: item[1])
    return [
        (conformer_id, energy, status == 0)
        for status, energy, conformer_id in candidates
    ]


def generate_low_energy_conformers(
    smiles: str,
    *,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    num_output_conformers: int = 1,
    embed_max_iterations: int = DEFAULT_EMBED_MAX_ITERATIONS,
    optimize_max_iterations: int = DEFAULT_OPTIMIZE_MAX_ITERATIONS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    num_threads: int = 1,
    prune_rms_threshold: float = 0.5,
    force_field: str = "auto",
    require_convergence: bool = False,
    keep_hydrogens: bool = False,
) -> List[ConformerResult]:
    """Generate, optimize, and return up to ``num_output_conformers`` minima."""
    if num_output_conformers <= 0:
        raise ValueError("num_output_conformers must be greater than zero")
    if num_output_conformers > num_conformers:
        raise ValueError(
            "num_output_conformers cannot exceed the number of embedded conformers"
        )

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ConformerGenerationError("parse", "invalid SMILES")

    mol = Chem.AddHs(mol)
    params = _build_embedding_parameters(
        random_seed=random_seed,
        max_iterations=embed_max_iterations,
        num_threads=num_threads,
        prune_rms_threshold=prune_rms_threshold,
    )
    conformer_ids = list(
        rdDistGeom.EmbedMultipleConfs(
            mol,
            numConfs=num_conformers,
            params=params,
        )
    )
    if not conformer_ids:
        details = _embedding_failure_details(params)
        raise ConformerGenerationError(
            "embedding", f"RDKit generated no conformers{details}"
        )

    selected_force_field = _select_force_field(mol, force_field)
    ranked = _optimize_conformers(
        mol,
        conformer_ids,
        force_field=selected_force_field,
        max_iterations=optimize_max_iterations,
        num_threads=num_threads,
        require_convergence=require_convergence,
    )
    selected = ranked[:num_output_conformers]
    actual_output_count = len(selected)
    results: List[ConformerResult] = []
    for rank, (conformer_id, energy, converged) in enumerate(selected, start=1):
        selected_mol = Chem.Mol(mol)
        conformer = Chem.Conformer(mol.GetConformer(conformer_id))
        selected_mol.RemoveAllConformers()
        selected_mol.AddConformer(conformer, assignId=True)
        selected_mol.SetProp("source_smiles", smiles)
        selected_mol.SetProp("force_field", selected_force_field)
        selected_mol.SetDoubleProp("energy", energy)
        selected_mol.SetIntProp("optimization_converged", int(converged))
        selected_mol.SetIntProp("conformer_rank", rank)
        selected_mol.SetIntProp(
            "requested_output_conformers", num_output_conformers
        )
        selected_mol.SetIntProp("actual_output_conformers", actual_output_count)

        # Explicit H atoms are useful for force-field optimization but MCPerm's
        # graph represents hydrogen counts as heavy-atom features.
        if not keep_hydrogens:
            selected_mol = Chem.RemoveHs(selected_mol)
        if selected_mol.GetNumConformers() != 1:
            raise ConformerGenerationError(
                "selection", "selected molecule does not contain exactly one conformer"
            )

        results.append(
            ConformerResult(
                mol=selected_mol,
                energy=energy,
                force_field=selected_force_field,
                converged=converged,
                embedded_conformers=len(conformer_ids),
            )
        )
    return results


def generate_lowest_energy_conformer(
    smiles: str,
    *,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    embed_max_iterations: int = DEFAULT_EMBED_MAX_ITERATIONS,
    optimize_max_iterations: int = DEFAULT_OPTIMIZE_MAX_ITERATIONS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    num_threads: int = 1,
    prune_rms_threshold: float = 0.5,
    force_field: str = "auto",
    require_convergence: bool = False,
    keep_hydrogens: bool = False,
) -> ConformerResult:
    """Generate, optimize, and select one low-energy conformer."""
    return generate_low_energy_conformers(
        smiles,
        num_conformers=num_conformers,
        num_output_conformers=1,
        embed_max_iterations=embed_max_iterations,
        optimize_max_iterations=optimize_max_iterations,
        random_seed=random_seed,
        num_threads=num_threads,
        prune_rms_threshold=prune_rms_threshold,
        force_field=force_field,
        require_convergence=require_convergence,
        keep_hydrogens=keep_hydrogens,
    )[0]


def validate_sdf(
    path: Path,
    *,
    keep_hydrogens: bool,
    requested_output_conformers: Optional[int] = None,
) -> Tuple[bool, str]:
    """Check every SDF record and its multi-conformer generation metadata."""
    if not path.is_file() or path.stat().st_size == 0:
        return False, "file is missing or empty"
    try:
        records = list(Chem.SDMolSupplier(str(path), removeHs=False))
    except Exception as exc:
        return False, f"RDKit could not read the SDF: {exc}"
    if not records:
        return False, "SDF contains no readable molecule"
    if any(mol is None for mol in records):
        return False, "SDF contains an unreadable record"

    atom_signature = None
    for index, mol in enumerate(records, start=1):
        if mol.GetNumConformers() != 1:
            return False, f"SDF record {index} does not contain exactly one conformer"
        if not mol.GetConformer().Is3D():
            return False, f"SDF record {index} is not marked as 3D"
        if not keep_hydrogens and any(
            atom.GetAtomicNum() == 1 for atom in mol.GetAtoms()
        ):
            return False, f"SDF record {index} contains explicit hydrogens"
        signature = tuple(atom.GetAtomicNum() for atom in mol.GetAtoms())
        if atom_signature is None:
            atom_signature = signature
        elif signature != atom_signature:
            return False, "SDF records do not share the same ordered atom topology"

    if requested_output_conformers is not None:
        metadata_values = []
        for mol in records:
            if mol.HasProp("requested_output_conformers"):
                metadata_values.append(
                    int(mol.GetProp("requested_output_conformers"))
                )
        # Legacy single-conformer SDFs predate this metadata and remain valid.
        if not metadata_values and requested_output_conformers != 1:
            return False, "SDF was not generated for the requested conformer count"
        if metadata_values and len(metadata_values) != len(records):
            return False, "SDF has incomplete requested-conformer metadata"
        if metadata_values and any(
            value != requested_output_conformers for value in metadata_values
        ):
            return False, "SDF requested-conformer metadata does not match"
        for mol in records:
            if mol.HasProp("actual_output_conformers") and (
                int(mol.GetProp("actual_output_conformers")) != len(records)
            ):
                return False, "SDF actual-conformer metadata does not match record count"
    return True, ""


def _write_format(mol: Any, path: Path, output_format: str) -> None:
    if output_format == "sdf":
        writer = SDWriter(str(path))
        try:
            writer.write(mol)
        finally:
            writer.close()
    elif output_format == "mol":
        MolToMolFile(mol, str(path))
    elif output_format == "pdb":
        MolToPDBFile(mol, str(path))
    else:
        raise ValueError(f"Unsupported output format: {output_format}")


def _write_conformer_sdf(mols: Sequence[Any], path: Path) -> None:
    writer = SDWriter(str(path))
    try:
        for mol in mols:
            writer.write(mol)
    finally:
        writer.close()


def save_conformers(
    mols: Sequence[Any],
    basename: Path,
    *,
    extra_formats: Sequence[str] = (),
    keep_hydrogens: bool = False,
    requested_output_conformers: Optional[int] = None,
) -> Dict[str, Path]:
    """Write a ranked conformer set; MOL/PDB contain only the first record."""
    mols = tuple(mols)
    if not mols:
        raise ValueError("At least one conformer is required")
    formats = tuple(dict.fromkeys(("sdf", *extra_formats)))
    unsupported = sorted(set(formats) - {"sdf", "mol", "pdb"})
    if unsupported:
        raise ValueError(f"Unsupported output format(s): {', '.join(unsupported)}")

    targets = {fmt: basename.with_suffix(f".{fmt}") for fmt in formats}
    temporary: Dict[str, Path] = {}
    try:
        for output_format, target in targets.items():
            temp_path = target.with_name(
                f".{target.stem}.{uuid.uuid4().hex}.tmp{target.suffix}"
            )
            temporary[output_format] = temp_path
            if output_format == "sdf":
                _write_conformer_sdf(mols, temp_path)
            else:
                _write_format(mols[0], temp_path, output_format)

        valid, reason = validate_sdf(
            temporary["sdf"],
            keep_hydrogens=keep_hydrogens,
            requested_output_conformers=requested_output_conformers,
        )
        if not valid:
            raise ConformerGenerationError(
                "validation", f"generated SDF failed validation: {reason}"
            )

        for output_format, target in targets.items():
            temporary[output_format].replace(target)
        return targets
    finally:
        for temp_path in temporary.values():
            if temp_path.exists():
                temp_path.unlink()


def save_conformer(
    mol: Any,
    basename: Path,
    *,
    extra_formats: Sequence[str] = (),
    keep_hydrogens: bool = False,
) -> Dict[str, Path]:
    """Write validated outputs through temporary files in the destination."""
    return save_conformers(
        (mol,),
        basename,
        extra_formats=extra_formats,
        keep_hydrogens=keep_hydrogens,
        requested_output_conformers=1,
    )


def outputs_are_complete(
    basename: Path,
    *,
    extra_formats: Sequence[str],
    keep_hydrogens: bool,
    requested_output_conformers: int = 1,
) -> bool:
    """Return true only when all requested outputs are present and SDF is valid."""
    valid, reason = validate_sdf(
        basename.with_suffix(".sdf"),
        keep_hydrogens=keep_hydrogens,
        requested_output_conformers=requested_output_conformers,
    )
    if not valid:
        sdf_path = basename.with_suffix(".sdf")
        if sdf_path.exists():
            quarantine_path = sdf_path.with_name(f"{sdf_path.name}.invalid")
            if quarantine_path.exists():
                quarantine_path = sdf_path.with_name(
                    f"{sdf_path.name}.{uuid.uuid4().hex}.invalid"
                )
            try:
                sdf_path.replace(quarantine_path)
                LOGGER.warning(
                    "Quarantined invalid SDF %s as %s: %s",
                    sdf_path,
                    quarantine_path,
                    reason,
                )
            except OSError as exc:
                LOGGER.warning(
                    "Could not quarantine invalid SDF %s (%s); regeneration will "
                    "still be attempted: %s",
                    sdf_path,
                    reason,
                    exc,
                )
        return False
    return all(
        basename.with_suffix(f".{output_format}").is_file()
        and basename.with_suffix(f".{output_format}").stat().st_size > 0
        for output_format in extra_formats
    )


def _load_unique_smiles(csv_path: Path, smiles_column: str) -> List[str]:
    """Load, normalize, and deduplicate the input SMILES column."""
    try:
        frame = pd.read_csv(csv_path, usecols=[smiles_column])
    except ValueError as exc:
        raise ValueError(
            f"Input CSV must contain a {smiles_column!r} column: {csv_path}"
        ) from exc

    values = frame[smiles_column].astype("string").str.strip()
    blank_count = int((values.isna() | values.eq("")).sum())
    values = values.loc[values.notna() & values.ne("")]
    duplicate_count = int(values.duplicated().sum())
    values = values.drop_duplicates()
    LOGGER.info(
        "Loaded %d unique SMILES (%d blank, %d duplicate rows removed)",
        len(values),
        blank_count,
        duplicate_count,
    )
    if values.empty:
        raise ValueError(f"No usable SMILES found in {csv_path}")
    return values.tolist()


def generate_conformer_dataset(
    csv_path: Path,
    output_dir: Path,
    *,
    smiles_column: str = "SMILES",
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    num_output_conformers: int = 1,
    embed_max_iterations: int = DEFAULT_EMBED_MAX_ITERATIONS,
    optimize_max_iterations: int = DEFAULT_OPTIMIZE_MAX_ITERATIONS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    num_threads: int = 1,
    prune_rms_threshold: float = 0.5,
    force_field: str = "auto",
    require_convergence: bool = False,
    keep_hydrogens: bool = False,
    extra_formats: Sequence[str] = (),
    overwrite: bool = False,
    failure_csv: Optional[Path] = None,
    max_molecules: Optional[int] = None,
    log_every: int = 25,
) -> GenerationSummary:
    """Generate conformers for every unique SMILES and record molecule failures."""
    csv_path = Path(csv_path).expanduser().resolve()
    output_dir = Path(output_dir).expanduser().resolve()
    if not csv_path.is_file():
        raise FileNotFoundError(f"Input CSV does not exist: {csv_path}")
    if output_dir.exists() and not output_dir.is_dir():
        raise ValueError(f"Output path is not a directory: {output_dir}")
    if num_output_conformers <= 0:
        raise ValueError("num_output_conformers must be greater than zero")
    if num_output_conformers > num_conformers:
        raise ValueError(
            "num_output_conformers cannot exceed the number of embedded conformers"
        )

    smiles_values = _load_unique_smiles(csv_path, smiles_column)
    if max_molecules is not None:
        smiles_values = smiles_values[:max_molecules]

    output_dir.mkdir(parents=True, exist_ok=True)
    failure_csv = (
        output_dir / "conformation_failures.csv"
        if failure_csv is None
        else Path(failure_csv).expanduser().resolve()
    )
    if failure_csv == csv_path:
        raise ValueError("Failure-report path must differ from the input CSV path.")

    failures: List[Dict[str, Any]] = []
    generated = 0
    skipped = 0
    nonconverged = 0
    total = len(smiles_values)

    for position, smiles in enumerate(smiles_values, start=1):
        basename = output_dir / hash_smiles(smiles)
        if not overwrite and outputs_are_complete(
            basename,
            extra_formats=extra_formats,
            keep_hydrogens=keep_hydrogens,
            requested_output_conformers=num_output_conformers,
        ):
            skipped += 1
            if position % log_every == 0 or position == total:
                LOGGER.info(
                    "Progress %d/%d: generated=%d skipped=%d failed=%d",
                    position,
                    total,
                    generated,
                    skipped,
                    len(failures),
                )
            continue

        try:
            results = generate_low_energy_conformers(
                smiles,
                num_conformers=num_conformers,
                num_output_conformers=num_output_conformers,
                embed_max_iterations=embed_max_iterations,
                optimize_max_iterations=optimize_max_iterations,
                random_seed=random_seed,
                num_threads=num_threads,
                prune_rms_threshold=prune_rms_threshold,
                force_field=force_field,
                require_convergence=require_convergence,
                keep_hydrogens=keep_hydrogens,
            )
            save_conformers(
                [result.mol for result in results],
                basename,
                extra_formats=extra_formats,
                keep_hydrogens=keep_hydrogens,
                requested_output_conformers=num_output_conformers,
            )
            generated += 1
            has_nonconverged = any(not result.converged for result in results)
            nonconverged += int(has_nonconverged)
            if has_nonconverged:
                LOGGER.warning(
                    "[%d/%d] Saved a set containing a non-converged minimum for %s",
                    position,
                    total,
                    hash_smiles(smiles),
                )
        except ConformerGenerationError as exc:
            failures.append(
                {
                    "position": position,
                    "smiles": smiles,
                    "stage": exc.stage,
                    "reason": str(exc),
                }
            )
            LOGGER.error("[%d/%d] %s failed: %s", position, total, exc.stage, exc)
        except Exception as exc:
            failures.append(
                {
                    "position": position,
                    "smiles": smiles,
                    "stage": "unexpected",
                    "reason": f"{type(exc).__name__}: {exc}",
                }
            )
            LOGGER.exception("[%d/%d] Unexpected molecule failure", position, total)

        if position % log_every == 0 or position == total:
            LOGGER.info(
                "Progress %d/%d: generated=%d skipped=%d failed=%d",
                position,
                total,
                generated,
                skipped,
                len(failures),
            )

    failure_csv.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        failures,
        columns=("position", "smiles", "stage", "reason"),
    ).to_csv(failure_csv, index=False)

    summary = GenerationSummary(
        total=total,
        generated=generated,
        skipped=skipped,
        failed=len(failures),
        nonconverged=nonconverged,
        failure_csv=failure_csv,
    )
    LOGGER.info(
        "Finished: total=%d generated=%d skipped=%d failed=%d nonconverged=%d",
        summary.total,
        summary.generated,
        summary.skipped,
        summary.failed,
        summary.nonconverged,
    )
    return summary


def smiles_to_3d_mol(
    smiles: str,
    num_conformers: int = DEFAULT_NUM_CONFORMERS,
    max_iterations: int = DEFAULT_EMBED_MAX_ITERATIONS,
    random_seed: int = DEFAULT_RANDOM_SEED,
    idx: int = 0,
) -> Optional[Any]:
    """Backward-compatible wrapper for callers of the original function."""
    try:
        return generate_lowest_energy_conformer(
            smiles,
            num_conformers=num_conformers,
            embed_max_iterations=max_iterations,
            random_seed=random_seed,
            num_threads=0,
            prune_rms_threshold=-1,
            keep_hydrogens=True,
        ).mol
    except ConformerGenerationError as exc:
        LOGGER.error("Molecule %d failed during %s: %s", idx, exc.stage, exc)
        return None
    except Exception:
        LOGGER.exception("Molecule %d failed unexpectedly", idx)
        return None


def save_3d_mol_all_formats(mol: Any, basename: str = "mol3d") -> None:
    """Backward-compatible wrapper that writes SDF, MOL, and PDB files."""
    if mol is None:
        raise ValueError("Cannot write a null molecule")
    keep_hydrogens = any(atom.GetAtomicNum() == 1 for atom in mol.GetAtoms())
    save_conformer(
        mol,
        Path(basename),
        extra_formats=("mol", "pdb"),
        keep_hydrogens=keep_hydrogens,
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Generate validated low-energy SDF conformers for MCPerm."
    )
    parser.add_argument("--dataset", default=DEFAULT_DATASET)
    parser.add_argument("--csv-path", type=Path)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--smiles-column", default="SMILES")
    parser.add_argument(
        "--num-conformers", type=_positive_int, default=DEFAULT_NUM_CONFORMERS
    )
    parser.add_argument(
        "--num-output-conformers",
        type=_positive_int,
        default=1,
        help="number of lowest-energy conformers written to each SDF",
    )
    parser.add_argument(
        "--embed-max-iterations",
        type=_positive_int,
        default=DEFAULT_EMBED_MAX_ITERATIONS,
    )
    parser.add_argument(
        "--optimize-max-iterations",
        type=_positive_int,
        default=DEFAULT_OPTIMIZE_MAX_ITERATIONS,
    )
    parser.add_argument("--random-seed", type=int, default=DEFAULT_RANDOM_SEED)
    parser.add_argument(
        "--num-threads",
        type=_nonnegative_int,
        default=1,
        help="RDKit worker threads; 0 uses all supported CPU threads",
    )
    parser.add_argument(
        "--prune-rms-threshold",
        type=_prune_threshold,
        default=0.5,
        help="heavy-atom RMSD pruning threshold; -1 disables pruning",
    )
    parser.add_argument(
        "--force-field",
        choices=("auto", "mmff94", "mmff94s", "uff"),
        default="auto",
    )
    parser.add_argument("--require-convergence", action="store_true")
    parser.add_argument(
        "--keep-hydrogens",
        action="store_true",
        help="retain explicit H atoms in output; disabled for MCPerm by default",
    )
    parser.add_argument(
        "--extra-formats",
        nargs="*",
        choices=("mol", "pdb"),
        default=(),
        help="optional formats in addition to the always-generated SDF",
    )
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--failure-csv", type=Path)
    parser.add_argument("--max-molecules", type=_positive_int)
    parser.add_argument("--log-every", type=_positive_int, default=25)
    parser.add_argument(
        "--log-level",
        choices=("DEBUG", "INFO", "WARNING", "ERROR"),
        default="INFO",
    )
    parser.add_argument(
        "--fail-on-error",
        action="store_true",
        help="return a non-zero exit code when any molecule fails",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level),
        format="%(asctime)s %(levelname)s %(message)s",
    )

    csv_path = args.csv_path or (
        PROJECT_ROOT
        / "data"
        / f"CycPeptMPDB_Peptide_Assay_{args.dataset}_processed.csv"
    )
    output_dir = args.output_dir or (
        PROJECT_ROOT / "data" / f"conformation_{args.dataset}"
    )

    try:
        summary = generate_conformer_dataset(
            csv_path,
            output_dir,
            smiles_column=args.smiles_column,
            num_conformers=args.num_conformers,
            num_output_conformers=args.num_output_conformers,
            embed_max_iterations=args.embed_max_iterations,
            optimize_max_iterations=args.optimize_max_iterations,
            random_seed=args.random_seed,
            num_threads=args.num_threads,
            prune_rms_threshold=args.prune_rms_threshold,
            force_field=args.force_field,
            require_convergence=args.require_convergence,
            keep_hydrogens=args.keep_hydrogens,
            extra_formats=args.extra_formats,
            overwrite=args.overwrite,
            failure_csv=args.failure_csv,
            max_molecules=args.max_molecules,
            log_every=args.log_every,
        )
    except (FileNotFoundError, OSError, ValueError, pd.errors.ParserError) as exc:
        parser.error(str(exc))

    if args.fail_on_error and summary.failed:
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
