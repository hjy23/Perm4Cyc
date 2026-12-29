"""Prepare task-specific numeric ADMET data for cross-validation."""

import argparse
import hashlib
import json
from pathlib import Path

import pandas as pd
import numpy as np
from rdkit import Chem


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prepare(input_path, output_dir, max_atoms=128):
    source = pd.read_csv(input_path, sep="\t", dtype=str, keep_default_na=False)
    required = {
        "SMILES", "HELM", "record_id", "task_id", "endpoint_family",
        "parameter_semantics", "normalized_value", "normalized_unit",
        "target_transform", "source_id",
    }
    missing = required - set(source.columns)
    if missing:
        raise ValueError(f"Missing required source columns: {sorted(missing)}")
    if source["record_id"].duplicated().any():
        raise ValueError("Source contains duplicated record_id values")
    source["target"] = pd.to_numeric(source["normalized_value"], errors="raise")
    if not np.isfinite(source["target"]).all():
        raise ValueError("All normalized values must be finite numbers")
    source["heavy_atoms"] = 0
    source["inchikey_calculated"] = ""
    source["connectivity_group"] = ""
    source["preparation_status"] = ""
    for index, row in source.iterrows():
        mol = Chem.MolFromSmiles(row["SMILES"])
        if mol is None:
            source.at[index, "preparation_status"] = "invalid_smiles"
            continue
        key = Chem.MolToInchiKey(mol)
        if not key:
            source.at[index, "preparation_status"] = "missing_inchikey"
            continue
        source.at[index, "heavy_atoms"] = mol.GetNumHeavyAtoms()
        source.at[index, "inchikey_calculated"] = key
        source.at[index, "connectivity_group"] = key.split("-")[0]
        source.at[index, "preparation_status"] = (
            "over_atom_limit" if mol.GetNumHeavyAtoms() > max_atoms else "eligible"
        )

    output_dir.mkdir(parents=True, exist_ok=True)
    task_dir = output_dir / "tasks"
    task_dir.mkdir(exist_ok=True)
    task_rows = []
    for task_id, task in source.groupby("task_id", sort=True):
        eligible = task[task.preparation_status.eq("eligible")].copy()
        for key, group in eligible.groupby("inchikey_calculated", sort=False):
            if len(group) < 2:
                continue
            if group["target"].nunique(dropna=False) > 1:
                source.loc[group.index, "preparation_status"] = "conflicting_duplicate"
            else:
                source.loc[group.index[1:], "preparation_status"] = "duplicate_equal"
        task = source.loc[task.index]
        clean = task[task.preparation_status.eq("eligible")].copy()
        task_suffix = hashlib.sha256(task_id.encode("utf-8")).hexdigest()[:16]
        endpoint = "".join(c for c in task.iloc[0]["endpoint_family"] if c.isalnum()).lower()
        filename = f"{endpoint}_{task_suffix}.csv"
        if not clean.empty:
            clean.to_csv(task_dir / filename, index=False, encoding="utf-8")
        task_rows.append({
            "task_id": task_id,
            "endpoint_family": task.iloc[0]["endpoint_family"],
            "parameter_semantics": task.iloc[0]["parameter_semantics"],
            "normalized_unit": task.iloc[0]["normalized_unit"],
            "target_transform": task.iloc[0]["target_transform"],
            "source_records": len(task),
            "eligible_records": len(clean),
            "connectivity_groups": clean["connectivity_group"].nunique(),
            "helm_present": int(clean["HELM"].str.strip().ne("").sum()),
            "oversize_records": int(task.preparation_status.eq("over_atom_limit").sum()),
            "conflict_records": int(task.preparation_status.eq("conflicting_duplicate").sum()),
            "equal_duplicate_records": int(task.preparation_status.eq("duplicate_equal").sum()),
            "file": f"tasks/{filename}" if not clean.empty else "",
        })
    source.to_csv(output_dir / "all_observations.csv", index=False, encoding="utf-8")
    inventory = pd.DataFrame(task_rows)
    inventory.to_csv(output_dir / "task_inventory.csv", index=False, encoding="utf-8")
    manifest = {
        "input_file": str(input_path.resolve()),
        "input_sha256": sha256(input_path),
        "max_heavy_atoms": max_atoms,
        "original_rows": len(source),
        "status_counts": source.preparation_status.value_counts().to_dict(),
        "task_count": len(inventory),
        "note": "Exact task_id only; same-identity conflicting values excluded, not averaged.",
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(manifest, indent=2, ensure_ascii=False))
    return inventory


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=Path("data/admet_candidates/macrocycle_admet_candidates.tsv"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/nonpermeability_cv"))
    parser.add_argument("--max-atoms", type=int, default=128)
    args = parser.parse_args()
    if args.max_atoms < 1:
        parser.error("--max-atoms must be positive")
    prepare(args.input, args.output_dir, args.max_atoms)


if __name__ == "__main__":
    main()
