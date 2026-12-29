"""Audit exact ADMET observations and export structure-resolved macrocycle candidates."""

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

from rdkit import Chem


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            result.update(block)
    return result.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True,
                        help="Downloaded peptide_data repository")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    root = args.source / "data"
    input_path = root / "peptide_ml_cleaning_v1" / "strict_numeric.tsv"
    anomaly_path = root / "peptide_ml_cleaning_v1_statistics_v1" / "row_anomalies.tsv"
    with anomaly_path.open(encoding="utf-8", newline="") as stream:
        anomaly_ids = {row["record_id"] for row in csv.DictReader(stream, delimiter="\t")}
    args.output.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    candidates = []
    with input_path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream, delimiter="\t"):
            endpoint = row["endpoint_family"]
            if endpoint.lower() == "permeability":
                continue
            counts[f"{endpoint}:all"] += 1
            if row["record_id"] in anomaly_ids:
                counts[f"{endpoint}:anomaly"] += 1
                continue
            smiles = row["smiles"].strip()
            if not smiles:
                counts[f"{endpoint}:missing_smiles"] += 1
                continue
            mol = Chem.MolFromSmiles(smiles)
            if mol is None:
                counts[f"{endpoint}:invalid_smiles"] += 1
                continue
            if not any(len(ring) >= 12 for ring in mol.GetRingInfo().AtomRings()):
                counts[f"{endpoint}:no_12_atom_ring"] += 1
                continue
            row["SMILES"] = Chem.MolToSmiles(mol, isomericSmiles=True)
            row["HELM"] = row["helm"]
            counts[f"{endpoint}:macrocycle_candidate"] += 1
            candidates.append(row)
    output_path = args.output / "macrocycle_admet_candidates.tsv"
    if candidates:
        with output_path.open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(candidates[0]), delimiter="\t")
            writer.writeheader()
            writer.writerows(candidates)
    report = {
        "source": "https://github.com/cihebiyql/peptide_data",
        "input_sha256": digest(input_path),
        "anomalies_sha256": digest(anomaly_path),
        "definition": "exact numeric, non-permeability, anomaly excluded, valid SMILES, ring >=12 atoms",
        "warning": "Macrocycle candidates require peptide identity, HELM/SMILES consistency and task-specific review before training.",
        "counts": dict(sorted(counts.items())),
        "task_counts": dict(Counter(row["task_id"] for row in candidates)),
    }
    (args.output / "audit.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(json.dumps(report["counts"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
