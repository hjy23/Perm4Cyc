"""Prepare the PEGASUS in-house solubility observations for MCPerm."""

import argparse
import csv
import math
import random
from pathlib import Path

from rdkit import Chem


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    with args.input.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    records = []
    seen = set()
    for row in rows:
        if row["Group"] not in {"DN_HT", "DN_TE", "Mod_SS"}:
            continue
        mol = Chem.MolFromSmiles(row["IsomericSmiles"])
        if mol is None:
            raise ValueError(f"Invalid structure for {row['Name']}")
        smiles = Chem.MolToSmiles(mol, isomericSmiles=True)
        if smiles in seen:
            raise ValueError(f"Duplicate structure for {row['Name']}")
        seen.add(smiles)
        value = float(row["Solubility (um)"])
        if value <= 0:
            raise ValueError(f"Invalid solubility for {row['Name']}")
        records.append({
            "SMILES": smiles,
            "solubility_log_molar": math.log10(value * 1e-6),
            "solubility_uM": value,
            "source_name": row["Name"],
            "source_group": row["Group"],
            "heavy_atoms": mol.GetNumHeavyAtoms(),
            "source_doi": "10.1021/acs.jmedchem.5c01836",
        })
    if len(records) < 10:
        raise ValueError("Insufficient PEGASUS design records")
    if any(row["heavy_atoms"] > 128 for row in records):
        raise ValueError("Some molecules exceed MCPerm's default 128-atom limit")
    random.Random(args.seed).shuffle(records)
    test_count = max(1, round(len(records) * 0.2))
    args.output_dir.mkdir(parents=True, exist_ok=True)
    for name, subset in (
        ("pegasus_solubility_all.csv", records),
        ("pegasus_solubility_train.csv", records[test_count:]),
        ("pegasus_solubility_test.csv", records[:test_count]),
    ):
        with (args.output_dir / name).open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(records[0]))
            writer.writeheader()
            writer.writerows(subset)
    print(f"Prepared {len(records)} molecules, {len(records) - test_count} train and {test_count} test")


if __name__ == "__main__":
    main()
