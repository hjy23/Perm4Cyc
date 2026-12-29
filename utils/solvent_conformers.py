"""Generate matched implicit-solvent ensembles with RDKit and xTB ALPB."""

import argparse
import csv
import importlib
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

from rdkit import Chem


def generate_solvent_conformers(smiles, num_candidates=50, per_solvent=5,
                                num_threads=1, xtb="xtb", timeout=1800):
    """Optimize common RDKit starting conformers in each implicit solvent.

    The returned records are ordered water first, then chloroform. xTB must
    report a converged optimization for every retained structure.
    """
    if per_solvent < 1 or num_candidates < per_solvent:
        raise ValueError("num_candidates must be at least per_solvent >= 1")
    executable = shutil.which(xtb)
    if not executable:
        raise FileNotFoundError(f"xTB executable not found: {xtb}")
    conformers = importlib.import_module("utils.3D_conformation_generation")
    starts = conformers.generate_low_energy_conformers(
        smiles, num_conformers=num_candidates, num_output_conformers=num_candidates,
        num_threads=num_threads, keep_hydrogens=True,
    )
    if len(starts) < per_solvent:
        raise ValueError(f"Only {len(starts)} starting conformers for {per_solvent} requested")
    output = []
    with tempfile.TemporaryDirectory(prefix="mcperm_xtb_") as temp:
        for solvent in ("water", "chcl3"):
            candidates = []
            for index, start in enumerate(starts):
                work = Path(temp) / solvent / str(index)
                work.mkdir(parents=True)
                molecule = start.mol
                if any(atom.GetNumRadicalElectrons() for atom in molecule.GetAtoms()):
                    raise ValueError("Open-shell molecules require an explicit xTB spin setting")
                Chem.MolToXYZFile(molecule, str(work / "input.xyz"))
                charge = Chem.GetFormalCharge(molecule)
                env = os.environ.copy()
                env["OMP_NUM_THREADS"] = str(max(1, num_threads))
                proc = subprocess.run(
                    [executable, "input.xyz", "--gfn", "2", "--alpb", solvent,
                     "--opt", "normal", "--chrg", str(charge)],
                    cwd=work, env=env, text=True, encoding="utf-8", errors="replace",
                    stdout=subprocess.PIPE, stderr=subprocess.STDOUT, timeout=timeout,
                )
                result_path = work / "xtbopt.xyz"
                if proc.returncode != 0 or not result_path.is_file() or "GEOMETRY OPTIMIZATION CONVERGED" not in proc.stdout:
                    continue
                lines = result_path.read_text(encoding="utf-8").splitlines()
                match = re.search(r"energy:\s*([-+0-9.eE]+)", lines[1], re.I)
                xyz = Chem.MolFromXYZFile(str(result_path))
                if not match or xyz is None or xyz.GetNumAtoms() != molecule.GetNumAtoms():
                    continue
                if [a.GetAtomicNum() for a in xyz.GetAtoms()] != [a.GetAtomicNum() for a in molecule.GetAtoms()]:
                    raise ValueError("xTB changed atom ordering")
                optimized = Chem.Mol(molecule)
                optimized.RemoveAllConformers()
                optimized.AddConformer(xyz.GetConformer(), assignId=True)
                optimized.SetProp("solvent", solvent)
                optimized.SetProp("solvation_model", "GFN2-xTB ALPB")
                optimized.SetProp("xtb_energy_hartree", match.group(1))
                optimized = Chem.RemoveHs(optimized)
                candidates.append((float(match.group(1)), optimized))
            candidates.sort(key=lambda item: item[0])
            if len(candidates) < per_solvent:
                raise RuntimeError(f"{solvent}: only {len(candidates)} converged optimizations; need {per_solvent}")
            output.extend(conformers.ConformerResult(
                mol=mol, energy=energy, force_field="GFN2-xTB ALPB",
                converged=True, embedded_conformers=len(starts)
            ) for energy, mol in candidates[:per_solvent])
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument("--num-candidates", type=int, default=50)
    parser.add_argument("--per-solvent", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--xtb", default="xtb")
    parser.add_argument("--max-molecules", type=int)
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    conformers = importlib.import_module("utils.3D_conformation_generation")
    with args.input.open(encoding="utf-8-sig", newline="") as source:
        rows = list(csv.DictReader(source))
    smiles_list = list(dict.fromkeys(row["SMILES"].strip() for row in rows if row.get("SMILES", "").strip()))
    if args.max_molecules is not None:
        smiles_list = smiles_list[:args.max_molecules]
    failures = []
    skipped = 0
    for smiles in smiles_list:
        path = args.output_dir / (conformers.hash_smiles(smiles) + ".sdf")
        if path.exists():
            records = list(Chem.SDMolSupplier(str(path), removeHs=True))
            labels = [
                mol.GetProp("solvent") if mol is not None and mol.HasProp("solvent") else ""
                for mol in records
            ]
            expected = ["water"] * args.per_solvent + ["chcl3"] * args.per_solvent
            if labels == expected:
                skipped += 1
                print(f"Reused {path}", flush=True)
            else:
                failures.append((smiles, "existing output has incorrect solvent records; left untouched"))
            continue
        try:
            results = generate_solvent_conformers(
                smiles, args.num_candidates, args.per_solvent, args.threads, args.xtb
            )
            conformers.save_conformers([item.mol for item in results], path.with_suffix(""))
            print(f"Saved {path}", flush=True)
        except (ValueError, RuntimeError, OSError, subprocess.TimeoutExpired) as exc:
            failures.append((smiles, str(exc)))
            print(f"Failed {smiles}: {exc}", flush=True)
    with (args.output_dir / "solvent_failures.csv").open("w", newline="", encoding="utf-8") as out:
        writer = csv.writer(out)
        writer.writerow(["SMILES", "error"])
        writer.writerows(failures)
    if failures:
        raise SystemExit(f"{len(failures)} molecules failed; see solvent_failures.csv")
    print(f"Completed {len(smiles_list)} molecules ({skipped} existing files reused)")


if __name__ == "__main__":
    main()
