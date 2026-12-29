"""Convert one SMILES/SDF pair into padded MCPerm graph tensors."""

import base64
import hashlib
from pathlib import Path

import torch
from rdkit import Chem
from utils.data_utils import (
    attn_mask,
    mol2graph,
    pad_3d_pos,
    pad_attn_bias,
    pad_degree,
    pad_edge_input,
    pad_spatial_pos,
    pad_x,
    pair_wise,
    preprocess_item,
)


def hash_smiles(smiles: str) -> str:
    """Return the same filename key used by conformer generation."""
    sha = hashlib.sha256(smiles.encode()).digest()
    return base64.urlsafe_b64encode(sha).decode("ascii")[:64]


def process_one(
    smiles,
    target,
    conformer_dir,
    max_atom,
    max_degree,
    multi_hop_max_dist,
    max_spd,
    task_type="classification",
    max_conformers=1,
    include_3d=True,
    conformer_pooling="mean",
):
    """Build graph tensors, loading SDF records only when 3D is requested."""
    if max_conformers <= 0:
        raise ValueError("max_conformers must be greater than zero")
    if include_3d:
        file_name = hash_smiles(smiles)
        sdf_path = Path(conformer_dir) / f"{file_name}.sdf"
        if not sdf_path.is_file():
            raise FileNotFoundError(f"Conformer file does not exist: {sdf_path}")

        # Conformer generation uses explicit hydrogens for optimization, but
        # the graph represents hydrogen counts as heavy-atom features.
        supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
        conformer_mols = [
            candidate for candidate in supplier if candidate is not None
        ][:max_conformers]
        if conformer_pooling == "solvent":
            if max_conformers < 2 or max_conformers % 2:
                raise ValueError("Solvent mode requires an even max_conformers >= 2")
            expected = ["water"] * (max_conformers // 2) + ["chcl3"] * (max_conformers // 2)
            labels = [
                mol.GetProp("solvent") if mol.HasProp("solvent") else ""
                for mol in conformer_mols
            ]
            if labels != expected:
                raise ValueError("Solvent SDF must contain equal water then chcl3 records")
        if not conformer_mols:
            raise ValueError(
                f"Cannot read a molecule from conformer file: {sdf_path}"
            )
        mol = conformer_mols[0]
        molecule_source = sdf_path
    else:
        mol = Chem.MolFromSmiles(str(smiles))
        if mol is None:
            raise ValueError(f"Cannot parse SMILES: {smiles}")
        conformer_mols = []
        molecule_source = f"SMILES {smiles!r}"

    if mol.GetNumAtoms() > max_atom:
        raise ValueError(
            f"Molecule has {mol.GetNumAtoms()} heavy atoms, exceeding "
            f"max_atom={max_atom}: {molecule_source}"
        )

    graph = mol2graph(mol)
    positions = []
    if include_3d:
        topology_signature = (
            graph["x"].tobytes(),
            graph["edge_index"].tobytes(),
            graph["edge_attr"].tobytes(),
        )
        for conformer_index, conformer_mol in enumerate(
            conformer_mols, start=1
        ):
            if conformer_mol.GetNumConformers() == 0:
                raise ValueError(
                    f"Conformer record {conformer_index} has no 3D coordinates: "
                    f"{sdf_path}"
                )
            current_graph = mol2graph(conformer_mol)
            current_signature = (
                current_graph["x"].tobytes(),
                current_graph["edge_index"].tobytes(),
                current_graph["edge_attr"].tobytes(),
            )
            if current_signature != topology_signature:
                raise ValueError(
                    f"Conformer record {conformer_index} has a different "
                    f"ordered atom topology: {sdf_path}"
                )
            pos = torch.as_tensor(
                conformer_mol.GetConformer().GetPositions(),
                dtype=torch.float32,
            )
            if not torch.isfinite(pos).all():
                raise ValueError(
                    f"Conformer record {conformer_index} contains non-finite "
                    f"coordinates: {sdf_path}"
                )
            positions.append(pad_3d_pos(pos, max_atom))

    data = preprocess_item(graph)
    attention_mask = attn_mask(data["x"], max_atom)

    data["x"] = pad_x(data["x"], max_atom)
    data["in_degree"] = pad_degree(data["in_degree"], max_atom, max_degree)
    data["edge_input"] = pad_edge_input(
        data["edge_input"], max_atom, multi_hop_max_dist
    )
    data["spatial_pos"] = pad_spatial_pos(
        data["spatial_pos"], max_atom, max_spd
    )
    data["attn_bias"] = pad_attn_bias(data["attn_bias"], max_atom)
    if include_3d:
        data["node_type_edge"] = pair_wise(data["x"], max_atom)
        conformer_count = len(positions)
        padded_position = torch.zeros_like(positions[0])
        positions.extend(
            padded_position.clone()
            for _ in range(max_conformers - conformer_count)
        )
        data["pos"] = torch.stack(positions, dim=0)
        data["conformer_mask"] = (
            torch.arange(max_conformers) < conformer_count
        )

    if task_type == "classification":
        target_tensor = torch.tensor(int(target), dtype=torch.long)
    elif task_type == "regression":
        target_tensor = torch.tensor(float(target), dtype=torch.float32)
    else:
        raise ValueError(f"Unsupported task_type: {task_type}")

    item = {
        "smiles": str(smiles),
        "x": data["x"],
        "in_degree": data["in_degree"],
        "edge_input": data["edge_input"],
        "spatial_pos": data["spatial_pos"],
        "attn_bias": data["attn_bias"],
        "attention_mask": attention_mask,
        "num_atoms": data["num_nodes"],
        "target": target_tensor,
    }
    if include_3d:
        item.update(
            {
                "node_type_edge": data["node_type_edge"],
                "pos": data["pos"],
                "conformer_mask": data["conformer_mask"],
            }
        )
    return item
