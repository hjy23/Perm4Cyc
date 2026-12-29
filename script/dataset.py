"""Dataset wrapper for graph tensors, SMILES tokens, and HELM-BERT tokens."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer

from script.local_transformers import (
    has_local_auto_class,
    is_local_pretrained_directory,
    load_local_tokenizer,
)


_HELM_PEPTIDE_ID_PATTERN = re.compile(r"\bPEPTIDE\d+\b")
_HELM_CONNECTION_PATTERN = re.compile(
    r"^[^,]+,[^,]+,(\d+):R(\d+)-(\d+):R(\d+)$"
)
_GRAPH_SHARED_FIELDS = {"x", "in_degree", "attention_mask", "attn_bias"}
_GRAPH_2D_FIELDS = {"spatial_pos", "edge_input"}
_GRAPH_3D_FIELDS = {"pos", "node_type_edge", "conformer_mask"}


def normalize_helm(helm: str) -> str:
    """Normalize dataset-specific HELM IDs and connection ordering.

    HELM-BERT pretraining normalizes a single peptide polymer to ``PEPTIDE1``
    and sorts connection records deterministically.  CycPeptMPDB commonly
    stores the database row ID in the polymer name (for example
    ``PEPTIDE8185``), which would otherwise expose an irrelevant identifier to
    the encoder.
    """
    normalized = str(helm).strip()
    if not normalized:
        raise ValueError("HELM value must not be empty")

    polymer_section = normalized.split("$", maxsplit=1)[0]
    polymer_ids = list(dict.fromkeys(_HELM_PEPTIDE_ID_PATTERN.findall(polymer_section)))
    if len(polymer_ids) == 1:
        normalized = re.sub(
            rf"\b{re.escape(polymer_ids[0])}\b",
            "PEPTIDE1",
            normalized,
        )

    sections = normalized.split("$")
    if len(sections) > 1 and sections[1]:
        connection_records = sections[1].split("|")

        def connection_key(record: str):
            match = _HELM_CONNECTION_PATTERN.match(record)
            if match is None:
                return (1, record)
            source_index, source_r, target_index, target_r = (
                int(value) for value in match.groups()
            )
            return (
                0,
                source_index,
                target_index,
                source_r,
                target_r,
                record,
            )

        sections[1] = "|".join(sorted(connection_records, key=connection_key))
        normalized = "$".join(sections)
    return normalized


class CyclicPeptideDataset(Dataset):
    """Load graph tensors and tokenize molecular strings once at startup."""

    def __init__(
        self,
        preprocessed_file,
        tokenizer_name: Optional[str] = None,
        max_length: int = 128,
        tokenizer_revision: Optional[str] = None,
        trust_remote_code: bool = False,
        sequence_enabled: bool = True,
        graph_2d_enabled: bool = True,
        graph_3d_enabled: bool = True,
        graph_2d_model: str = "graphormer",
        graph_3d_model: str = "graphormer",
        helm_enabled: bool = False,
        helm_tokenizer_name: Optional[str] = None,
        helm_max_length: int = 512,
        helm_tokenizer_revision: Optional[str] = None,
        helm_trust_remote_code: bool = True,
        sample_targets: Optional[Sequence[Tuple[str, float | int]]] = None,
        task_type: Optional[str] = None,
    ) -> None:
        self.preprocessed_file = Path(preprocessed_file).expanduser().resolve()
        self.max_length = max_length
        self.tokenizer_name = tokenizer_name
        self.sequence_enabled = sequence_enabled
        self.graph_2d_enabled = graph_2d_enabled
        self.graph_3d_enabled = graph_3d_enabled
        self.graph_2d_model = str(graph_2d_model).strip().lower()
        self.graph_3d_model = str(graph_3d_model).strip().lower()
        self.helm_enabled = helm_enabled
        self.helm_tokenizer_name = helm_tokenizer_name
        self.helm_max_length = helm_max_length

        payload = torch.load(
            self.preprocessed_file,
            map_location="cpu",
            weights_only=True,
        )
        if isinstance(payload, dict) and "items" in payload:
            self.data = payload["items"]
            self.metadata: Dict[str, Any] = payload.get("metadata", {})
        else:
            raise ValueError(
                "Cache must be a mapping containing 'items': "
                f"{self.preprocessed_file}"
            )
        if not self.data:
            raise ValueError(f"Preprocessed cache is empty: {self.preprocessed_file}")

        # A feature cache can cover the union of several assays and therefore
        # deliberately contains no assay-specific target. Materialize the
        # current training view in CSV order and attach its targets only in
        # memory. This keeps expensive molecular features reusable without
        # leaking one assay's labels into another assay run.
        if sample_targets is not None:
            if task_type not in {"classification", "regression"}:
                raise ValueError(
                    "task_type must be classification or regression when "
                    "sample_targets are supplied"
                )
            item_by_smiles: Dict[str, Dict[str, Any]] = {}
            for item in self.data:
                smiles = str(item["smiles"])
                if smiles in item_by_smiles:
                    raise ValueError(
                        f"Feature cache contains duplicate SMILES: {smiles}"
                    )
                item_by_smiles[smiles] = item

            selected_items = []
            missing_smiles = []
            for smiles, target in sample_targets:
                normalized_smiles = str(smiles)
                cached_item = item_by_smiles.get(normalized_smiles)
                if cached_item is None:
                    missing_smiles.append(normalized_smiles)
                    continue
                selected_item = dict(cached_item)
                selected_item["target"] = (
                    torch.tensor(int(target), dtype=torch.long)
                    if task_type == "classification"
                    else torch.tensor(float(target), dtype=torch.float32)
                )
                selected_items.append(selected_item)

            if not selected_items:
                raise ValueError(
                    "None of the requested training SMILES are present in the "
                    f"feature cache: {self.preprocessed_file}"
                )
            self.data = selected_items
            self.metadata = dict(self.metadata)
            self.metadata["task_type"] = task_type
            self.metadata["requested_rows"] = len(sample_targets)
            self.metadata["selected_rows"] = len(selected_items)
            self.metadata["missing_requested_rows"] = len(missing_smiles)
            self.metadata["missing_requested_smiles"] = missing_smiles

        # Derive runtime capability details from the current cache tensors.
        contains_graph_3d = all(
            "pos" in item and "node_type_edge" in item for item in self.data
        )
        self.metadata["contains_graph_3d"] = contains_graph_3d
        if contains_graph_3d:
            cached_conformer_slots = []
            available_conformer_counts = []
            for item in self.data:
                positions = item["pos"]
                if positions.ndim != 3:
                    raise ValueError(
                        "Cached 3D positions must have shape "
                        "[conformers, nodes, 3], got "
                        f"{tuple(positions.shape)}"
                    )
                slots = int(positions.size(0))
                cached_conformer_slots.append(slots)
                mask = item.get("conformer_mask")
                if mask is None:
                    raise ValueError("Cached 3D item is missing 'conformer_mask'")
                available_conformer_counts.append(
                    int(mask.to(dtype=torch.bool).sum().item())
                )
            self.metadata.setdefault(
                "max_conformers", max(cached_conformer_slots)
            )
            self.metadata.setdefault(
                "min_available_conformers", min(available_conformer_counts)
            )
            self.metadata.setdefault(
                "max_available_conformers", max(available_conformer_counts)
            )
            self.metadata.setdefault(
                "mean_available_conformers",
                sum(available_conformer_counts) / len(available_conformer_counts),
            )

        # A cache may be a reusable multimodal superset or a 3D-free cache.
        # Discard inactive graph fields only from this in-memory dataset so
        # DataLoader workers do not collate or transfer them to the GPU.
        graph_fields = _GRAPH_SHARED_FIELDS | _GRAPH_2D_FIELDS | _GRAPH_3D_FIELDS
        active_graph_fields = set()
        if self.graph_2d_enabled or self.graph_3d_enabled:
            active_graph_fields.update(_GRAPH_SHARED_FIELDS)
        if self.graph_2d_enabled or (
            self.graph_3d_enabled and self.graph_3d_model == "graphgps"
        ):
            active_graph_fields.update(_GRAPH_2D_FIELDS)
        if self.graph_3d_enabled:
            active_graph_fields.update(_GRAPH_3D_FIELDS)
        inactive_graph_fields = graph_fields - active_graph_fields
        for item in self.data:
            for field in inactive_graph_fields:
                item.pop(field, None)
            item.pop("num_atoms", None)

        self.tokenizer = None
        self.tokenizer_vocab_size = None
        self.input_ids = None
        self.clm_attention_masks = None
        self.max_token_id = None
        if self.sequence_enabled:
            self.tokenizer = self._load_tokenizer(
                tokenizer_name=tokenizer_name,
                tokenizer_revision=tokenizer_revision,
                trust_remote_code=trust_remote_code,
            )
            if self.tokenizer.pad_token_id is None:
                raise ValueError(
                    f"Tokenizer for '{tokenizer_name}' "
                    "does not define a padding token"
                )
            self.tokenizer_vocab_size = len(self.tokenizer)
            encoding = self.tokenizer(
                self.smiles,
                padding="max_length",
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            self.input_ids = encoding["input_ids"]
            self.clm_attention_masks = encoding["attention_mask"]
            self.max_token_id = int(self.input_ids.max().item())

        self.helm_tokenizer = None
        self.helm_input_ids = None
        self.helm_attention_masks = None
        self.helm_tokenizer_vocab_size = None
        self.helm_max_token_id = None
        self._helm_strings: List[str] = []
        if self.helm_enabled:
            if not helm_tokenizer_name:
                raise ValueError(
                    "helm_tokenizer_name is required when the HELM branch is enabled"
                )
            if any("helm" not in item for item in self.data):
                raise ValueError(
                    "Graph cache does not contain HELM strings; rebuild it from a "
                    "CSV containing the configured HELM column"
                )
            self._helm_strings = [normalize_helm(item["helm"]) for item in self.data]
            if is_local_pretrained_directory(helm_tokenizer_name):
                self.helm_tokenizer = load_local_tokenizer(
                    helm_tokenizer_name
                )
            else:
                self.helm_tokenizer = AutoTokenizer.from_pretrained(
                    helm_tokenizer_name,
                    revision=helm_tokenizer_revision,
                    trust_remote_code=helm_trust_remote_code,
                )
            if self.helm_tokenizer.pad_token_id is None:
                raise ValueError(
                    f"HELM tokenizer for '{helm_tokenizer_name}' does not define "
                    "a padding token"
                )
            tokenizer_limit = getattr(
                self.helm_tokenizer, "model_max_length", None
            )
            if (
                isinstance(tokenizer_limit, int)
                and tokenizer_limit < 1_000_000
                and self.helm_max_length > tokenizer_limit
            ):
                raise ValueError(
                    f"helm_model.max_len={self.helm_max_length} exceeds the "
                    f"HELM tokenizer limit={tokenizer_limit}"
                )
            helm_encoding = self.helm_tokenizer(
                self._helm_strings,
                padding="max_length",
                truncation=True,
                max_length=self.helm_max_length,
                return_tensors="pt",
            )
            self.helm_input_ids = helm_encoding["input_ids"]
            self.helm_attention_masks = helm_encoding["attention_mask"]
            self.helm_tokenizer_vocab_size = len(self.helm_tokenizer)
            self.helm_max_token_id = int(self.helm_input_ids.max().item())

        # Normalized strings are retained separately when HELM is active.
        # Removing the cached raw strings reduces per-worker dataset memory.
        for item in self.data:
            item.pop("helm", None)

    @staticmethod
    def _load_tokenizer(
        tokenizer_name: Optional[str],
        tokenizer_revision: Optional[str],
        trust_remote_code: bool,
    ):
        """Load the tokenizer paired with PeptideCLM-2."""
        if not tokenizer_name:
            raise ValueError("tokenizer_name is required")
        if is_local_pretrained_directory(tokenizer_name):
            if has_local_auto_class(
                tokenizer_name,
                "AutoTokenizer",
                config_filenames=("tokenizer_config.json", "config.json"),
            ):
                return load_local_tokenizer(tokenizer_name)
            return AutoTokenizer.from_pretrained(
                tokenizer_name,
                local_files_only=True,
            )
        # Token IDs are meaningful only for the vocabulary used during model
        # pretraining, so this normally points to the model repository.
        return AutoTokenizer.from_pretrained(
            tokenizer_name,
            revision=tokenizer_revision,
            trust_remote_code=trust_remote_code,
        )

    @property
    def smiles(self) -> List[str]:
        return [str(item["smiles"]) for item in self.data]

    @property
    def helm(self) -> List[str]:
        """Return normalized HELM strings consumed by HELM-BERT."""
        return list(self._helm_strings)

    @property
    def targets(self) -> List[float | int]:
        """Return classification labels or continuous regression targets."""
        task_type = str(self.metadata.get("task_type", "classification"))
        values: List[float | int] = []
        for item in self.data:
            value = item.get("target")
            if value is None:
                raise KeyError("Cached item does not contain 'target'")
            value = value.item() if torch.is_tensor(value) else value
            values.append(float(value) if task_type == "regression" else int(value))
        return values

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        # Return a shallow copy so worker-side additions never mutate the cache.
        item = dict(self.data[idx])
        if self.graph_3d_enabled:
            positions = item["pos"]
            if positions.ndim != 3:
                raise ValueError(
                    "Cached 3D positions must have shape [conformers, nodes, 3], "
                    f"got {tuple(positions.shape)}"
                )
            item["pos"] = positions
            conformer_mask = item.get("conformer_mask")
            if conformer_mask is None:
                raise ValueError("Cached 3D item is missing 'conformer_mask'")
            conformer_mask = conformer_mask.to(dtype=torch.bool)
            if tuple(conformer_mask.shape) != (positions.size(0),):
                raise ValueError(
                    "Cached conformer_mask must have shape "
                    f"[{positions.size(0)}], got {tuple(conformer_mask.shape)}"
                )
            if not conformer_mask.any():
                raise ValueError("Cached sample has no valid conformer")
            item["conformer_mask"] = conformer_mask
        if self.sequence_enabled:
            item["input_ids"] = self.input_ids[idx]
            item["attention_mask_clm"] = self.clm_attention_masks[idx]
        if self.helm_enabled:
            item["helm_input_ids"] = self.helm_input_ids[idx]
            item["helm_attention_mask"] = self.helm_attention_masks[idx]
        return item
