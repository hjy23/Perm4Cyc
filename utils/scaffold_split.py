"""HELM-BERT-style Murcko-scaffold partitioning.

This module adapts the scaffold candidate construction used by HELM-BERT's
``11_prepare_permeability_scaffold.py``.  Molecules are grouped by achiral
Murcko scaffold, scaffold groups are never divided between partitions, and six
deterministic candidate group orderings are evaluated.  Candidate selection
first minimizes the deviation from the requested test size and then prefers a
test fold whose scaffolds are less similar to the training scaffolds.

RDKit is imported only when this module is used, so the original random split
path in :mod:`utils.split_dataset` remains usable in lightweight environments.
"""

from __future__ import annotations

import random
from dataclasses import dataclass
from typing import Dict, Iterable, List, Mapping, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold


NO_SCAFFOLD = "__no_scaffold__"
MORGAN_GENERATOR = rdFingerprintGenerator.GetMorganGenerator(
    radius=2,
    fpSize=2048,
)


def generate_scaffold(smiles: str) -> str:
    """Return the achiral Murcko scaffold used by HELM-BERT.

    An empty string is returned when RDKit cannot parse the molecule or create
    a scaffold.  All such rows are subsequently kept in one shared group.
    """
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(
            smiles=str(smiles),
            includeChirality=False,
        )
    except Exception:
        return ""


@dataclass(frozen=True)
class ScaffoldGroupRecord:
    """Rows and assay-availability composition for one scaffold."""

    scaffold: str
    indices: Tuple[int, ...]
    counts: Tuple[int, ...]

    @property
    def size(self) -> int:
        return len(self.indices)


def _valid_measurement_mask(
    values: pd.Series,
    invalid_threshold: float,
) -> pd.Series:
    numeric = pd.to_numeric(values, errors="coerce")
    return numeric.notna() & numeric.gt(float(invalid_threshold))


def _availability_signatures(
    frame: pd.DataFrame,
    composition_columns: Sequence[str],
    invalid_threshold: float,
) -> Tuple[List[Tuple[bool, ...]], List[Tuple[bool, ...]], Tuple[int, ...]]:
    masks = [
        _valid_measurement_mask(frame[column], invalid_threshold).to_numpy(
            dtype=bool
        )
        for column in composition_columns
    ]
    signatures = [
        tuple(bool(mask[row_index]) for mask in masks)
        for row_index in range(len(frame))
    ]
    signature_totals: Dict[Tuple[bool, ...], int] = {}
    for signature in signatures:
        signature_totals[signature] = signature_totals.get(signature, 0) + 1

    # HELM-BERT prioritizes the rarest availability category during greedy
    # assignment.  The signature itself is a deterministic tie-breaker.
    categories = sorted(
        signature_totals,
        key=lambda signature: (signature_totals[signature], signature),
    )
    totals = tuple(signature_totals[signature] for signature in categories)
    return signatures, categories, totals


def _group_counts(
    indices: Iterable[int],
    signatures: Sequence[Tuple[bool, ...]],
    categories: Sequence[Tuple[bool, ...]],
) -> Tuple[int, ...]:
    category_index = {
        signature: position for position, signature in enumerate(categories)
    }
    counts = [0] * len(categories)
    for row_index in indices:
        counts[category_index[signatures[row_index]]] += 1
    return tuple(counts)


def _build_group_records(
    frame: pd.DataFrame,
    smiles_column: str,
    signatures: Sequence[Tuple[bool, ...]],
    categories: Sequence[Tuple[bool, ...]],
) -> List[ScaffoldGroupRecord]:
    scaffold_to_indices: Dict[str, List[int]] = {}
    for row_index, smiles in enumerate(frame[smiles_column].tolist()):
        scaffold = generate_scaffold(smiles) or NO_SCAFFOLD
        scaffold_to_indices.setdefault(scaffold, []).append(row_index)

    return [
        ScaffoldGroupRecord(
            scaffold=scaffold,
            indices=tuple(indices),
            counts=_group_counts(indices, signatures, categories),
        )
        for scaffold, indices in scaffold_to_indices.items()
    ]


def _combine_counts(
    current: Tuple[int, ...],
    added: Tuple[int, ...],
) -> Tuple[int, ...]:
    return tuple(left + right for left, right in zip(current, added))


def _composition_key(
    size: int,
    counts: Tuple[int, ...],
    total_size: int,
    total_counts: Tuple[int, ...],
    target_test_size: int,
) -> Tuple[float, ...]:
    gaps = tuple(
        abs(count - ((total * target_test_size) / total_size))
        for count, total in zip(counts, total_counts)
    )
    return (*gaps, abs(size - target_test_size))


def _greedy_partition(
    records: Sequence[ScaffoldGroupRecord],
    total_size: int,
    total_counts: Tuple[int, ...],
    target_test_size: int,
) -> Tuple[List[ScaffoldGroupRecord], List[ScaffoldGroupRecord]]:
    test_records: List[ScaffoldGroupRecord] = []
    train_records: List[ScaffoldGroupRecord] = []
    test_size = 0
    test_counts = tuple(0 for _ in total_counts)
    remaining_size = sum(record.size for record in records)

    for record in records:
        remaining_size -= record.size
        current_key = _composition_key(
            test_size,
            test_counts,
            total_size,
            total_counts,
            target_test_size,
        )
        candidate_counts = _combine_counts(test_counts, record.counts)
        candidate_key = _composition_key(
            test_size + record.size,
            candidate_counts,
            total_size,
            total_counts,
            target_test_size,
        )
        must_add = (
            test_size < target_test_size
            and (test_size + remaining_size) < target_test_size
        )
        improves = candidate_key < current_key
        overshoots = (test_size + record.size) > target_test_size

        if must_add or (not overshoots and improves):
            test_records.append(record)
            test_size += record.size
            test_counts = candidate_counts
        else:
            train_records.append(record)

    while test_size < target_test_size and train_records:
        best_index = min(
            range(len(train_records)),
            key=lambda index: _composition_key(
                test_size + train_records[index].size,
                _combine_counts(test_counts, train_records[index].counts),
                total_size,
                total_counts,
                target_test_size,
            ),
        )
        record = train_records.pop(best_index)
        test_records.append(record)
        test_size += record.size
        test_counts = _combine_counts(test_counts, record.counts)

    return test_records, train_records


def _seeded_tiebreak(
    record: ScaffoldGroupRecord,
    seed: int,
    strategy: str,
) -> float:
    key = f"{seed}:{strategy}:{record.scaffold}:{record.indices[0]}"
    return random.Random(key).random()


def _scaffold_fingerprint(scaffold: str):
    if scaffold == NO_SCAFFOLD:
        return None
    molecule = Chem.MolFromSmiles(scaffold)
    if molecule is None:
        return None
    return MORGAN_GENERATOR.GetFingerprint(molecule)


def _rarity_scores(
    records: Sequence[ScaffoldGroupRecord],
) -> Dict[str, float]:
    scaffold_to_fingerprint = {
        record.scaffold: _scaffold_fingerprint(record.scaffold)
        for record in records
    }
    valid_items = [
        (scaffold, fingerprint)
        for scaffold, fingerprint in scaffold_to_fingerprint.items()
        if fingerprint is not None
    ]
    scores: Dict[str, float] = {}
    for scaffold, fingerprint in valid_items:
        other_fingerprints = [
            other_fingerprint
            for other_scaffold, other_fingerprint in valid_items
            if other_scaffold != scaffold
        ]
        if not other_fingerprints:
            scores[scaffold] = 1.0
        else:
            nearest_similarity = max(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprint,
                    other_fingerprints,
                )
            )
            scores[scaffold] = 1.0 - nearest_similarity

    for record in records:
        scores.setdefault(record.scaffold, 0.0)
    return scores


def _ordered_records(
    records: Sequence[ScaffoldGroupRecord],
    seed: int,
    strategy: str,
    rarity_scores: Mapping[str, float],
) -> List[ScaffoldGroupRecord]:
    ordered = list(records)
    prefer_small = "small" in strategy
    seeded = "seeded" in strategy
    prefer_rare = strategy.startswith("rare")

    if seeded:
        ordered.sort(
            key=lambda record: _seeded_tiebreak(record, seed, strategy)
        )
    ordered.sort(key=lambda record: record.indices[0], reverse=True)
    ordered.sort(key=lambda record: record.size, reverse=not prefer_small)
    if prefer_rare:
        ordered.sort(
            key=lambda record: rarity_scores.get(record.scaffold, 0.0),
            reverse=True,
        )
    # Counts already follow rarest-to-most-common category order.
    ordered.sort(
        key=lambda record: tuple(
            (count > 0, count) for count in record.counts
        ),
        reverse=True,
    )
    return ordered


def _novelty_penalties(
    test_records: Sequence[ScaffoldGroupRecord],
    train_records: Sequence[ScaffoldGroupRecord],
) -> Tuple[float, float]:
    train_fingerprints = [
        _scaffold_fingerprint(record.scaffold) for record in train_records
    ]
    train_fingerprints = [
        fingerprint
        for fingerprint in train_fingerprints
        if fingerprint is not None
    ]
    if not train_fingerprints:
        return 1.0, 1.0

    weighted_similarity = 0.0
    total_weight = 0
    worst_similarity = 0.0
    for record in test_records:
        fingerprint = _scaffold_fingerprint(record.scaffold)
        best_similarity = (
            1.0
            if fingerprint is None
            else max(
                DataStructs.BulkTanimotoSimilarity(
                    fingerprint,
                    train_fingerprints,
                )
            )
        )
        weighted_similarity += best_similarity * record.size
        total_weight += record.size
        worst_similarity = max(worst_similarity, best_similarity)

    if total_weight == 0:
        return 1.0, 1.0
    return weighted_similarity / total_weight, worst_similarity


def _candidate_score(
    test_records: Sequence[ScaffoldGroupRecord],
    train_records: Sequence[ScaffoldGroupRecord],
    total_size: int,
    total_counts: Tuple[int, ...],
    target_test_size: int,
) -> Tuple[float, ...]:
    test_size = sum(record.size for record in test_records)
    test_counts = tuple(0 for _ in total_counts)
    for record in test_records:
        test_counts = _combine_counts(test_counts, record.counts)

    tiny_group_share = (
        sum(record.size for record in test_records if record.size <= 2)
        / test_size
        if test_size
        else 1.0
    )
    no_scaffold_share = (
        sum(
            record.size
            for record in test_records
            if record.scaffold == NO_SCAFFOLD
        )
        / test_size
        if test_size
        else 1.0
    )
    mean_similarity, worst_similarity = _novelty_penalties(
        test_records,
        train_records,
    )
    composition_key = _composition_key(
        test_size,
        test_counts,
        total_size,
        total_counts,
        target_test_size,
    )
    return (
        composition_key[-1],
        mean_similarity,
        worst_similarity,
        tiny_group_share,
        no_scaffold_share,
        *composition_key[:-1],
    )


def helm_bert_scaffold_split_indices(
    frame: pd.DataFrame,
    *,
    smiles_column: str,
    test_size: float,
    seed: int,
    composition_columns: Sequence[str],
    invalid_threshold: float = -10.0,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, object]]:
    """Return scaffold-disjoint train/test indices and audit diagnostics."""
    if not composition_columns:
        raise ValueError("At least one composition column is required")
    missing_columns = set(composition_columns).difference(frame.columns)
    if missing_columns:
        raise ValueError(
            "Input CSV is missing scaffold composition columns: "
            f"{sorted(missing_columns)}"
        )

    signatures, categories, total_counts = _availability_signatures(
        frame,
        composition_columns,
        invalid_threshold,
    )
    records = _build_group_records(
        frame,
        smiles_column,
        signatures,
        categories,
    )
    if len(records) < 2:
        raise ValueError(
            "Scaffold splitting requires at least two distinct Murcko "
            "scaffold groups"
        )

    target_test_size = round(len(frame) * float(test_size))
    target_test_size = max(1, min(target_test_size, len(frame) - 1))
    rarity_scores = _rarity_scores(records)
    strategies = (
        "large_first",
        "small_first",
        "rare_large_first",
        "rare_small_first",
        "seeded_large_first",
        "seeded_small_first",
    )

    best_strategy: Optional[str] = None
    best_train: Optional[List[ScaffoldGroupRecord]] = None
    best_test: Optional[List[ScaffoldGroupRecord]] = None
    best_score: Optional[Tuple[float, ...]] = None
    candidate_diagnostics: Dict[str, Dict[str, float | int]] = {}

    for strategy in strategies:
        ordered = _ordered_records(records, seed, strategy, rarity_scores)
        test_records, train_records = _greedy_partition(
            ordered,
            len(frame),
            total_counts,
            target_test_size,
        )
        score = _candidate_score(
            test_records,
            train_records,
            len(frame),
            total_counts,
            target_test_size,
        )
        mean_similarity, worst_similarity = _novelty_penalties(
            test_records,
            train_records,
        )
        candidate_diagnostics[strategy] = {
            "test_rows": sum(record.size for record in test_records),
            "test_scaffolds": len(test_records),
            "mean_nearest_scaffold_similarity": mean_similarity,
            "worst_nearest_scaffold_similarity": worst_similarity,
        }
        if best_score is None or score < best_score:
            best_strategy = strategy
            best_train = train_records
            best_test = test_records
            best_score = score

    assert best_strategy is not None
    assert best_train is not None
    assert best_test is not None

    train_indices = np.sort(
        np.asarray(
            [index for record in best_train for index in record.indices],
            dtype=np.int64,
        )
    )
    test_indices = np.sort(
        np.asarray(
            [index for record in best_test for index in record.indices],
            dtype=np.int64,
        )
    )
    train_scaffolds = {record.scaffold for record in best_train}
    test_scaffolds = {record.scaffold for record in best_test}
    overlap = train_scaffolds & test_scaffolds
    if overlap:
        raise RuntimeError(
            f"Generated scaffold partitions overlap by {len(overlap)} groups"
        )

    selected = candidate_diagnostics[best_strategy]
    diagnostics: Dict[str, object] = {
        "method": "helm_bert_scaffold",
        "selected_strategy": best_strategy,
        "target_test_rows": target_test_size,
        "train_scaffolds": len(train_scaffolds),
        "test_scaffolds": len(test_scaffolds),
        "total_scaffolds": len(records),
        "no_scaffold_rows": sum(
            record.size for record in records if record.scaffold == NO_SCAFFOLD
        ),
        "composition_columns": list(composition_columns),
        "composition_categories": [
            "|".join(
                f"{column}={int(present)}"
                for column, present in zip(composition_columns, signature)
            )
            for signature in categories
        ],
        "composition_totals": list(total_counts),
        "mean_nearest_scaffold_similarity": selected[
            "mean_nearest_scaffold_similarity"
        ],
        "worst_nearest_scaffold_similarity": selected[
            "worst_nearest_scaffold_similarity"
        ],
        "candidates": candidate_diagnostics,
    }
    return train_indices, test_indices, diagnostics
