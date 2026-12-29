"""Shortest-path backend with an optional Cython accelerator.

The repository ships ``pyalgos.pyx`` but not a prebuilt extension. Import it
through the ``utils`` package to avoid accidentally loading an unrelated
top-level module named ``pyalgos``. If compilation is unavailable, the NumPy
implementation below preserves the same public API.
"""

from __future__ import annotations

import os
import tempfile
import warnings
from pathlib import Path
from typing import List, Tuple

import numpy as np


UNREACHABLE_DISTANCE = 510
_CYTHON_BACKEND = None
_CYTHON_ERROR = None


def _load_cython_backend():
    if os.environ.get("MCPERM_DISABLE_CYTHON") == "1":
        return None
    try:
        import pyximport

        build_dir = Path(tempfile.gettempdir()) / "mcperm_pyxbuild"
        build_dir.mkdir(parents=True, exist_ok=True)
        pyximport.install(
            setup_args={"include_dirs": np.get_include()},
            build_dir=str(build_dir),
            language_level=3,
        )
        from . import pyalgos as backend

        required = ("floyd_warshall", "gen_edge_input")
        missing = [name for name in required if not callable(getattr(backend, name, None))]
        if missing:
            raise AttributeError(
                f"compiled utils.pyalgos is missing functions: {', '.join(missing)}"
            )
        return backend
    except Exception as exc:  # A working compiler is an optional optimization.
        global _CYTHON_ERROR
        _CYTHON_ERROR = exc
        return None


_CYTHON_BACKEND = _load_cython_backend()
if _CYTHON_BACKEND is None and os.environ.get("MCPERM_DISABLE_CYTHON") != "1":
    warnings.warn(
        "MCPerm could not load its Cython graph backend; using the NumPy "
        f"fallback ({type(_CYTHON_ERROR).__name__}: {_CYTHON_ERROR}).",
        RuntimeWarning,
        stacklevel=2,
    )


def backend_name() -> str:
    """Return the active implementation name for diagnostics."""
    return "cython" if _CYTHON_BACKEND is not None else "numpy"


def floyd_warshall(adjacency_matrix: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return all-pairs distances and the intermediate-node path matrix."""
    if _CYTHON_BACKEND is not None:
        return _CYTHON_BACKEND.floyd_warshall(adjacency_matrix)

    adjacency = np.asarray(adjacency_matrix)
    if adjacency.ndim != 2 or adjacency.shape[0] != adjacency.shape[1]:
        raise ValueError("adjacency_matrix must be square")

    node_count = adjacency.shape[0]
    distances = adjacency.astype(np.int64, order="C", casting="safe", copy=True)
    paths = np.zeros((node_count, node_count), dtype=np.int64)
    diagonal = np.eye(node_count, dtype=bool)
    distances[(distances == 0) & ~diagonal] = UNREACHABLE_DISTANCE
    distances[diagonal] = 0

    # Vectorize the i/j dimensions while retaining the original k iteration.
    for intermediate in range(node_count):
        via_intermediate = (
            distances[:, intermediate, None]
            + distances[intermediate, None, :]
        )
        improved = distances > via_intermediate
        distances[improved] = via_intermediate[improved]
        paths[improved] = intermediate

    unreachable = distances >= UNREACHABLE_DISTANCE
    distances[unreachable] = UNREACHABLE_DISTANCE
    paths[unreachable] = UNREACHABLE_DISTANCE
    return distances, paths


def _intermediate_nodes(
    paths: np.ndarray,
    source: int,
    target: int,
    *,
    depth: int = 0,
) -> List[int]:
    if depth > paths.shape[0]:
        raise RuntimeError("Invalid shortest-path matrix contains a cycle")
    intermediate = int(paths[source, target])
    if intermediate in (0, UNREACHABLE_DISTANCE):
        return []
    return (
        _intermediate_nodes(paths, source, intermediate, depth=depth + 1)
        + [intermediate]
        + _intermediate_nodes(paths, intermediate, target, depth=depth + 1)
    )


def gen_edge_input(
    max_dist: int,
    path: np.ndarray,
    edge_feat: np.ndarray,
) -> np.ndarray:
    """Collect edge features along each reachable shortest path."""
    if _CYTHON_BACKEND is not None:
        return _CYTHON_BACKEND.gen_edge_input(max_dist, path, edge_feat)

    paths = np.asarray(path, dtype=np.int64, order="C")
    edge_features = np.asarray(edge_feat, dtype=np.int64, order="C")
    if paths.ndim != 2 or paths.shape[0] != paths.shape[1]:
        raise ValueError("path must be square")
    if edge_features.ndim != 3 or edge_features.shape[:2] != paths.shape:
        raise ValueError("edge_feat must have shape [nodes, nodes, features]")

    max_dist = int(max_dist)
    if max_dist < 0:
        raise ValueError("max_dist must be non-negative")
    node_count = paths.shape[0]
    result = np.full(
        (node_count, node_count, max_dist, edge_features.shape[-1]),
        -1,
        dtype=np.int64,
    )

    for source in range(node_count):
        for target in range(node_count):
            if source == target or paths[source, target] == UNREACHABLE_DISTANCE:
                continue
            nodes = [source]
            nodes.extend(_intermediate_nodes(paths, source, target))
            nodes.append(target)
            for position, (left, right) in enumerate(zip(nodes, nodes[1:])):
                if position >= max_dist:
                    break
                result[source, target, position, :] = edge_features[left, right, :]
    return result
