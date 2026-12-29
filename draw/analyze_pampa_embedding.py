"""Plot t-SNE projections of the four PAMPA random-test modalities.

Run from any directory: python draw/analyze_pampa_embedding.py
Dependencies: numpy, pandas, matplotlib, scikit-learn, threadpoolctl.
Each projection uses fold 1 features, cosine distance, and seed 42.
"""
from pathlib import Path
import gzip
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from sklearn.manifold import TSNE
from threadpoolctl import threadpool_limits


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/comparison/PAMPA_20261021_081829_regression_0.879/results"
INPUT = RESULTS / "pampa_random_test_branches_and_fusion.jsonl.gz"
OUTPUT = Path(__file__).resolve().parent / "pampa_embeddings"
FEATURES = {"SMILES": "clm_feat", "2D graph": "graph_2d",
            "3D graph": "graph_3d", "HELM": "helm_feat"}
DISPLAY_FOLD = 1

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 19,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def load_data():
    with gzip.open(INPUT, "rt", encoding="utf-8") as handle:
        data = pd.DataFrame(json.loads(line) for line in handle if line.strip())
    if data.empty or data.duplicated(["input_row", "fold"]).any():
        raise ValueError("Empty feature file or duplicate sample/fold")
    if set(data["target_column"]) != {"PAMPA"} or not data["cache_status"].eq("ok").all():
        raise ValueError("Expected PAMPA records with successfully cached features")
    data["target"] = pd.to_numeric(data["target"], errors="raise")
    data["prediction"] = pd.to_numeric(data["prediction"], errors="raise")
    if not np.isfinite(data[["target", "prediction"]].to_numpy()).all():
        raise ValueError("Targets and predictions must be finite")
    groups = data.groupby("input_row", sort=True)
    if not groups["fold"].apply(lambda x: tuple(sorted(x)) == (1, 2, 3, 4, 5)).all():
        raise ValueError("Every sample must have exactly one record per fold")
    if (groups[["SMILES", "target"]].nunique() != 1).any().any():
        raise ValueError("Sample identity or target differs between folds")
    samples = groups.agg(SMILES=("SMILES", "first"), target=("target", "first"),
                         prediction=("prediction", "mean")).reset_index()
    saved = pd.read_csv(RESULTS / "ensemble_test_predictions.csv")
    joined = samples.merge(saved[["SMILES", "target", "ensemble_prediction"]],
                           on="SMILES", suffixes=("", "_saved"), validate="one_to_one")
    if len(joined) != len(samples) or len(joined) != len(saved):
        raise ValueError("Feature and ensemble test cohorts differ")
    np.testing.assert_allclose(joined["target"], joined["target_saved"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(joined["prediction"], joined["ensemble_prediction"], atol=1e-5, rtol=0)

    fold = data[data["fold"] == DISPLAY_FOLD].set_index("input_row").loc[samples["input_row"]]
    matrices = {}
    for name, key in FEATURES.items():
        matrix = np.asarray(fold[key].tolist(), dtype=np.float64)
        if matrix.ndim != 2 or not np.isfinite(matrix).all() or np.any(np.linalg.norm(matrix, axis=1) == 0):
            raise ValueError(f"Invalid or zero {name} feature vector")
        matrices[name] = matrix
    return samples, matrices


def main():
    OUTPUT.mkdir(parents=True, exist_ok=True)
    samples, matrices = load_data()
    coordinates = samples.copy()
    norm = Normalize(vmin=samples["target"].min(), vmax=samples["target"].max())
    order = np.argsort(-samples["target"].to_numpy(), kind="stable")
    for name, matrix in matrices.items():
        with threadpool_limits(limits=1):
            xy = TSNE(n_components=2, perplexity=30, metric="cosine", init="random",
                      learning_rate=200, n_iter=1000, random_state=42).fit_transform(matrix)
        coordinates[f"{name}_1"] = xy[:, 0]
        coordinates[f"{name}_2"] = xy[:, 1]
        fig = plt.figure(figsize=(7.5, 6.5))
        ax = fig.add_axes([0.16, 0.15, 0.60, 0.74])
        points = ax.scatter(xy[order, 0], xy[order, 1], c=samples["target"].to_numpy()[order],
                            cmap="plasma", norm=norm, s=45, edgecolors="white", linewidths=0.25)
        ax.set_title(f"{name}  (d = {matrix.shape[1]})", fontsize=26, fontweight="bold", pad=5)
        ax.set_xlabel("t-SNE 1", fontsize=22, labelpad=2)
        ax.set_ylabel("t-SNE 2", fontsize=22, labelpad=2)
        ax.tick_params(labelsize=19, length=2, pad=2)
        ax.xaxis.set_major_locator(MaxNLocator(3))
        ax.yaxis.set_major_locator(MaxNLocator(3))
        ax.margins(0.04)
        ax.set_aspect("equal", adjustable="datalim")
        cax = fig.add_axes([0.79, 0.15, 0.025, 0.74])
        colorbar = fig.colorbar(points, cax=cax)
        colorbar.set_label("Observed PAMPA log permeability", fontsize=18)
        colorbar.ax.tick_params(labelsize=19, length=2)
        for ext in ("pdf", "svg", "png"):
            fig.savefig(OUTPUT / f"pampa_tsne_{FEATURES[name]}.{ext}", dpi=400,
                        transparent=True)
        plt.close(fig)
        print(f"Completed {name}: {matrix.shape}", flush=True)
    coordinates.to_csv(OUTPUT / "test_samples_and_tsne_coordinates.csv", index=False, encoding="utf-8-sig")
    print(f"Wrote figures and coordinates for {len(samples)} test samples to {OUTPUT}")


if __name__ == "__main__":
    main()
