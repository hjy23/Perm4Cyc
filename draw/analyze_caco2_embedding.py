"""Visualize the five-fold Caco-2 test representations.

Run from any working directory:
    python draw/analyze_caco2_embedding.py

Dependencies: numpy, pandas, scipy, matplotlib, scikit-learn, umap-learn.
Each fold's latent space is analyzed independently. The visualized fold is
selected with DISPLAY_FOLD; prediction residuals use the five-fold ensemble.
UMAP and t-SNE are unsupervised and use cosine distance.
"""

from pathlib import Path
import argparse
import gzip
import json
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.ticker import MaxNLocator
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.manifold import TSNE, trustworthiness
from sklearn.metrics import pairwise_distances
from umap import UMAP


ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/comparison/Caco2_20261009_032157_regression_0.833/results"
INPUT = RESULTS / "caco2_random_test_branches_and_fusion.jsonl.gz"
OUTPUT = Path(__file__).resolve().parent / "caco2_embeddings"
FEATURES = {
    "SMILES": "clm_feat",
    "2D graph": "graph_2d",
    "3D graph": "graph_3d",
    "HELM": "helm_feat",
    "Fusion": "fusion_feature",
}
DISPLAY_FOLD = 1
NEIGHBORS = 10
UMAP_NEIGHBORS = [5, 15, 30, 50]
UMAP_MIN_DISTANCES = [0.1, 0.5]
SEEDS = [42, 7, 123]
MIN_DIST = 0.1
TSNE_PERPLEXITY = 30
HIGH_ERROR_FRACTION = 0.10
TARGET_CMAP = "plasma"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 9,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def load_data():
    with gzip.open(INPUT, "rt", encoding="utf-8") as handle:
        data = pd.DataFrame([json.loads(line) for line in handle if line.strip()])
    if data.empty or data.duplicated(["input_row", "fold"]).any():
        raise ValueError("Empty feature file or duplicate sample/fold")
    if set(data["target_column"]) != {"Caco2"} or not data["cache_status"].eq("ok").all():
        raise ValueError("Expected Caco2 records with successfully cached features")
    data["target"] = pd.to_numeric(data["target"], errors="raise")
    data["prediction"] = pd.to_numeric(data["prediction"], errors="raise")
    if not np.isfinite(data[["target", "prediction"]].to_numpy()).all():
        raise ValueError("Targets and predictions must be finite")
    grouped = data.groupby("input_row", sort=True)
    if not grouped["fold"].apply(lambda x: tuple(sorted(x)) == (1, 2, 3, 4, 5)).all():
        raise ValueError("Every molecule must have exactly one record for folds 1–5")
    if (grouped[["SMILES", "target"]].nunique() != 1).any().any():
        raise ValueError("Sample identity or target differs between folds")
    samples = grouped.agg(SMILES=("SMILES", "first"), target=("target", "first"),
                          prediction=("prediction", "mean")).reset_index()
    if samples["SMILES"].duplicated().any():
        raise ValueError("SMILES must uniquely identify each test molecule")
    saved = pd.read_csv(RESULTS / "ensemble_test_predictions.csv")
    joined = samples.merge(saved[["SMILES", "target", "ensemble_prediction"]],
                           on="SMILES", suffixes=("", "_saved"), validate="one_to_one")
    if len(joined) != len(samples) or len(joined) != len(saved):
        raise ValueError("Representation and ensemble test cohorts differ")
    np.testing.assert_allclose(joined["target"], joined["target_saved"], atol=1e-6, rtol=0)
    np.testing.assert_allclose(joined["prediction"], joined["ensemble_prediction"], atol=1e-5, rtol=0)

    source = pd.read_csv(ROOT / "data/CycPeptMPDB_Peptide_Assay_Caco2_processed_test.csv",
                         usecols=["ID", "SMILES"])
    samples = samples.merge(source, on="SMILES", how="left", validate="one_to_one")
    samples["residual"] = samples["prediction"] - samples["target"]
    samples["abs_error"] = samples["residual"].abs()
    # Stable ordering makes ties reproducible and supplies 1-based labels.
    order = samples.sort_values(["abs_error", "input_row"], ascending=[False, True]).index
    samples["error_rank"] = 0
    samples.loc[order, "error_rank"] = np.arange(1, len(samples) + 1)
    samples["high_error"] = samples["error_rank"] <= int(np.ceil(len(samples) * HIGH_ERROR_FRACTION))

    features = {}
    for fold in range(1, 6):
        fold_data = data[data["fold"] == fold].set_index("input_row").loc[samples["input_row"]]
        for name, key in FEATURES.items():
            matrix = np.asarray(fold_data[key].tolist(), dtype=np.float64)
            if matrix.ndim != 2 or not np.isfinite(matrix).all():
                raise ValueError(f"Invalid {name} representation in fold {fold}")
            if np.any(np.linalg.norm(matrix, axis=1) == 0):
                raise ValueError(f"Zero vector prevents cosine analysis: {name}, fold {fold}")
            features[fold, name] = matrix
    if features[1, "Fusion"].shape[1] != 128:
        raise ValueError("Expected 128-dimensional fusion representations")
    return samples, features


def neighbors(distances, k=NEIGHBORS):
    distance = distances.copy()
    np.fill_diagonal(distance, np.inf)
    return np.argsort(distance, axis=1, kind="stable")[:, :k]


def overlap(left, right):
    return float(np.mean([len(set(a) & set(b)) / len(a) for a, b in zip(left, right)]))


def local_target_difference(targets, neighbor_indices):
    return float(np.abs(targets[:, None] - targets[neighbor_indices]).mean())


def umap_fit(matrix, n_neighbors, seed, min_dist=MIN_DIST):
    return UMAP(n_neighbors=n_neighbors, min_dist=min_dist, metric="cosine",
                n_components=2, random_state=seed, n_jobs=1).fit_transform(matrix)


def style_embedding(ax, title):
    ax.set_title(title, fontsize=10.5, fontweight="bold", pad=5)
    ax.set_xlabel("Dimension 1", fontsize=8.5, labelpad=2)
    ax.set_ylabel("Dimension 2", fontsize=8.5, labelpad=2)
    ax.tick_params(labelsize=8, length=2, pad=2)
    ax.xaxis.set_major_locator(MaxNLocator(3))
    ax.yaxis.set_major_locator(MaxNLocator(3))
    ax.set_aspect("equal", adjustable="datalim")


def save(fig, name, audit_dir=None, axes=None, row_groups=None, column_groups=None):
    if audit_dir and axes is not None and len(axes) > 1:
        sys.path.insert(0, str(audit_dir))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        ids = [str(i) for i in range(len(axes))]
        qa_dir = OUTPUT / "qa"
        qa_dir.mkdir(exist_ok=True)
        require_matplotlib_panel_alignment(
            fig, axes=axes, panel_ids=ids, row_groups=row_groups,
            column_groups=column_groups, json_out=qa_dir / f"{name}.alignment.json",
            strict=True)
    fig.savefig(OUTPUT / f"{name}.pdf", facecolor="white")
    fig.savefig(OUTPUT / f"{name}.svg", facecolor="white")
    temporary_png = OUTPUT / f".{name}.tmp.png"
    try:
        fig.savefig(temporary_png, dpi=400, facecolor="white")
        temporary_png.replace(OUTPUT / f"{name}.png")
    finally:
        temporary_png.unlink(missing_ok=True)
    plt.close(fig)


def representation_figure(samples, embeddings, method, audit_dir):
    fig, grid = plt.subplots(2, 3, figsize=(7.2, 5.3))
    fig.subplots_adjust(left=0.08, right=0.97, top=0.87, bottom=0.10, wspace=0.37, hspace=0.45)
    fig.delaxes(grid[1, 2])
    axes = [grid[0, 0], grid[0, 1], grid[0, 2], grid[1, 0], grid[1, 1]]
    norm = Normalize(vmin=samples["target"].min(), vmax=samples["target"].max())
    draw_order = np.argsort(-samples["target"].to_numpy(), kind="stable")
    for i, (ax, name) in enumerate(zip(axes, FEATURES)):
        xy = embeddings[name]
        points = ax.scatter(xy[draw_order, 0], xy[draw_order, 1],
                            c=samples["target"].to_numpy()[draw_order], cmap=TARGET_CMAP, norm=norm,
                            s=25, edgecolors="white", linewidths=0.25)
        style_embedding(ax, f"{chr(97 + i)}   {name}  (d = {embeddings['dimensions'][name]})")
    cax = fig.add_axes([0.735, 0.27, 0.21, 0.023])
    fig.colorbar(points, cax=cax, orientation="horizontal", label="Observed Caco-2 log permeability")
    cax.tick_params(labelsize=8, length=2)
    fig.text(0.08, 0.975, f"{method} representations · Caco-2 random test",
             fontsize=13, fontweight="bold", va="top")
    fig.text(0.08, 0.925, "Fold 1 features · color shows observed permeability",
             fontsize=9, color="#52656a")
    save(fig, f"0{'1' if method == 'UMAP' else '2'}_{method.lower()}_modalities",
         audit_dir, axes, [["0", "1", "2"], ["3", "4"]], [["0", "3"], ["1", "4"]])


def fusion_error_figure(samples, xy, audit_dir):
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1))
    fig.subplots_adjust(left=0.075, right=0.96, top=0.77, bottom=0.23, wspace=0.48)
    signed_max = max(abs(samples["residual"].min()), abs(samples["residual"].max()))
    draw_order = np.argsort(samples["abs_error"].to_numpy(), kind="stable")
    specifications = [
        ("Observed", samples["target"], TARGET_CMAP, None),
        ("Signed residual", samples["residual"], "RdBu_r",
         TwoSlopeNorm(vmin=-signed_max, vcenter=0, vmax=signed_max)),
        ("Absolute error", samples["abs_error"], "YlOrRd", None),
    ]
    for i, (ax, (title, values, cmap, norm)) in enumerate(zip(axes, specifications)):
        dots = ax.scatter(xy[draw_order, 0], xy[draw_order, 1],
                          c=values.to_numpy()[draw_order], s=27, cmap=cmap, norm=norm,
                          edgecolors="white", linewidths=0.2)
        high = samples["high_error"].to_numpy()
        ax.scatter(xy[high, 0], xy[high, 1], s=62, facecolors="none",
                   edgecolors="#111111", linewidths=0.8)
        style_embedding(ax, f"{chr(97+i)}   {title}")
        bar = fig.colorbar(dots, ax=ax, fraction=0.045, pad=0.035)
        bar.ax.tick_params(labelsize=8, length=2, pad=2)
        bar.locator = MaxNLocator(nbins=4)
        bar.update_ticks()
    fig.text(0.075, 0.98, "Fusion UMAP · ensemble prediction errors", fontsize=12, fontweight="bold", va="top")
    fig.text(0.075, 0.88, "Black rings mark the 13 largest absolute errors", fontsize=9, color="#52656a")
    fig.text(0.075, 0.06, "Residual = predicted − observed. Coordinates use fold 1.",
             fontsize=8, color="#52656a")
    save(fig, "03_fusion_umap_errors", audit_dir, list(axes), [["0", "1", "2"]], None)


def modality_analysis(samples, features):
    rows = []
    for cohort, mask in (("all", np.ones(len(samples), dtype=bool)),
                         ("excluding_target_minus10", samples["target"].to_numpy() != -10)):
        targets = samples.loc[mask, "target"].to_numpy()
        pairwise_target = np.abs(targets[:, None] - targets[None, :])
        expected_random = pairwise_target[~np.eye(len(targets), dtype=bool)].mean()
        for fold in range(1, 6):
            for name in FEATURES:
                distances = pairwise_distances(features[fold, name][mask], metric="cosine")
                nearest = neighbors(distances)
                difference = local_target_difference(targets, nearest)
                rows.append({"cohort": cohort, "n": len(targets), "fold": fold, "representation": name,
                             "k": NEIGHBORS, "local_target_mae": difference,
                             "random_target_mae": expected_random,
                             "relative_reduction": 1 - difference / expected_random})
    return pd.DataFrame(rows)


def modality_figure(results, audit_dir):
    data = results[results["cohort"] == "all"]
    fig, ax = plt.subplots(figsize=(6.6, 3.5))
    fig.subplots_adjust(left=0.23, right=0.96, top=0.74, bottom=0.20)
    names = list(FEATURES)
    for i, name in enumerate(names):
        values = data.loc[data["representation"] == name, "local_target_mae"].to_numpy()
        y = len(names) - i
        ax.scatter(values, np.full(len(values), y), color="#a5b6cf", s=30, zorder=3)
        ax.scatter(values.mean(), y, color="#d16b35" if name == "Fusion" else "#455a9a",
                   edgecolors="white", linewidths=0.6, s=78, zorder=4)
    baseline = data["random_target_mae"].iloc[0]
    ax.axvline(baseline, ls="--", lw=1, color="#66757b")
    ax.set_yticks(range(len(names), 0, -1), names)
    ax.set_xlabel("Mean absolute target difference to 10 nearest neighbors")
    ax.set_ylim(0.4, len(names) + 0.6)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color="#e5ebeb", lw=0.7)
    ax.set_axisbelow(True)
    fig.text(0.075, 0.95, "Local permeability similarity across representations",
             fontsize=12, fontweight="bold", va="top")
    fig.text(0.075, 0.86, "Cosine neighbors in the original feature space · Caco-2 random test",
             fontsize=9, color="#52656a")
    fig.text(0.075, 0.055, "Small points: five folds   ·   Large points: fold mean   ·   Dashed line: random-pair mean",
             fontsize=8, color="#52656a")
    save(fig, "04_modality_neighbor_similarity", audit_dir)


def stability_analysis(samples, fusion, main_umap):
    original_dist = pairwise_distances(fusion, metric="cosine")
    original_neighbors = neighbors(original_dist)
    distances = original_dist[np.triu_indices(len(fusion), 1)]
    reference_neighbors = neighbors(pairwise_distances(main_umap))
    rows, projections = [], {}
    for n_neighbors in UMAP_NEIGHBORS:
        for min_dist in UMAP_MIN_DISTANCES:
            for seed in SEEDS:
                xy = (main_umap if (n_neighbors, min_dist, seed) == (15, 0.1, 42)
                      else umap_fit(fusion, n_neighbors, seed, min_dist))
                distances_2d = pairwise_distances(xy)
                local = neighbors(distances_2d)
                rows.append({
                    "n_neighbors": n_neighbors, "seed": seed, "min_dist": min_dist,
                    "trustworthiness_k10": trustworthiness(fusion, xy, n_neighbors=NEIGHBORS, metric="cosine"),
                    "original_neighbor_overlap_k10": overlap(original_neighbors, local),
                    "reference_neighbor_overlap_k10": overlap(reference_neighbors, local),
                    "distance_spearman": spearmanr(distances, distances_2d[np.triu_indices(len(fusion), 1)])[0],
                })
                projections[n_neighbors, min_dist, seed] = xy
    return pd.DataFrame(rows), projections


def stability_figure(samples, stats, projections, audit_dir):
    fig, grid = plt.subplots(2, 2, figsize=(7.2, 6.3))
    fig.subplots_adjust(left=0.085, right=0.87, top=0.86, bottom=0.12, wspace=0.30, hspace=0.65)
    axes = list(grid.flatten())
    norm = Normalize(vmin=samples["target"].min(), vmax=samples["target"].max())
    for i, (ax, n) in enumerate(zip(axes, UMAP_NEIGHBORS)):
        xy = projections[n, MIN_DIST, 42]
        summary = stats[(stats["n_neighbors"] == n) & (stats["min_dist"] == MIN_DIST)
                        & (stats["seed"] == 42)].iloc[0]
        draw_order = np.argsort(-samples["target"].to_numpy(), kind="stable")
        dots = ax.scatter(xy[draw_order, 0], xy[draw_order, 1],
                          c=samples["target"].to_numpy()[draw_order], cmap=TARGET_CMAP,
                          norm=norm, s=26, edgecolors="white", linewidths=0.25)
        style_embedding(ax, f"{chr(97+i)}   n_neighbors = {n}")
        ax.text(0.02, -0.30, f"Trustworthiness = {summary.trustworthiness_k10:.3f}   |   "
                f"kNN overlap = {summary.original_neighbor_overlap_k10:.3f}",
                transform=ax.transAxes, fontsize=7.5, color="#465a60")
    cax = fig.add_axes([0.90, 0.30, 0.018, 0.44])
    fig.colorbar(dots, cax=cax, label="Observed Caco-2 log permeability")
    cax.tick_params(labelsize=8, length=2)
    fig.text(0.085, 0.975, "Fusion UMAP parameter sensitivity", fontsize=13, fontweight="bold", va="top")
    fig.text(0.085, 0.915, "Fold 1 · seed = 42 · min_dist = 0.1 · original-space cosine distances",
             fontsize=9, color="#52656a")
    save(fig, "05_umap_parameter_stability", audit_dir, axes,
         [["0", "1"], ["2", "3"]], [["0", "2"], ["1", "3"]])


def stability_summary_figure(stats, audit_dir):
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.7))
    fig.subplots_adjust(left=0.09, right=0.97, top=0.70, bottom=0.23, wspace=0.32)
    colors = {0.1: "#514ba2", 0.5: "#cc692e"}
    positions = np.arange(len(UMAP_NEIGHBORS))
    measures = [("trustworthiness_k10", "Trustworthiness", "a"),
                ("original_neighbor_overlap_k10", "Original-neighbor overlap", "b")]
    for ax, (column, ylabel, panel) in zip(axes, measures):
        for distance in UMAP_MIN_DISTANCES:
            group = stats[stats["min_dist"] == distance]
            means = group.groupby("n_neighbors")[column].mean().reindex(UMAP_NEIGHBORS)
            ax.plot(positions, means, color=colors[distance], lw=1.3, marker="o", markersize=3.8)
            for position, n in zip(positions, UMAP_NEIGHBORS):
                vals = group[group["n_neighbors"] == n].sort_values("seed")[column].to_numpy()
                ax.scatter(position + np.array([-0.075, 0, 0.075]), vals, color=colors[distance],
                           s=12, alpha=0.55, zorder=3)
        ax.set_xticks(positions, [str(n) for n in UMAP_NEIGHBORS])
        ax.set_xlabel("UMAP n_neighbors")
        ax.set_ylabel(ylabel)
        ax.set_title(panel, loc="left", fontweight="bold", fontsize=10)
        ax.grid(axis="y", color="#e5ebeb", lw=0.7)
        ax.set_axisbelow(True)
    handles = [Line2D([], [], color=color, marker="o", lw=1.2, markersize=4,
                      label=f"min_dist = {distance}") for distance, color in colors.items()]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 0.84),
               ncol=2, frameon=False, fontsize=9)
    fig.text(0.09, 0.96, "UMAP stability across parameters and seeds",
             fontsize=12, fontweight="bold", va="top")
    fig.text(0.09, 0.065, "Small dots: three seeds   ·   Lines: seed mean   ·   k = 10",
             fontsize=8, color="#52656a")
    save(fig, "06_umap_stability_summary", audit_dir, list(axes), [["0", "1"]], None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    OUTPUT.mkdir(parents=True, exist_ok=True)
    samples, features = load_data()
    all_coordinates = samples[["input_row", "ID", "SMILES", "target", "prediction",
                               "residual", "abs_error", "error_rank", "high_error"]].copy()
    embeddings = {"UMAP": {}, "t-SNE": {}}
    embedding_quality = []
    dimensions = {name: features[DISPLAY_FOLD, name].shape[1] for name in FEATURES}
    for method in embeddings:
        embeddings[method]["dimensions"] = dimensions
        for name in FEATURES:
            matrix = features[DISPLAY_FOLD, name]
            if method == "UMAP":
                xy = umap_fit(matrix, 15, 42)
            else:
                xy = TSNE(n_components=2, perplexity=TSNE_PERPLEXITY, metric="cosine",
                          init="random", learning_rate=200, n_iter=1000, random_state=42).fit_transform(matrix)
            embeddings[method][name] = xy
            original_neighbors = neighbors(pairwise_distances(matrix, metric="cosine"))
            projected_neighbors = neighbors(pairwise_distances(xy))
            embedding_quality.append({
                "method": method, "representation": name, "fold": DISPLAY_FOLD,
                "trustworthiness_k10": trustworthiness(matrix, xy, n_neighbors=NEIGHBORS, metric="cosine"),
                "original_neighbor_overlap_k10": overlap(original_neighbors, projected_neighbors),
            })
            all_coordinates[f"{method}_{name}_1"] = xy[:, 0]
            all_coordinates[f"{method}_{name}_2"] = xy[:, 1]
        representation_figure(samples, embeddings[method], method, args.audit_dir)
        print(f"Completed {method} for five representations", flush=True)

    fusion_error_figure(samples, embeddings["UMAP"]["Fusion"], args.audit_dir)
    modality = modality_analysis(samples, features)
    modality.to_csv(OUTPUT / "modality_neighbor_metrics.csv", index=False, encoding="utf-8-sig")
    modality_figure(modality, args.audit_dir)
    stats, projections = stability_analysis(samples, features[DISPLAY_FOLD, "Fusion"], embeddings["UMAP"]["Fusion"])
    stats.to_csv(OUTPUT / "umap_stability_metrics.csv", index=False, encoding="utf-8-sig")
    stability_figure(samples, stats, projections, args.audit_dir)
    stability_summary_figure(stats, args.audit_dir)
    pd.DataFrame(embedding_quality).to_csv(OUTPUT / "embedding_quality_metrics.csv",
                                           index=False, encoding="utf-8-sig")
    all_coordinates.to_csv(OUTPUT / "test_samples_and_embeddings.csv", index=False, encoding="utf-8-sig")
    all_coordinates.sort_values("error_rank").to_csv(OUTPUT / "test_samples_by_error.csv",
                                                     index=False, encoding="utf-8-sig")
    print(f"Wrote six figures and five data tables to {OUTPUT}", flush=True)


if __name__ == "__main__":
    main()
