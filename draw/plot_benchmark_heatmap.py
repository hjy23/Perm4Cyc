"""Plot R² and RMSE on the five-model common test sets.

Run from the project directory with:
    python draw/plot_benchmark_heatmap.py

Input metrics were recalculated from matched test predictions. Edit MODELS,
ASSAYS, CMAP, or the figure settings below to change the appearance.
"""

from pathlib import Path
import argparse
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
import numpy as np
import pandas as pd


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent
INPUT = (PROJECT / "results/comparison/paper_analysis/reference_figures_20261130"
         / "benchmark_metrics.csv")
ASSAYS = [("PAMPA", "PAMPA"), ("Caco2", "Caco-2")]
MODELS = ["This work", "MCPerm", "CycPeptMP", "HELM-BERT", "PeptideCLM2"]
MODEL_LABELS = {"This work": "Perm4Cyc"}
SPLITS = ["random", "scaffold"]
METRICS = [("R2", "R² ↑"), ("RMSE", "RMSE ↓")]
CMAP = "coolwarm"

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 8,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    data = pd.read_csv(INPUT)
    data = data[data.assay.isin([name for name, _ in ASSAYS])]
    data = data[data.model.isin(MODELS) & data.split.isin(SPLITS)].copy()
    expected_rows = len(ASSAYS) * len(MODELS) * len(SPLITS)
    if len(data) != expected_rows or data.duplicated(["assay", "model", "split"]).any():
        raise ValueError("Missing or duplicate assay/model/split metric rows")
    if not np.isfinite(data[["R2", "RMSE"]].to_numpy()).all():
        raise ValueError("R² and RMSE must be finite")
    if (data.groupby(["assay", "split"])["n"].nunique() != 1).any():
        raise ValueError("Models have inconsistent common-cohort sizes")

    # The scale for each metric is shared between assays. Red indicates
    # higher numerical values in both metrics, following the reference style.
    norms = {key: Normalize(vmin=data[key].min(), vmax=data[key].max()) for key, _ in METRICS}
    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.6))
    fig.subplots_adjust(left=0.185, right=0.95, top=0.92, bottom=0.13,
                        wspace=0.31, hspace=0.40)
    cmap = plt.get_cmap(CMAP)
    for row, (assay, display_name) in enumerate(ASSAYS):
        subset = data[data.assay == assay]
        sample_counts = subset.groupby("split")["n"].first()
        for col, (metric, label) in enumerate(METRICS):
            ax = axes[row, col]
            values = subset.pivot(index="model", columns="split", values=metric).reindex(
                index=MODELS, columns=SPLITS)
            cells = ax.pcolormesh(np.arange(3), np.arange(6), values.to_numpy(),
                                  cmap=cmap, norm=norms[metric], edgecolors="white", linewidth=1)
            ax.invert_yaxis()
            ax.set_title(f"{display_name} · {label}", fontsize=10, fontweight="bold", pad=8)
            ax.set_xticks([0.5, 1.5], [f"Random\nn = {sample_counts['random']}",
                                      f"Scaffold\nn = {sample_counts['scaffold']}"])
            ax.set_yticks(np.arange(5) + 0.5)
            ax.set_yticklabels([MODEL_LABELS.get(model, model) for model in MODELS] if col == 0 else [])
            ax.tick_params(length=0, pad=5)
            for spine in ax.spines.values():
                spine.set_visible(False)
            for model_index in range(len(MODELS)):
                for split_index in range(len(SPLITS)):
                    value = values.iloc[model_index, split_index]
                    rgba = cmap(norms[metric](value))
                    luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                    best = values.iloc[:, split_index].max() if metric == "R2" else values.iloc[:, split_index].min()
                    ax.text(split_index + 0.5, model_index + 0.5, f"{value:.3f}",
                            ha="center", va="center",
                            color="white" if luminance < 0.52 else "#202e32",
                            fontweight="bold" if value == best else "normal", fontsize=8.5)
            bar = fig.colorbar(cells, ax=ax, fraction=0.045, pad=0.035)
            bar.ax.tick_params(labelsize=7, length=2, width=0.6)
            bar.outline.set_visible(False)
            bar.locator = matplotlib.ticker.MaxNLocator(nbins=4)
            bar.update_ticks()

    fig.text(0.185, 0.035,
             "Each column uses the same test molecules across all five models. Bold marks the best value.",
             fontsize=7, color="#4b5d60")
    if args.audit_dir:
        sys.path.insert(0, str(args.audit_dir))
        from audit_panel_alignment import require_matplotlib_panel_alignment
        require_matplotlib_panel_alignment(
            fig, axes=axes.flatten(), panel_ids=["a", "b", "c", "d"],
            row_groups=[["a", "b"], ["c", "d"]],
            column_groups=[["a", "c"], ["b", "d"]], strict=True,
        )
    fig.savefig(OUTPUT / "benchmark_r2_rmse_heatmap.pdf", facecolor="white")
    fig.savefig(OUTPUT / "benchmark_r2_rmse_heatmap.svg", facecolor="white")
    fig.savefig(OUTPUT / "benchmark_r2_rmse_heatmap.png", dpi=600, facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
