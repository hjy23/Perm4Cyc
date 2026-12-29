"""Plot saved PAMPA and Caco-2 train/test predictions.

Run from any directory:
    python draw/plot_train_test_parity.py

Edit RUNS, COLORS, and the plot settings below to adjust the figure.
The plotted training predictions are five-fold ensemble predictions on the
training pool. The test predictions are from the independent test set.
"""

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde


PROJECT = Path(__file__).resolve().parents[1]
OUTPUT = Path(__file__).resolve().parent / "parity"
RUNS = {
    ("PAMPA", "random"): "PAMPA_20261021_081829_regression_0.879",
    ("Caco-2", "random"): "Caco2_20261009_032157_regression_0.833",
    ("PAMPA", "scaffold"): "PAMPA_scaffold_20261014_012145_regression_0.780",
    ("Caco-2", "scaffold"): "Caco2_scaffold_20261012_093608_regression_0.833",
}
COLORS = {"Train": "#3977A8", "Test": "#D95F32"}
HISTOGRAM_BINS = 30

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 10,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.labelcolor": "black",
    "ytick.labelcolor": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.linewidth": 0.7,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def load_predictions(path, prediction_column, assay, split):
    data = pd.read_csv(path, usecols=["SMILES", "target", prediction_column])
    data = data.rename(columns={prediction_column: "prediction"})
    data["target"] = pd.to_numeric(data["target"], errors="coerce")
    data["prediction"] = pd.to_numeric(data["prediction"], errors="coerce")
    valid = np.isfinite(data["target"]) & np.isfinite(data["prediction"])
    missing = int((~valid).sum())
    print(f"{assay} {split}: {valid.sum()} plotted, {missing} missing or non-finite")
    data = data.loc[valid].copy()
    if data.empty:
        raise ValueError(f"No finite target/prediction pairs in {path}")
    return data


def metrics(data):
    observed = data["target"].to_numpy()
    predicted = data["prediction"].to_numpy()
    residual = predicted - observed
    squared_deviations = np.sum((observed - observed.mean()) ** 2)
    r2 = 1 - np.sum(residual ** 2) / squared_deviations if squared_deviations else np.nan
    return {
        "n": len(data),
        "R2": r2,
        "RMSE": np.sqrt(np.mean(residual ** 2)),
        "MAE": np.mean(np.abs(residual)),
        "Pearson": np.corrcoef(observed, predicted)[0, 1]
        if len(data) > 1 and np.std(observed) > 0 and np.std(predicted) > 0 else np.nan,
    }


def main():
    OUTPUT.mkdir(exist_ok=True)
    summaries = []

    fig = plt.figure(figsize=(12, 12))
    for i, ((assay, partition), run) in enumerate(RUNS.items()):
        directory = PROJECT / "results" / "comparison" / run / "results"
        train = load_predictions(directory / "train_prediction.csv", "prediction", assay, "Train")
        test = load_predictions(directory / "ensemble_test_predictions.csv", "ensemble_prediction", assay, "Test")
        overlap = set(train["SMILES"]) & set(test["SMILES"])
        if overlap:
            print(f"Warning: {assay} has {len(overlap)} SMILES in both sets")

        left, bottom = 6 * (i % 2), 6 * (1 - i // 2)
        ax = fig.add_axes([(left + 0.81) / 12, (bottom + 0.71) / 12, 0.365, 0.365])
        combined = np.concatenate([train["target"], train["prediction"], test["target"], test["prediction"]])
        low = np.floor(combined.min() - 0.15)
        high = np.ceil(combined.max() + 0.15)
        ax.plot([low, high], [low, high], "--", color="#777777", lw=0.9, zorder=1)
        ax.scatter(train["target"], train["prediction"], s=18, marker="o", alpha=0.32,
                   color=COLORS["Train"], linewidths=0, zorder=2)
        ax.scatter(test["target"], test["prediction"], s=56, marker="*", alpha=0.88,
                   color=COLORS["Test"], edgecolors="white", linewidths=0.4,
                   zorder=3)
        ax.set_xlim(low, high)
        ax.set_ylim(low, high)
        ax.set_aspect("equal", adjustable="box")
        ax.set_xlabel("Observed log permeability", fontsize=16, labelpad=2)
        ax.set_ylabel("Predicted log permeability", fontsize=16, labelpad=2)
        title = f"{assay} ({partition})"
        top = ax.inset_axes([0, 1.01, 1, 0.12], sharex=ax)
        right = ax.inset_axes([1.01, 0, 0.12, 1], sharey=ax)
        top.set_title(title, fontsize=18, fontweight="bold", pad=2)
        bins = np.linspace(low, high, 41)
        grid = np.linspace(low, high, 512)
        top.set_axis_off()
        right.set_axis_off()
        for split, data in (("Train", train), ("Test", test)):
            color = COLORS[split]
            for column in ("target", "prediction"):
                values = data[column].to_numpy()
                marginal, orientation = (top, "vertical") if column == "target" else (right, "horizontal")
                marginal.hist(values, bins=bins, density=True, orientation=orientation,
                              facecolor=matplotlib.colors.to_rgba(color, 0.11),
                              edgecolor=matplotlib.colors.to_rgba(color, 0.65), linewidth=0.45)
                if len(values) < 2 or np.ptp(values) == 0:
                    continue
                density = gaussian_kde(values)(grid)
                if column == "target":
                    top.fill_between(grid, density, color=color, alpha=0.24, lw=0)
                    top.plot(grid, density, color=color, lw=1.5)
                else:
                    right.fill_betweenx(grid, density, color=color, alpha=0.24, lw=0)
                    right.plot(density, grid, color=color, lw=1.5)
        peak = max(top.get_ylim()[1], right.get_xlim()[1])
        top.set_ylim(0, peak)
        right.set_xlim(0, peak)
        ax.tick_params(direction="out", length=3, width=0.7, colors="black", labelsize=14)

        handles = [
            Line2D([], [], linestyle="", marker="o", markersize=7, color=COLORS["Train"],
                   label=f"Train (n = {len(train):,})"),
            Line2D([], [], linestyle="", marker="*", markersize=9, color=COLORS["Test"],
                   label=f"Test (n = {len(test):,})"),
            Line2D([], [], linestyle="--", color="#777777", lw=0.9, label="Identity"),
        ]
        ax.legend(handles=handles, loc="upper left", frameon=False,
                  fontsize=13, handlelength=1.5, handletextpad=0.5)

        for split, data in (("Train", train), ("Test", test)):
            result = metrics(data)
            summaries.append({"assay": assay, "partition": partition, "split": split, **result})
            print(f"{assay} {partition} {split}: {result}")

        # Both histograms show probability density, so their areas each sum to 1.
        residuals = {
            "Train": (train["prediction"] - train["target"]).to_numpy(),
            "Test": (test["prediction"] - test["target"]).to_numpy(),
        }
        all_residuals = np.concatenate(list(residuals.values()))
        bins = np.histogram_bin_edges(all_residuals, bins=HISTOGRAM_BINS)
        grid = np.linspace(bins[0], bins[-1], 400)
        inset = ax.inset_axes([0.52, 0.103, 0.46, 0.23])
        inset.set_facecolor("none")
        for split in ("Train", "Test"):
            values = residuals[split]
            inset.hist(values, bins=bins, density=True,
                       facecolor=matplotlib.colors.to_rgba(COLORS[split], 0.22),
                       edgecolor=COLORS[split], linewidth=0.45)
            if len(values) > 1 and np.ptp(values) > 0:
                inset.plot(grid, gaussian_kde(values)(grid), color=COLORS[split], lw=1.3)
        inset.axvline(0, color="#777777", lw=0.5, ls="--")
        inset.set_xlabel("Residual (predicted − observed)", fontsize=10, labelpad=1)
        inset.text(0.96, 0.96, "Density", transform=inset.transAxes,
                   fontsize=10, va="top", ha="right")
        inset.tick_params(labelsize=10, length=2, width=0.5, pad=1)
        inset.locator_params(axis="x", nbins=4)
        inset.locator_params(axis="y", nbins=3)
        for spine in inset.spines.values():
            spine.set_visible(True)
            spine.set_linewidth(0.5)

        suffix = "_scaffold" if partition == "scaffold" else ""
        for extension in ("pdf", "svg", "png"):
            fig.savefig(OUTPUT / f"train_test_parity_{assay.lower()}{suffix}.{extension}",
                        dpi=600, transparent=True, bbox_inches=Bbox.from_bounds(left, bottom, 6, 6))

    for extension in ("pdf", "svg", "png"):
        fig.savefig(OUTPUT / f"train_test_parity_combined.{extension}", dpi=600, transparent=True)
    plt.close(fig)
    pd.DataFrame(summaries).to_csv(OUTPUT / "train_test_parity_metrics.csv", index=False)


if __name__ == "__main__":
    main()
