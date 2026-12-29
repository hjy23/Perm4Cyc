"""Plot the benchmark values in the first two tables of the manuscript.

Run: python plot_split_comparison.py
Dependencies: matplotlib, numpy, python-docx
"""
from pathlib import Path
import csv

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from docx import Document
from matplotlib.patches import Patch


HERE = Path(__file__).resolve().parent
MANUSCRIPT = HERE.parents[2] / "Perm4Cyc" / "Perm4Cyc_manuscript_0.docx"
OUTPUT = HERE / "split_comparison"
METHODS = ["Perm4Cyc", "HELM-BERT", "PeptideCLM-2", "MCPerm", "CycPeptMP"]
COLORS = ["#286090", "#E69F00", "#009E73", "#CC6677", "#8064A2"]
ASSAYS = ["PAMPA", "Caco-2"]
SPLITS = ["Random", "Scaffold"]
METRICS = ["MAE", "RMSE", "R²", "Pearson r"]

mpl.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 13,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
    "axes.spines.top": False,
    "axes.spines.right": False,
})


def read_data():
    tables = Document(MANUSCRIPT).tables[:2]
    values = {}
    for split, table in zip(SPLITS, tables):
        for row in table.rows[1:]:
            assay, row_split, method, *metrics = [cell.text.strip() for cell in row.cells]
            if row_split != split or assay not in ASSAYS or method not in METHODS or len(metrics) != 4:
                raise ValueError(f"Unexpected table row: {assay}, {row_split}, {method}, {metrics}")
            key = (split, assay, method)
            if key in values:
                raise ValueError(f"Duplicate table row: {key}")
            values[key] = [float(value) for value in metrics]
    expected = {(split, assay, method) for split in SPLITS for assay in ASSAYS for method in METHODS}
    if values.keys() != expected:
        raise ValueError(f"Missing or unexpected rows: {values.keys() ^ expected}")
    return values


def create_figure(values):
    fig, axes = plt.subplots(2, 4, figsize=(12, 5.8), sharey="col")
    fig.subplots_adjust(left=0.085, right=0.99, top=0.91, bottom=0.15, wspace=0.38, hspace=0.28)
    width = 0.14
    x = np.arange(len(ASSAYS))
    limits = [(0, 0.75), (0, 0.9), (-0.6, 1.0), (-0.4, 1.0)]
    for row, split in enumerate(SPLITS):
        for col, metric in enumerate(METRICS):
            ax = axes[row, col]
            for i, (method, color) in enumerate(zip(METHODS, COLORS)):
                heights = [values[(split, assay, method)][col] for assay in ASSAYS]
                ax.bar(x + (i - 2) * width, heights, width=width * 0.94, color=color)
            ax.axhline(0, color="#555555", linewidth=0.8)
            ax.set_ylim(*limits[col])
            ax.set_xticks(x, ASSAYS)
            ax.tick_params(axis="x", labelsize=13, length=0, pad=5)
            ax.tick_params(axis="y", labelsize=11, length=3)
            ax.spines["left"].set_color("#888888")
            ax.spines["bottom"].set_visible(False)
            if row == 0:
                ax.set_title(f"{metric} {'↓' if col < 2 else '↑'}", fontsize=16, fontweight="bold", pad=10)
    fig.legend(handles=[Patch(facecolor=c, label=m) for m, c in zip(METHODS, COLORS)],
               loc="lower center", bbox_to_anchor=(0.53, 0.01), ncol=5,
               frameon=False, fontsize=12, handlelength=1.1, columnspacing=1.3)
    return fig


def main():
    values = read_data()
    OUTPUT.mkdir(exist_ok=True)
    with (OUTPUT / "split_comparison_data.csv").open("w", encoding="utf-8-sig", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(["Split", "Assay", "Method", *METRICS])
        for split in SPLITS:
            for assay in ASSAYS:
                for method in METHODS:
                    writer.writerow([split, assay, method, *values[(split, assay, method)]])
    fig = create_figure(values)
    fig.savefig(OUTPUT / "split_comparison.png", dpi=300, facecolor="white")
    fig.savefig(OUTPUT / "split_comparison.pdf", facecolor="white")
    fig.savefig(OUTPUT / "split_comparison.svg", facecolor="white")
    plt.close(fig)


if __name__ == "__main__":
    main()
