"""Plot all ablation configurations in Table 3 of the manuscript."""

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from docx import Document


HERE = Path(__file__).resolve().parent
OUTPUT = HERE / "modality_ablation"
MANUSCRIPT = HERE.parents[2] / "Perm4Cyc" / "Perm4Cyc_manuscript_0.docx"
CONFIGURATIONS = [
    "Perm4Cyc", "w/o SMILES", "w/o 2D graph", "w/o 3D branch", "w/o HELM",
    "w/o all contrastive learning", "w/o cross-modal alignment",
    "w/o intra-modal permeability guidance", "Threshold-based intra-modal objective",
]
LABELS = [
    "Perm4Cyc", "w/o\nSMILES", "w/o\n2D graph", "w/o\n3D branch", "w/o\nHELM",
    "w/o all\ncontrastive\nlearning", "w/o cross-modal\nalignment",
    "w/o intra-modal\npermeability\nguidance", "Threshold-based\nintra-modal\nobjective",
]
METRICS = ["MAE ↓", "RMSE ↓", "R² ↑", "Pearson r ↑"]
STYLES = {
    "MAE ↓": ("#397ca5", "o"),
    "RMSE ↓": ("#d17a37", "s"),
    "R² ↑": ("#7861a0", "D"),
    "Pearson r ↑": ("#25877b", "^"),
}

plt.rcParams.update({
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "DejaVu Sans"],
    "font.size": 14,
    "font.weight": "bold",
    "axes.labelweight": "bold",
    "text.color": "black",
    "axes.labelcolor": "black",
    "xtick.color": "black",
    "ytick.color": "black",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "pdf.fonttype": 42,
    "svg.fonttype": "none",
})


def main():
    table = Document(MANUSCRIPT).tables[2]
    rows = [[cell.text.strip() for cell in row.cells] for row in table.rows[1:]]
    if [row[1] for row in rows] != CONFIGURATIONS:
        raise ValueError("Table 3 configurations do not match the expected order")
    values = np.asarray([[float(value) for value in row[2:]] for row in rows])
    if values.shape != (len(CONFIGURATIONS), len(METRICS)) or not np.isfinite(values).all():
        raise ValueError("Table 3 must contain four finite metrics per configuration")
    OUTPUT.mkdir(exist_ok=True)
    fig, ax = plt.subplots(figsize=(18, 5.5))
    fig.subplots_adjust(left=0.07, right=0.99, top=0.89, bottom=0.27)
    positions = np.arange(len(CONFIGURATIONS))
    ax.axvspan(0.5, 4.5, color="#d8e4eb", alpha=0.35, zorder=0)
    ax.axvspan(4.5, len(CONFIGURATIONS) - 0.70, color="#d8ece3", alpha=0.35, zorder=0)
    for boundary in (0.5, 4.5):
        ax.axvline(boundary, color="#93999a", linestyle="--", linewidth=1, zorder=1)
    for index, metric in enumerate(METRICS):
        color, marker = STYLES[metric]
        ax.plot(positions, values[:, index], color=color, marker=marker, linewidth=1.8,
                markersize=10, markeredgecolor="white", markeredgewidth=0.7, label=metric)
    ax.set_xticks(positions, LABELS)
    ax.set_xlim(-0.30, len(CONFIGURATIONS) - 0.70)
    ax.set_ylim(0.20, 0.95)
    ax.set_yticks(np.arange(0.2, 1.0, 0.1))
    ax.set_ylabel("Metric value")
    ax.set_xlabel("Model configuration", labelpad=8)
    ax.tick_params(axis="both", length=0, pad=7)
    ax.spines["left"].set_color("#a9b7b8")
    ax.spines["bottom"].set_color("#a9b7b8")
    ax.legend(loc="lower left", bbox_to_anchor=(0, 1.02), ncol=4, frameon=False,
              handlelength=2, columnspacing=1.7, borderaxespad=0,
              prop={"size": 14, "weight": "bold"})
    fig.savefig(OUTPUT / "modality_ablation_lines.pdf", transparent=True, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUTPUT / "modality_ablation_lines.svg", transparent=True, bbox_inches="tight", pad_inches=0.03)
    fig.savefig(OUTPUT / "modality_ablation_lines.png", dpi=600, transparent=True, bbox_inches="tight", pad_inches=0.03)
    plt.close(fig)


if __name__ == "__main__":
    main()
