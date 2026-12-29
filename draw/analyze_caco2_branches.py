"""Analyze Caco-2 test representations and a descriptor surrogate of MCPerm.

The Shapley estimates explain the surrogate, using training rows as background.
Run from any directory with Python, numpy, pandas, scipy, scikit-learn and matplotlib.
"""
import argparse
import gzip
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.spatial.distance import pdist
from scipy.stats import spearmanr
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results/comparison/Caco2_20261009_032157_regression_0.833/results"
FEATURES = ["MolWt", "TPSA", "MolLogP", "NumHDonors", "NumHAcceptors",
            "NumRotatableBonds", "NumAromaticRings", "Monomer_Length_in_Main_Chain"]
LABELS = ["Molecular weight", "TPSA", "MolLogP", "H-bond donors", "H-bond acceptors",
          "Rotatable bonds", "Aromatic rings", "Main-chain monomers"]
BRANCHES = ["clm_feat", "graph_2d", "graph_3d", "helm_feat"]
BRANCH_LABELS = ["SMILES", "2D graph", "3D graph", "HELM"]

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 13,
                     "axes.titlesize": 15, "axes.labelsize": 13,
                     "xtick.labelsize": 12, "ytick.labelsize": 12,
                     "axes.titlepad": 4, "axes.labelpad": 3,
                     "figure.constrained_layout.w_pad": .02,
                     "figure.constrained_layout.h_pad": .02,
                     "savefig.pad_inches": .025,
                     "axes.spines.top": False, "axes.spines.right": False,
                     "pdf.fonttype": 42, "svg.fonttype": "none"})


def save(fig, output, name):
    fig.savefig(output / (name + ".png"), dpi=250, bbox_inches="tight")
    fig.savefig(output / (name + ".pdf"), bbox_inches="tight")
    plt.close(fig)


def load_data(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle]
    frame = pd.DataFrame(rows)
    if frame.empty or frame.duplicated(["input_row", "fold"]).any():
        raise ValueError("Empty file or duplicate input_row/fold")
    if set(frame.target_column) != {"Caco2"}:
        raise ValueError("Expected Caco2 records")
    if not frame.cache_status.eq("ok").all():
        raise ValueError("Input contains missing cached representations")
    counts = frame.groupby("input_row").fold.agg(lambda x: tuple(sorted(x)))
    if not counts.map(lambda x: x == (1, 2, 3, 4, 5)).all():
        raise ValueError("Every sample must have folds 1–5")
    if (frame.groupby("input_row").SMILES.nunique() != 1).any():
        raise ValueError("SMILES differs across folds")
    for branch in BRANCHES:
        lengths = frame[branch].map(len)
        if lengths.nunique() != 1 or not np.isfinite(np.asarray(frame[branch].tolist())).all():
            raise ValueError(f"Invalid representation: {branch}")
    sample = frame.groupby("input_row", sort=True).agg(
        SMILES=("SMILES", "first"), prediction=("prediction", "mean"),
        target=("target", "first")).reset_index()
    source = pd.read_csv(ROOT / "data/CycPeptMPDB_Peptide_Assay_Caco2_processed_test.csv")
    if source.SMILES.duplicated().any():
        raise ValueError("SMILES is not unique in test descriptors")
    sample = sample.merge(source[["ID", "SMILES", *FEATURES]], on="SMILES",
                          how="left", validate="many_to_one", indicator=True)
    if not sample._merge.eq("both").all():
        raise ValueError("Could not match all test SMILES to descriptors")
    reference = pd.read_csv(RESULTS / "ensemble_test_predictions.csv")
    reference = reference[["SMILES", "ensemble_prediction"]]
    if reference.SMILES.duplicated().any():
        raise ValueError("Duplicate SMILES in reference predictions")
    sample = sample.merge(reference, on="SMILES", how="left", validate="one_to_one")
    if sample.ensemble_prediction.isna().any() or not np.allclose(
            sample.prediction, sample.ensemble_prediction, atol=1e-5, rtol=0):
        raise ValueError("Branch predictions do not match the chosen reference run")
    train = pd.read_csv(RESULTS / "train_prediction.csv")
    train = train.loc[train.cache_status.eq("ok")].copy()
    if set(train.SMILES) & set(sample.SMILES):
        raise ValueError("Train/test SMILES overlap")
    for data in (train, sample):
        data[FEATURES] = data[FEATURES].apply(pd.to_numeric, errors="coerce")
        if not np.isfinite(data[FEATURES].to_numpy()).all():
            raise ValueError("Missing or non-finite selected descriptors")
    return frame, sample, train


def permutation_shap(model, test, background, paths, rng):
    # Each random path starts from one observed training row. Telescoping
    # guarantees that its contributions add to prediction minus baseline.
    n, d = test.shape
    values = np.zeros((n, d))
    baseline = np.zeros(n)
    for _ in range(paths):
        state = background[rng.integers(len(background), size=n)].copy()
        previous = model.predict(state)
        baseline += previous / paths
        for feature in rng.permutation(d):
            state[:, feature] = test[:, feature]
            current = model.predict(state)
            values[:, feature] += (current - previous) / paths
            previous = current
    if not np.allclose(baseline + values.sum(axis=1), model.predict(test), atol=1e-8):
        raise RuntimeError("Shapley additivity check failed")
    return values, baseline


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--branches", type=Path, default=RESULTS / "caco2_random_test_branches.jsonl.gz")
    parser.add_argument("--output", type=Path, default=ROOT / "draw/caco2_interpretability")
    parser.add_argument("--paths", type=int, default=512, help="Monte Carlo permutation paths")
    args = parser.parse_args()
    if args.paths < 1:
        parser.error("--paths must be positive")
    args.output.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    branches, test, train = load_data(args.branches)
    x_train, x_test = train[FEATURES].to_numpy(), test[FEATURES].to_numpy()
    model = HistGradientBoostingRegressor(max_iter=200, max_leaf_nodes=15,
                                          l2_regularization=1, random_state=42)
    model.fit(x_train, pd.to_numeric(train.prediction))
    proxy = model.predict(x_test)
    fidelity = {"train_rows": len(train), "test_rows": len(test),
                "r2": r2_score(test.prediction, proxy),
                "mae": mean_absolute_error(test.prediction, proxy),
                "paths": args.paths, "seed": 42}
    shap, baseline = permutation_shap(model, x_test, x_train, args.paths, rng)
    print("Surrogate fidelity on test:", fidelity, flush=True)
    with (args.output / "analysis_metrics.json").open("w", encoding="utf-8") as f:
        json.dump(fidelity, f, indent=2)
    result = test[["input_row", "ID", "SMILES", "target", "prediction", *FEATURES]].copy()
    result["surrogate_prediction"] = proxy
    result["shap_background_prediction"] = baseline
    for i, name in enumerate(FEATURES):
        result["shap_" + name] = shap[:, i]
    result.to_csv(args.output / "surrogate_test_values.csv", index=False, encoding="utf-8-sig")

    fig, ax = plt.subplots(figsize=(4.8, 4.3), constrained_layout=True)
    ax.scatter(test.prediction, proxy, s=38, alpha=.7, color="#27647a")
    limits = [min(test.prediction.min(), proxy.min()), max(test.prediction.max(), proxy.max())]
    ax.plot(limits, limits, "--", color="#888888", lw=1)
    ax.set(xlabel="Perm4Cyc ensemble prediction", ylabel="Descriptor surrogate prediction",
           title=f"Surrogate fidelity (n={len(test)})\nR²={fidelity['r2']:.3f}   MAE={fidelity['mae']:.3f}")
    save(fig, args.output, "01_surrogate_fidelity")

    correlation = train[FEATURES].corr(method="spearman")
    correlation.to_csv(args.output / "training_feature_spearman.csv")
    fig, ax = plt.subplots(figsize=(6.1, 5.2), constrained_layout=True)
    im = ax.imshow(correlation, cmap="RdBu_r", vmin=-1, vmax=1)
    matrix_labels = ["MW", "TPSA", "MolLogP", "HBD", "HBA", "Rotatable bonds",
                     "Aromatic rings", "Backbone monomers"]
    ax.set_xticks(range(len(FEATURES)), matrix_labels, rotation=45, ha="right",
                  rotation_mode="anchor")
    ax.set_yticks(range(len(FEATURES)), matrix_labels)
    ax.set_title(f"Training descriptor correlation   n={len(train)}")
    fig.colorbar(im, ax=ax, label="Spearman correlation", fraction=.045, pad=.03)
    save(fig, args.output, "02_descriptor_correlation")

    order = np.argsort(np.mean(np.abs(shap), axis=0))
    fig, ax = plt.subplots(figsize=(6.2, 4.5), constrained_layout=True)
    for y, j in enumerate(order):
        v = x_test[:, j]
        norm = (v - v.min()) / (v.max() - v.min()) if v.max() > v.min() else np.zeros_like(v)
        ax.scatter(shap[:, j], y + rng.uniform(-.22, .22, len(v)), c=norm,
                   cmap="coolwarm", vmin=0, vmax=1, s=28, alpha=.75, edgecolors="none")
    ax.axvline(0, color="#888888", lw=.8)
    ax.set_yticks(range(len(order)), [LABELS[j] for j in order])
    ax.set(xlabel="Surrogate SHAP value (log permeability)", title=f"Descriptor surrogate SHAP   n={len(test)}")
    color = plt.cm.ScalarMappable(cmap="coolwarm", norm=plt.Normalize(0, 1))
    fig.colorbar(color, ax=ax, ticks=[0, 1], label="Feature value (low → high)", fraction=.045, pad=.03)
    save(fig, args.output, "03_surrogate_shap_beeswarm")

    importance = np.mean(np.abs(shap), axis=0)
    pd.DataFrame({"feature": FEATURES, "mean_abs_shap": importance}).sort_values(
        "mean_abs_shap", ascending=False).to_csv(args.output / "surrogate_importance.csv", index=False)
    fig, ax = plt.subplots(figsize=(5.3, 4), constrained_layout=True)
    ax.barh(range(len(order)), importance[order], color="#3e7184")
    ax.set_yticks(range(len(order)), [LABELS[j] for j in order])
    ax.set(xlabel="Mean absolute surrogate SHAP value", title="Descriptor surrogate importance")
    save(fig, args.output, "04_surrogate_importance")

    observed = pd.to_numeric(test["target"], errors="raise").to_numpy()
    if not np.isfinite(observed).all():
        raise ValueError("Observed test permeability must be finite")
    for rank, j in enumerate(order[::-1][:3], start=1):
        fig, ax = plt.subplots(figsize=(5.2, 4), constrained_layout=True)
        dots = ax.scatter(x_test[:, j], shap[:, j], c=observed, cmap="viridis",
                          vmin=observed.min(), vmax=observed.max(),
                          s=48, alpha=.8, edgecolors="none")
        ax.axhline(0, color="#999999", lw=.8)
        ax.set(xlabel=LABELS[j], ylabel="Surrogate SHAP value (log permeability)",
               title=f"Surrogate dependence   n={len(test)}")
        fig.colorbar(dots, ax=ax, label="Observed Caco-2 log permeability", fraction=.05, pad=.025)
        save(fig, args.output, f"05_dependence_{rank}_{FEATURES[j]}")

    # Correlate pairwise distances within each fold, preserving each encoder's
    # own coordinate system. These are representation similarities, not effects.
    matrices = []
    for _, fold in branches.groupby("fold", sort=True):
        fold = fold.sort_values("input_row")
        distances = [pdist(np.asarray(fold[b].tolist()), metric="euclidean") for b in BRANCHES]
        matrix = np.array([[spearmanr(a, b).correlation for b in distances] for a in distances])
        if not np.isfinite(matrix).all():
            raise ValueError("Constant branch distances cannot be compared")
        matrices.append(matrix)
    similarity = np.mean(matrices, axis=0)
    pd.DataFrame(similarity, index=BRANCH_LABELS, columns=BRANCH_LABELS).to_csv(
        args.output / "branch_distance_similarity.csv")
    fig, ax = plt.subplots(figsize=(4.8, 4.2), constrained_layout=True)
    im = ax.imshow(similarity, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(4), BRANCH_LABELS, rotation=30, ha="right")
    ax.set_yticks(range(4), BRANCH_LABELS)
    ax.set_title("Branch distance similarity\nmean of five folds")
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f"{similarity[i,j]:.2f}", ha="center", va="center",
                    color="white" if similarity[i,j] > .6 else "black")
    fig.colorbar(im, ax=ax, label="Spearman correlation", fraction=.05, pad=.03)
    save(fig, args.output, "06_branch_distance_similarity")
    print(f"Saved figures and source data to {args.output}")


if __name__ == "__main__":
    main()
