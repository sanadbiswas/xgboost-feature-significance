from __future__ import annotations
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

MODEL_ORDER = ["XGBoost", "LightGBM", "TabNet", "TabTransformer", "NODE", "DNN"]
CLASSIFICATION_ORDER = ["HELOC", "Covertype", "Higgs", "Road safety", "Credit default", "Jannis"]
REGRESSION_ORDER = ["CPU ACT", "POL", "Superconduct", "NASA PHM2008", "SAT11 HAND", "House_16H"]
ALPHAS = [1.00, 0.75, 0.50, 0.25, 0.10]

def make_summary_figure(results_csv, feature_root, task, output_dir):
    df = pd.read_csv(results_csv)
    if task == "classification":
        dataset_order = CLASSIFICATION_ORDER
        metric = "auc_roc"
        ylabel = "AUC"
        stem = "classification_auc_significance_levels"
    else:
        dataset_order = REGRESSION_ORDER
        metric = "r2"
        ylabel = r"$R^2$"
        stem = "regression_r2_significance_levels"
    fig, axes = plt.subplots(2, 3, figsize=(14, 9), constrained_layout=False)
    axes = axes.ravel()
    markers = ["o", "v", "s", "^", "x", "*"]
    for i, dataset in enumerate(dataset_order):
        ax = axes[i]
        d = df[df["dataset"] == dataset].copy()
        for j, model in enumerate(MODEL_ORDER):
            m = d[d["model"] == model].copy()
            m["alpha"] = pd.Categorical(m["alpha"], categories=ALPHAS, ordered=True)
            m = m.sort_values("alpha")
            if len(m):
                ax.plot(range(len(ALPHAS)), m[metric].values, marker=markers[j], linewidth=2, label=model)
        ax.set_xticks(range(len(ALPHAS)))
        ax.set_xticklabels([f"{a:.2f}" for a in ALPHAS])
        if i >= 3:
            ax.set_xlabel("Significance Level")
        if i % 3 == 0:
            ax.set_ylabel(ylabel)
        ax.set_title(f"({chr(97+i)}) {dataset}", y=-0.26)
        ax.grid(True, linestyle="--", alpha=0.45)
        feature_file = Path(feature_root) / dataset.lower().replace(" ", "_").replace("/", "_") / "feature_sets.csv"
        if feature_file.exists():
            fdf = pd.read_csv(feature_file)
            counts = []
            for a in ALPHAS:
                row = fdf[fdf["alpha"].round(6) == round(a, 6)]
                counts.append(int(row.iloc[0]["n_features"]) if len(row) else "")
            top = ax.twiny()
            top.set_xlim(ax.get_xlim())
            top.set_xticks(range(len(ALPHAS)))
            top.set_xticklabels(counts)
            top.set_xlabel("Number of Features")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, frameon=True, bbox_to_anchor=(0.5, 1.02))
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    png = output_dir / f"{stem}.png"
    pdf = output_dir / f"{stem}.pdf"
    fig.savefig(png, dpi=300, bbox_inches="tight")
    fig.savefig(pdf, bbox_inches="tight")
    plt.close(fig)
    return png, pdf
