"""Draw the manuscript figures from the saved experiment outputs.

No model is trained. Requires matplotlib (pip install -e ".[simulation]").

    python scripts/make_paper_figures.py              # PNG files in reports/figures
    python scripts/make_paper_figures.py --format eps
"""

import argparse
from pathlib import Path

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap

_ROOT = Path(__file__).resolve().parents[1]
_p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
_p.add_argument("--out", type=Path, default=_ROOT / "reports" / "figures")
_p.add_argument("--format", default="png", choices=["png", "eps", "pdf"])
_a = _p.parse_args()
REPO, OUT, EXT = _ROOT, _a.out, _a.format
OUT.mkdir(parents=True, exist_ok=True)
S = REPO / "experiments/simulation/results"
BLUE, ORANGE, INK, MUTED, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e3e3e3"
plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "font.size": 8,
        "axes.edgecolor": MUTED,
        "axes.labelcolor": INK,
        "xtick.color": MUTED,
        "ytick.color": MUTED,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.color": GRID,
        "grid.linewidth": 0.6,
        "axes.titlesize": 8.5,
        "axes.titleweight": "bold",
        "axes.titlelocation": "left",
        "legend.frameon": False,
        "savefig.dpi": 300,
        "savefig.bbox": "tight",
    }
)
B = {"xgboost": ("XGBoost", BLUE, "o", "-"), "lightgbm": ("LightGBM", ORANGE, "s", "--")}


def line(ax: Axes, x: pd.Series, y: pd.Series, m: str) -> None:
    """Draw one backend's line in its own colour and marker."""
    n, c, mk, ls = B[m]
    ax.plot(x, y, color=c, marker=mk, ls=ls, lw=1.6, ms=4.5, label=n)


# Figure 1: correlation sweep and effect-size sweep
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for m in B:
    d = pd.read_csv(S / m / "S8_rho_sweep_summary.csv")
    line(ax[0], d.rho, d.mean_p_X4, m)
    b = pd.read_csv(S / m / "S9_beta_sweep_summary.csv").groupby("beta").power.mean()
    line(ax[1], b.index, b.values, m)
ax[0].axhline(0.05, color=MUTED, lw=0.8, ls=":")
ax[0].text(0.4, 0.07, "0.05", color=MUTED, fontsize=7)
ax[0].set(
    title="(a) Correlated noise feature",
    xlabel=r"Correlation $\rho$",
    ylabel=r"Mean $p$-value of $X_4$",
    ylim=(-0.04, 1.08),
)
ax[1].set(
    title="(b) Weak informative features",
    xlabel=r"Effect size $\beta$",
    ylabel="Detection rate at 0.05",
    ylim=(-0.04, 1.08),
)
ax[1].legend(loc="lower right")
fig.tight_layout()
fig.savefig(OUT / ("fig_sim_correlation_effect." + EXT))
plt.close(fig)

# Figure 2: cardinality and calibration
fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.6))
for m in B:
    d = pd.read_csv(S / m / "S10_cardinality_summary.csv")
    line(ax[0], d.n_categories, d.mean_total_gain, m)
    assert (d.mean_p_value == 1).all()
    c = pd.read_csv(S / m / "S11_calibration_summary.csv")
    line(ax[1], c.alpha, c.observed_false_positive_rate, m)
ax[0].set_xscale("log")
ax[0].set_xticks([2, 5, 10, 20, 50, 100, 200])
ax[0].set_xticklabels([2, 5, 10, 20, 50, 100, 200])
ax[0].set(title="(a) Noise categorical feature", xlabel="Number of categories", ylabel="Mean Total Gain")
ax[0].text(
    0.03,
    0.93,
    r"mean $p$-value = 1.00 at every level, both models",
    transform=ax[0].transAxes,
    color=INK,
    fontsize=7,
    va="top",
)
ax[1].plot([0, 0.5], [0, 0.5], color=MUTED, lw=0.8, ls=":")
ax[1].text(0.30, 0.36, "nominal", color=MUTED, fontsize=7, rotation=36)
ax[1].set(title="(b) All-null data", xlabel=r"Nominal level $\alpha$", ylabel="Observed false-positive rate")
ax[1].legend(loc="upper left")
fig.tight_layout()
fig.savefig(OUT / ("fig_sim_cardinality_calibration." + EXT))
plt.close(fig)

# Figure 3: real-data change heatmap at alpha = 0.10
t = pd.read_csv(REPO / "reports/tables/change_by_dataset_alpha_0.10.csv")
models = ["XGBoost", "LightGBM", "CatBoost", "Random Forest", "TabM", "TabTransformer"]
cmap = LinearSegmentedColormap.from_list("div", ["#c2410c", "#f6c7a8", "#f2f2f2", "#9dc8f7", "#1757ac"])
fig, axes = plt.subplots(1, 2, figsize=(7.6, 3.0), gridspec_kw={"wspace": 0.72})
for ax, (task, lab) in zip(
    axes,
    [
        ("classification", r"(a) Classification, $\Delta$ROC-AUC"),
        ("regression", r"(b) Regression, $\Delta R^2$"),
    ],
    strict=True,
):
    b = t[t.task == task]
    v = b[models].to_numpy()
    im = ax.imshow(v, cmap=cmap, vmin=-0.045, vmax=0.045, aspect="auto", interpolation="none")
    ax.set_xticks(range(6))
    ax.set_xticklabels(models, rotation=35, ha="right", color=INK)
    ax.set_yticks(range(len(b)))
    ax.set_yticklabels(
        [
            f"{d}  ({int(k)}/{int(n)})"
            for d, k, n in zip(b.dataset, b.n_selected_features, b.n_total_features, strict=True)
        ],
        color=INK,
    )
    for i in range(v.shape[0]):
        for j in range(6):
            ax.text(
                j,
                i,
                f"{round(v[i, j], 3) + 0.0:+.3f}",
                ha="center",
                va="center",
                fontsize=5.6,
                color="white" if abs(v[i, j]) > 0.028 else INK,
            )
    ax.set_title(lab)
    ax.grid(False)
    ax.tick_params(length=0)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-0.5, 6), minor=True)
    ax.set_yticks(np.arange(-0.5, len(b)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
cb = fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
cb.outline.set_visible(False)
cb.ax.tick_params(length=0)
cb.set_label("Change vs. all features", color=INK)
fig.savefig(OUT / ("fig_real_change_heatmap." + EXT))
plt.close(fig)


# Figures 4 and 5: performance of every model across the five thresholds, per dataset
full = pd.read_csv(REPO / "reports/tables/real_data_all_models.csv")
STYLE = {
    "XGBoost": ("#257de0", "o", "-"),
    "LightGBM": ("#f47230", "s", "-"),
    "CatBoost": ("#00b894", "^", "-"),
    "Random Forest": ("#f2a600", "D", "--"),
    "TabM": ("#ee7fac", "v", "--"),
    "TabTransformer": ("#008a17", "P", "--"),
}
ALPHAS = [1.0, 0.75, 0.5, 0.25, 0.1]
for task, ylab, fname in [
    ("classification", "Test ROC-AUC", "fig_real_classification_by_threshold." + EXT),
    ("regression", r"Test $R^2$", "fig_real_regression_by_threshold." + EXT),
]:
    sub = full[full.task == task]
    names = sorted(sub.dataset.unique())
    fig, axes = plt.subplots(2, 3, figsize=(7.4, 4.9))
    for k, (ax, ds) in enumerate(zip(axes.ravel(), names, strict=True)):
        b = sub[sub.dataset == ds]
        for m, (c, mk, ls) in STYLE.items():
            r = b[b.model == m].set_index("alpha").loc[ALPHAS]
            ax.plot(range(5), r.primary_value.to_numpy(), color=c, marker=mk, ls=ls, lw=1.3, ms=3.8, label=m)
        counts = b[b.model == "XGBoost"].set_index("alpha").loc[ALPHAS].n_selected_features.astype(int)
        ax.set_xticks(range(5))
        ax.set_xticklabels(["1.00", "0.75", "0.50", "0.25", "0.10"])
        top = ax.secondary_xaxis("top")
        top.set_xticks(range(5))
        top.set_xticklabels(counts.to_list(), fontsize=7)
        top.tick_params(length=0, colors=MUTED)
        top.spines["top"].set_visible(False)
        ax.set_title(f"({'abcdef'[k]}) {ds}", pad=14)
        if k % 3 == 0:
            ax.set_ylabel(ylab)
        if k >= 3:
            ax.set_xlabel(r"Threshold $\alpha$")
        ax.margins(y=0.12)
    h, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(
        h,
        labels,
        loc="upper center",
        ncol=6,
        bbox_to_anchor=(0.5, 1.035),
        columnspacing=1.2,
        handlelength=2.2,
        fontsize=7.5,
    )
    fig.text(0.5, 0.965, "Numbers above each panel: features retained", ha="center", color=MUTED, fontsize=7)
    fig.tight_layout(rect=(0, 0, 1, 0.955))
    fig.savefig(OUT / fname)
    plt.close(fig)
print(f"figures written to {OUT}")
