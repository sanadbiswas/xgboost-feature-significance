"""Build the real-data summary tables in reports/tables from the saved experiment outputs.

No model is trained. Performance changes are computed per model against that
model's own all-feature (alpha = 1.00) result on the same dataset.

    python scripts/build_report_tables.py
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
REAL = ROOT / "experiments" / "real_data"
OUT = ROOT / "reports" / "tables"
MODELS = ["XGBoost", "LightGBM", "CatBoost", "Random Forest", "TabM", "TabTransformer"]
METRICS = ["test_roc_auc", "test_pr_auc", "test_accuracy", "test_f1", "test_r2", "test_rmse", "test_mae"]


def load_results() -> pd.DataFrame:
    """Combine the saved results of all six models and add the change against all features."""
    xgb = pd.read_csv(REAL / "xgb_experiment" / "real_data_results" / "all_alpha_results.csv")
    xgb["model"] = "XGBoost"
    other = pd.read_csv(
        REAL / "model_comparison_experiment" / "model_comparison_results" / "all_model_results.csv"
    )
    keep = ["dataset", "task", "model", "alpha", "n_selected_features", *METRICS]
    df = pd.concat([xgb[keep], other[keep]], ignore_index=True)

    n_total = xgb.drop_duplicates("dataset").set_index("dataset")["n_total_features"]
    df["n_total_features"] = df["dataset"].map(n_total)
    df["feature_reduction_percent"] = (
        100.0 * (df["n_total_features"] - df["n_selected_features"]) / df["n_total_features"]
    )
    df["primary_metric"] = np.where(df["task"] == "classification", "ROC-AUC", "R2")
    df["primary_value"] = df["test_roc_auc"].fillna(df["test_r2"])

    baseline = df[np.isclose(df["alpha"], 1.0)].set_index(["dataset", "model"])["primary_value"]
    keys = pd.MultiIndex.from_frame(df[["dataset", "model"]])
    df["change_vs_all_features"] = df["primary_value"] - keys.map(baseline).to_numpy()

    df["model"] = pd.Categorical(df["model"], MODELS, ordered=True)
    return df.sort_values(["task", "dataset", "model", "alpha"], ascending=[True, True, True, False])


def main() -> None:
    """Write every summary table to reports/tables."""
    OUT.mkdir(parents=True, exist_ok=True)
    df = load_results()
    assert len(df) == 12 * 6 * 5, f"expected 360 rows, found {len(df)}"

    df.to_csv(OUT / "real_data_all_models.csv", index=False)

    pruned = df[df["alpha"] < 1.0]
    for alpha, block in pruned.groupby("alpha"):
        wide = block.pivot_table(
            index=["task", "dataset", "n_total_features", "n_selected_features", "feature_reduction_percent"],
            columns="model",
            values="change_vs_all_features",
            observed=True,
        ).reset_index()
        wide.round(4).to_csv(OUT / f"change_by_dataset_alpha_{alpha:.2f}.csv", index=False)

    def summarise(group_cols: list[str]) -> pd.DataFrame:
        """Summarise the performance change for each group."""
        g = pruned.groupby(group_cols, observed=True)["change_vs_all_features"]
        out = g.agg(
            mean="mean",
            median="median",
            min="min",
            max="max",
            n_within_0p01=lambda v: int((v.abs() <= 0.01).sum()),
            n_datasets="count",
        )
        return (
            out.round(4).reset_index().sort_values(group_cols, ascending=[c != "alpha" for c in group_cols])
        )

    summarise(["alpha", "model"]).to_csv(OUT / "change_summary_by_model.csv", index=False)
    summarise(["task", "alpha", "model"]).to_csv(OUT / "change_summary_by_task.csv", index=False)

    counts = (
        df[df["model"] == "XGBoost"]
        .pivot_table(
            index=["task", "dataset", "n_total_features"], columns="alpha", values="n_selected_features"
        )
        .sort_index(axis=1, ascending=False)
        .astype(int)
        .reset_index()
    )
    counts.columns = [str(c) for c in counts.columns]
    counts.to_csv(OUT / "selected_feature_counts.csv", index=False)

    print(f"tables written to {OUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
