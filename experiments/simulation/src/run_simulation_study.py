"""Simulation suite for XGBoost and LightGBM.

The same 13 experiment families are run for both model backends:
  S1  binary linear
  S2  binary nonlinear
  S3  continuous linear independent
  S4  continuous nonlinear independent
  S5  correlated true predictors
  S6  irrelevant correlated predictor, linear outcome
  S7  irrelevant correlated predictor, nonlinear outcome
  S8  rho sweep
  S9  weak-effect beta sweep
  S10 cardinality-bias sweep
  S11 all-null calibration check
  S12 runtime/scalability
  S13 small-sample behavior

Outputs are written separately by model plus combined summary files.
Run-level results are saved so Monte Carlo means, standard errors,
confidence intervals, and significant-detection rates can be recomputed
without rerunning models.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import time
from pathlib import Path

# Use a non-interactive backend so figure generation is safe in command-line
# runs that also use worker threads for GPU model fitting.
os.environ.setdefault("MPLBACKEND", "Agg")
import matplotlib
matplotlib.use("Agg", force=True)
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm

from simulate_data import (
    all_null,
    binary_linear,
    binary_nonlinear,
    cardinality_bias,
    continuous_linear_independent,
    continuous_nonlinear_independent,
    irrelevant_correlated_predictor,
    linear_correlated_true_predictors,
    weak_effect_beta_independent,
)
from target_permutation import (
    DEFAULT_N_PERMUTATIONS,
    configure_xgboost_parallel,
    default_params,
    target_permutation_test,
)

BASE_SEED = 42
DEFAULT_N_SAMPLES = 5000
DEFAULT_N_RUNS = 10
ALPHA = 0.05

ROOT = Path(__file__).resolve().parents[1]
RESULTS_ROOT = ROOT / "results"


def _format_elapsed(seconds: float) -> str:
    seconds = float(seconds)
    hours = int(seconds // 3600)
    minutes = int((seconds % 3600) // 60)
    secs = seconds % 60
    if hours:
        return f"{hours}h {minutes}m {secs:.1f}s"
    if minutes:
        return f"{minutes}m {secs:.1f}s"
    return f"{secs:.1f}s"


def _print_elapsed(model_name: str, experiment: str, started_at: float) -> None:
    elapsed = time.perf_counter() - started_at
    print(f"  {model_name.upper()} {experiment} completed in {_format_elapsed(elapsed)}")



def _ci95(values: np.ndarray) -> tuple[float, float, float, float]:
    values = np.asarray(values, dtype=float)
    mean = float(np.mean(values))
    if len(values) <= 1:
        return mean, float("nan"), float("nan"), float("nan")
    se = float(np.std(values, ddof=1) / math.sqrt(len(values)))
    return mean, se, mean - 1.96 * se, mean + 1.96 * se


def _summarize_feature_runs(run_df: pd.DataFrame, alpha: float = ALPHA) -> pd.DataFrame:
    rows = []
    keys = [c for c in ["model", "experiment", "condition", "feature"] if c in run_df.columns]
    for key, g in run_df.groupby(keys, dropna=False):
        if not isinstance(key, tuple):
            key = (key,)
        row = dict(zip(keys, key))
        p_mean, p_se, p_lo, p_hi = _ci95(g["p_value"].to_numpy())
        gain_mean, gain_se, gain_lo, gain_hi = _ci95(g["observed_total_gain"].to_numpy())
        row.update(
            n_runs=len(g),
            mean_p_value=p_mean,
            se_p_value=p_se,
            ci95_low_p_value=p_lo,
            ci95_high_p_value=p_hi,
            significant_rate=float((g["p_value"] <= alpha).mean()),
            mean_total_gain=gain_mean,
            se_total_gain=gain_se,
            ci95_low_total_gain=gain_lo,
            ci95_high_total_gain=gain_hi,
        )
        rows.append(row)
    return pd.DataFrame(rows)


def _single_model_runs(
    model_name: str,
    experiment: str,
    generator,
    task: str,
    *,
    n_runs: int,
    num_permutations: int,
    params: dict | None = None,
    seed_offset: int = 0,
) -> pd.DataFrame:
    records = []
    for run in range(n_runs):
        seed = BASE_SEED + seed_offset + 10000 * run
        X, y, condition = generator(seed)
        result = target_permutation_test(
            X,
            y,
            model_name=model_name,
            task=task,
            params=params,
            num_permutations=num_permutations,
            seed=seed + 777,
        )
        for feature in result.feature_names:
            records.append(
                {
                    "model": model_name,
                    "experiment": experiment,
                    "condition": condition,
                    "run": run + 1,
                    "seed": seed,
                    "feature": feature,
                    "observed_total_gain": float(result.observed_importance[feature]),
                    "p_value": float(result.p_values[feature]),
                }
            )
        print(f"      {model_name}: run {run + 1}/{n_runs} done")
    return pd.DataFrame(records)


def _logistic_pvalues(X: pd.DataFrame, y) -> pd.Series:
    X_const = sm.add_constant(X.to_numpy())
    fitted = sm.Logit(y, X_const).fit(disp=0)
    return pd.Series(fitted.pvalues[1:], index=X.columns)


def _empirical_logistic_pvalues(
    X: pd.DataFrame, y, num_permutations: int, seed: int
) -> pd.Series:
    rng = np.random.default_rng(seed)
    X_const = sm.add_constant(X.to_numpy())
    fitted = sm.Logit(y, X_const).fit(disp=0)
    observed = np.abs(fitted.params[1:])
    null = np.zeros((num_permutations, X.shape[1]), dtype=float)
    for b in range(num_permutations):
        y_perm = rng.permutation(y)
        try:
            perm_fit = sm.Logit(y_perm, X_const).fit(disp=0)
            null[b] = np.abs(perm_fit.params[1:])
        except Exception:
            null[b] = 0.0
    exceedances = (null > observed[None, :]).sum(axis=0)
    return pd.Series(exceedances / float(num_permutations), index=X.columns)


def run_s1_s2(model_name, outdir, *, n_samples, n_runs, num_permutations):
    all_model = []
    comparison_rows = []
    for label, generator in [("S1", binary_linear), ("S2", binary_nonlinear)]:
        exp_start = time.perf_counter()
        print(f"\n  {model_name.upper()} {label}")
        model_df = _single_model_runs(
            model_name,
            label,
            lambda seed, g=generator: g(n_samples, seed),
            "classification",
            n_runs=n_runs,
            num_permutations=num_permutations,
        )
        all_model.append(model_df)

        for run in range(n_runs):
            seed = BASE_SEED + 10000 * run
            X, y, condition = generator(n_samples, seed)
            classical = _logistic_pvalues(X, y.astype(float))
            empirical = _empirical_logistic_pvalues(
                X, y.astype(float), num_permutations, seed
            )
            current = model_df[model_df["run"] == run + 1].set_index("feature")
            for f in X.columns:
                comparison_rows.append(
                    {
                        "model": model_name,
                        "experiment": label,
                        "condition": condition,
                        "run": run + 1,
                        "feature": f,
                        "logistic_p_value": float(classical[f]),
                        "empirical_logistic_p_value": float(empirical[f]),
                        "empirical_boosting_p_value": float(current.loc[f, "p_value"]),
                    }
                )
        _print_elapsed(model_name, label, exp_start)

    run_df = pd.concat(all_model, ignore_index=True)
    run_df.to_csv(outdir / "S1_S2_run_level.csv", index=False)
    _summarize_feature_runs(run_df).to_csv(outdir / "S1_S2_summary.csv", index=False)
    pd.DataFrame(comparison_rows).to_csv(outdir / "S1_S2_logistic_comparison_run_level.csv", index=False)
    return run_df


def run_s3_s7(model_name, outdir, *, n_samples, n_runs, num_permutations):
    scenarios = [
        ("S3", lambda seed: continuous_linear_independent(n_samples, seed)),
        ("S4", lambda seed: continuous_nonlinear_independent(n_samples, seed)),
        ("S5", lambda seed: linear_correlated_true_predictors(n_samples, seed)),
        ("S6", lambda seed: irrelevant_correlated_predictor(n_samples, seed, rho=0.60, nonlinear=False)),
        ("S7", lambda seed: irrelevant_correlated_predictor(n_samples, seed, rho=0.60, nonlinear=True)),
    ]
    frames = []
    for label, generator in scenarios:
        exp_start = time.perf_counter()
        print(f"\n  {model_name.upper()} {label}")
        frames.append(
            _single_model_runs(
                model_name,
                label,
                generator,
                "regression",
                n_runs=n_runs,
                num_permutations=num_permutations,
            )
        )
        _print_elapsed(model_name, label, exp_start)
    run_df = pd.concat(frames, ignore_index=True)
    run_df.to_csv(outdir / "S3_S7_run_level.csv", index=False)
    _summarize_feature_runs(run_df).to_csv(outdir / "S3_S7_summary.csv", index=False)
    return run_df


def run_s8(model_name, outdir, *, n_samples, n_runs, num_permutations):
    exp_start = time.perf_counter()
    frames = []
    for i, rho in enumerate([0.4, 0.5, 0.6, 0.7, 0.8, 0.9]):
        print(f"\n  {model_name.upper()} S8 rho={rho:.2f}")
        df = _single_model_runs(
            model_name,
            "S8",
            lambda seed, r=rho: irrelevant_correlated_predictor(n_samples, seed, rho=r, nonlinear=False),
            "regression",
            n_runs=n_runs,
            num_permutations=num_permutations,
            seed_offset=100000 * i,
        )
        df["rho"] = rho
        frames.append(df)
    run_df = pd.concat(frames, ignore_index=True)
    run_df.to_csv(outdir / "S8_rho_sweep_run_level.csv", index=False)

    x4 = run_df[run_df.feature == "X4"]
    rows = []
    for rho, g in x4.groupby("rho"):
        mean, se, lo, hi = _ci95(g.p_value.to_numpy())
        rows.append(dict(model=model_name, rho=rho, mean_p_X4=mean, se=se, ci95_low=lo, ci95_high=hi,
                         significant_rate=float((g.p_value <= ALPHA).mean())))
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "S8_rho_sweep_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    ax.errorbar(summary.rho, summary.mean_p_X4, yerr=1.96 * summary.se, marker="o", capsize=3)
    ax.axhline(ALPHA, linestyle="--", linewidth=1)
    ax.set_xlabel(r"Correlation parameter $\rho$")
    ax.set_ylabel("Mean empirical p-value for null X4")
    ax.set_ylim(-0.02, 1.02)
    fig.tight_layout()
    fig.savefig(outdir / "S8_rho_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    _print_elapsed(model_name, "S8", exp_start)
    return run_df


def run_s9(model_name, outdir, *, n_samples, n_runs, num_permutations, lgbm_device):
    exp_start = time.perf_counter()
    params = default_params(model_name, s9=True)
    if model_name == "lightgbm":
        params["device_type"] = lgbm_device
    frames = []
    for i, beta in enumerate([0.10, 0.12, 0.14, 0.16, 0.18, 0.20]):
        print(f"\n  {model_name.upper()} S9 beta={beta:.2f}")
        df = _single_model_runs(
            model_name,
            "S9",
            lambda seed, b=beta: weak_effect_beta_independent(n_samples, seed, b),
            "regression",
            n_runs=n_runs,
            num_permutations=num_permutations,
            params=params,
            seed_offset=100000 * i,
        )
        df["beta"] = beta
        frames.append(df)
    run_df = pd.concat(frames, ignore_index=True)
    run_df.to_csv(outdir / "S9_beta_sweep_run_level.csv", index=False)

    weak = run_df[run_df.feature.isin(["X2", "X3"])]
    rows = []
    for (beta, feature), g in weak.groupby(["beta", "feature"]):
        mean, se, lo, hi = _ci95(g.p_value.to_numpy())
        rows.append(dict(model=model_name, beta=beta, feature=feature, mean_p_value=mean,
                         se=se, ci95_low=lo, ci95_high=hi,
                         power=float((g.p_value <= ALPHA).mean())))
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "S9_beta_sweep_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(5.2, 4.2))
    for feature, g in summary.groupby("feature"):
        ax.errorbar(g.beta, g.mean_p_value, yerr=1.96 * g.se, marker="o", capsize=3, label=feature)
    ax.axhline(ALPHA, linestyle="--", linewidth=1)
    ax.set_xlabel(r"Weak-effect coefficient $\beta$")
    ax.set_ylabel("Mean empirical p-value")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "S9_beta_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    _print_elapsed(model_name, "S9", exp_start)
    return run_df


def run_s10_cardinality(model_name, outdir, *, n_samples, n_runs, num_permutations):
    exp_start = time.perf_counter()
    frames = []
    for n_cat in [2, 5, 10, 20, 50, 100, 200]:
        print(f"\n  {model_name.upper()} S10 categories={n_cat}")
        df = _single_model_runs(
            model_name,
            "S10",
            lambda seed, nc=n_cat: cardinality_bias(n_samples, seed, n_categories=nc),
            "regression",
            n_runs=n_runs,
            num_permutations=num_permutations,
        )
        df["n_categories"] = n_cat
        frames.append(df)
    run_df = pd.concat(frames, ignore_index=True)
    run_df.to_csv(outdir / "S10_cardinality_run_level.csv", index=False)

    null_cat = run_df[run_df.feature == "X_cat"]
    rows = []
    for n_cat, g in null_cat.groupby("n_categories"):
        pmean, pse, plo, phi = _ci95(g.p_value.to_numpy())
        gmean, gse, glo, ghi = _ci95(g.observed_total_gain.to_numpy())
        rows.append(dict(model=model_name, n_categories=n_cat, mean_total_gain=gmean, se_total_gain=gse,
                         mean_p_value=pmean, se_p_value=pse, ci95_low_p_value=plo, ci95_high_p_value=phi,
                         false_positive_rate=float((g.p_value <= ALPHA).mean())))
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "S10_cardinality_summary.csv", index=False)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(summary.n_categories, summary.mean_total_gain, "o-")
    ax1.set_xscale("log")
    ax1.set_xlabel("Number of categories in X_cat (log scale)")
    ax1.set_ylabel("Mean raw Total Gain (X_cat)")
    ax2.plot(summary.n_categories, summary.mean_p_value, "s-")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("Number of categories in X_cat (log scale)")
    ax2.set_ylabel("Mean empirical p-value (X_cat)")
    fig.tight_layout()
    fig.savefig(outdir / "S10_cardinality_bias_sweep.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    _print_elapsed(model_name, "S10", exp_start)
    return run_df


def run_s11_calibration(model_name, outdir, *, num_permutations, n_replications=30, n_null_features=5, n_samples=500):
    exp_start = time.perf_counter()
    print(f"\n  {model_name.upper()} S11: All-null calibration")
    records = []
    for rep in range(n_replications):
        seed = BASE_SEED + 10000 * rep
        X, y, condition = all_null(n_samples, seed, n_null_features=n_null_features)
        result = target_permutation_test(X, y, model_name=model_name, task="regression",
                                         num_permutations=num_permutations, seed=seed + 777)
        for f in result.feature_names:
            records.append(dict(model=model_name, experiment="S11", condition=condition, replication=rep + 1,
                                seed=seed, feature=f, p_value=float(result.p_values[f])))
        print(f"      {model_name}: replication {rep + 1}/{n_replications} done")
    run_df = pd.DataFrame(records)
    run_df.to_csv(outdir / "S11_calibration_run_level.csv", index=False)

    rows = []
    for alpha in [0.01, 0.05, 0.10, 0.20, 0.50]:
        indicator = (run_df.p_value <= alpha).astype(float).to_numpy()
        mean, se, lo, hi = _ci95(indicator)
        rows.append(dict(model=model_name, alpha=alpha, observed_false_positive_rate=mean,
                         se=se, ci95_low=lo, ci95_high=hi, n_tests=len(indicator)))
    summary = pd.DataFrame(rows)
    summary.to_csv(outdir / "S11_calibration_summary.csv", index=False)

    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 0.5], [0, 0.5], linestyle="--", label="Ideal")
    ax.errorbar(summary.alpha, summary.observed_false_positive_rate,
                yerr=1.96 * summary.se, marker="o", capsize=3, label=model_name)
    ax.set_xlabel("Nominal significance threshold")
    ax.set_ylabel("Observed false-positive rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(outdir / "S11_calibration.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    _print_elapsed(model_name, "S11", exp_start)
    return run_df


def run_s12_runtime(model_name, outdir, *, lgbm_device, repeats=3):
    exp_start = time.perf_counter()
    print(f"\n  {model_name.upper()} S12: Runtime scaling")
    params = default_params(model_name)
    if model_name == "lightgbm":
        params["device_type"] = lgbm_device

    records = []
    for b in [25, 50, 100, 200]:
        for rep in range(repeats):
            X, y, _ = continuous_linear_independent(2000, BASE_SEED + rep)
            start = time.perf_counter()
            target_permutation_test(X, y, model_name=model_name, task="regression", params=params,
                                    num_permutations=b, seed=BASE_SEED + 777 + rep)
            records.append(dict(model=model_name, axis="permutations", B=b, n_samples=2000,
                                repeat=rep + 1, seconds=time.perf_counter() - start))
            print(f"      {model_name}: runtime B={b}, repeat {rep + 1}/{repeats}")

    for n in [500, 1000, 2000, 5000]:
        for rep in range(repeats):
            X, y, _ = continuous_linear_independent(n, BASE_SEED + rep)
            start = time.perf_counter()
            target_permutation_test(X, y, model_name=model_name, task="regression", params=params,
                                    num_permutations=100, seed=BASE_SEED + 777 + rep)
            records.append(dict(model=model_name, axis="samples", B=100, n_samples=n,
                                repeat=rep + 1, seconds=time.perf_counter() - start))
            print(f"      {model_name}: runtime n={n}, repeat {rep + 1}/{repeats}")

    run_df = pd.DataFrame(records)
    run_df.to_csv(outdir / "S12_runtime_run_level.csv", index=False)
    summaries = []
    for (axis, B, n), g in run_df.groupby(["axis", "B", "n_samples"]):
        mean, se, lo, hi = _ci95(g.seconds.to_numpy())
        summaries.append(dict(model=model_name, axis=axis, B=B, n_samples=n, mean_seconds=mean,
                              se_seconds=se, ci95_low=lo, ci95_high=hi, repeats=len(g)))
    summary_df = pd.DataFrame(summaries)
    summary_df.to_csv(outdir / "S12_runtime_summary.csv", index=False)

    perm = summary_df[summary_df["axis"] == "permutations"].sort_values("B")
    samp = summary_df[summary_df["axis"] == "samples"].sort_values("n_samples")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(perm["B"], perm["mean_seconds"], "o-")
    ax1.set_xlabel("Number of permutations N")
    ax1.set_ylabel("Wall-clock time (s)")
    ax2.plot(samp["n_samples"], samp["mean_seconds"], "s-")
    ax2.set_xlabel("Dataset size n")
    ax2.set_ylabel("Wall-clock time (s)")
    fig.tight_layout()
    fig.savefig(outdir / "S12_runtime_scaling.png", dpi=300, bbox_inches="tight")
    plt.close(fig)
    _print_elapsed(model_name, "S12", exp_start)
    return run_df


def run_s13_small_sample(model_name, outdir, *, n_runs, num_permutations):
    exp_start = time.perf_counter()
    frames = []
    for n in [200, 500, 1000, 2000, 5000]:
        print(f"\n  {model_name.upper()} S13 n={n}")
        df = _single_model_runs(
            model_name,
            "S13",
            lambda seed, nn=n: binary_linear(nn, seed),
            "classification",
            n_runs=n_runs,
            num_permutations=num_permutations,
        )
        df["n_samples"] = n
        frames.append(df)
    run_df = pd.concat(frames, ignore_index=True)
    run_df.to_csv(outdir / "S13_small_sample_run_level.csv", index=False)

    rows = []
    for (n, feature), g in run_df.groupby(["n_samples", "feature"]):
        mean, se, lo, hi = _ci95(g.p_value.to_numpy())
        rows.append(dict(model=model_name, n_samples=n, feature=feature, mean_p_value=mean,
                         se=se, ci95_low=lo, ci95_high=hi,
                         significant_rate=float((g.p_value <= ALPHA).mean())))
    pd.DataFrame(rows).to_csv(outdir / "S13_small_sample_summary.csv", index=False)
    _print_elapsed(model_name, "S13", exp_start)
    return run_df


def _configure_backend(xgb_devices: list[str], xgb_threads_per_gpu: int, lgbm_device: str):
    import target_permutation as tp

    configure_xgboost_parallel(xgb_devices, threads_per_gpu=xgb_threads_per_gpu)
    tp.DEFAULT_LGBM_PARAMS["device_type"] = lgbm_device
    tp.S9_LGBM_PARAMS["device_type"] = lgbm_device


def run_model(model_name: str, args) -> list[pd.DataFrame]:
    outdir = RESULTS_ROOT / model_name
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"\n================ {model_name.upper()} ================")
    frames = []
    frames.append(run_s1_s2(model_name, outdir, n_samples=args.n_samples, n_runs=args.n_runs,
                            num_permutations=args.permutations))
    frames.append(run_s3_s7(model_name, outdir, n_samples=args.n_samples, n_runs=args.n_runs,
                            num_permutations=args.permutations))
    frames.append(run_s8(model_name, outdir, n_samples=args.n_samples, n_runs=args.n_runs,
                         num_permutations=args.permutations))
    frames.append(run_s9(model_name, outdir, n_samples=args.n_samples, n_runs=args.n_runs,
                         num_permutations=args.permutations, lgbm_device=args.lgbm_device))
    frames.append(run_s10_cardinality(model_name, outdir, n_samples=args.n_samples, n_runs=args.n_runs,
                                      num_permutations=args.permutations))
    frames.append(run_s11_calibration(model_name, outdir, num_permutations=args.permutations,
                                      n_replications=args.calibration_reps))
    frames.append(run_s12_runtime(model_name, outdir, lgbm_device=args.lgbm_device,
                                  repeats=args.runtime_repeats))
    frames.append(run_s13_small_sample(model_name, outdir, n_runs=args.n_runs,
                                       num_permutations=args.permutations))
    return frames


def parse_args():
    p = argparse.ArgumentParser(
        description="Run the XGBoost/LightGBM target-permutation simulation study."
    )
    p.add_argument(
        "--model",
        choices=["xgboost", "lightgbm", "both"],
        default="both",
        help="Model backend to run.",
    )
    p.add_argument(
        "--device",
        choices=["cpu", "gpu"],
        default="gpu",
        help="Compute device for the selected model(s).",
    )
    p.add_argument(
        "--gpu-ids",
        nargs="+",
        type=int,
        default=[0, 1],
        help="GPU IDs used by XGBoost when --device gpu is selected.",
    )
    p.add_argument("--permutations", type=int, default=DEFAULT_N_PERMUTATIONS)
    p.add_argument("--n-runs", type=int, default=DEFAULT_N_RUNS)
    p.add_argument("--n-samples", type=int, default=DEFAULT_N_SAMPLES)
    p.add_argument("--calibration-reps", type=int, default=30)
    p.add_argument("--runtime-repeats", type=int, default=3)
    p.add_argument(
        "--xgb-threads-per-worker",
        type=int,
        default=8,
        help="CPU threads available to each XGBoost worker.",
    )
    p.add_argument(
        "--smoke",
        action="store_true",
        help="Fast pipeline check: B=5, runs=2, n=500, calibration reps=3, runtime repeats=1.",
    )
    return p.parse_args()


def _resolve_execution(args):
    if args.model == "both":
        models = ["xgboost", "lightgbm"]
    else:
        models = [args.model]

    if args.device == "gpu":
        xgb_devices = [f"cuda:{gpu_id}" for gpu_id in args.gpu_ids]
        lgbm_device = "gpu"
    else:
        xgb_devices = ["cpu"]
        lgbm_device = "cpu"

    return models, xgb_devices, lgbm_device


def main():
    total_start = time.perf_counter()
    args = parse_args()
    if args.smoke:
        args.permutations = 5
        args.n_runs = 2
        args.n_samples = 500
        args.calibration_reps = 3
        args.runtime_repeats = 1

    models, xgb_devices, lgbm_device = _resolve_execution(args)

    RESULTS_ROOT.mkdir(parents=True, exist_ok=True)
    _configure_backend(
        xgb_devices,
        args.xgb_threads_per_worker,
        lgbm_device,
    )

    print(f"Selected model(s): {', '.join(models)}")
    print(f"Selected device: {args.device}")

    if "xgboost" in models:
        print(f"XGBoost devices: {', '.join(xgb_devices)}")
        workers = len(xgb_devices) if all(d.startswith("cuda") for d in xgb_devices) else 1
        print(f"XGBoost concurrent workers: {workers}")
        print(f"XGBoost CPU threads per worker: {args.xgb_threads_per_worker}")

    if "lightgbm" in models:
        print(f"LightGBM device: {lgbm_device}")
        if lgbm_device == "gpu":
            print(
                "Note: LightGBM GPU execution requires a LightGBM build with GPU/OpenCL support."
            )

    config = vars(args).copy()
    config.update(
        models=models,
        xgb_devices=xgb_devices,
        lgbm_device=lgbm_device,
        base_seed=BASE_SEED,
        alpha=ALPHA,
        p_value_rule="count(null > observed) / B",
    )
    (RESULTS_ROOT / "run_config.json").write_text(
        json.dumps(config, indent=2),
        encoding="utf-8",
    )

    # run_model expects the resolved LightGBM device.
    args.lgbm_device = lgbm_device

    combined = []
    for model_name in models:
        combined.extend(run_model(model_name, args))

    nonempty = [
        df for df in combined
        if isinstance(df, pd.DataFrame) and not df.empty
    ]
    if nonempty:
        pd.concat(nonempty, ignore_index=True, sort=False).to_csv(
            RESULTS_ROOT / "all_models_run_level.csv",
            index=False,
        )

    print(f"\nFinished. Results: {RESULTS_ROOT}")
    print(f"Total runtime: {_format_elapsed(time.perf_counter() - total_start)}")


if __name__ == "__main__":
    main()
