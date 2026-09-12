from __future__ import annotations

import os
import time
import numpy as np
import pandas as pd
import statsmodels.api as sm
import matplotlib.pyplot as plt

from simulate_data import (
    binary_linear,
    binary_nonlinear,
    continuous_linear_independent,
    continuous_nonlinear_independent,
    linear_correlated_true_predictors,
    irrelevant_correlated_predictor,
    weak_effect_beta_independent,
    cardinality_bias,
    all_null,
)
from target_permutation_xgb import target_permutation_test, DEFAULT_XGB_PARAMS, N_PERMUTATIONS

RESULTS_DIR = os.path.join(os.path.dirname(__file__), "..", "results", "simulation")
os.makedirs(RESULTS_DIR, exist_ok=True)

N_SAMPLES = 5000
N_RUNS = 10
BASE_SEED = 42

S9_XGB_PARAMS = dict(
    n_estimators=600,
    max_depth=2,
    learning_rate=0.03,
    subsample=1.0,
    colsample_bytree=1.0,
    min_child_weight=1.0,
    gamma=0.0,
    reg_alpha=0.0,
    reg_lambda=1.0,
    n_jobs=-1,
    tree_method="hist",
    verbosity=0,
)


def _run_averaged(generator_fn, task, n_runs=N_RUNS, params=None, seed_offset=0):
    all_gain, all_p, feature_names = [], [], None
    for run in range(n_runs):
        seed = BASE_SEED + seed_offset + 10000 * run
        X, y, _condition = generator_fn(seed)
        result = target_permutation_test(X, y, task=task, params=params, seed=seed + 777)
        feature_names = result.feature_names
        all_gain.append([result.observed_gain[f] for f in feature_names])
        all_p.append([result.p_values[f] for f in feature_names])
        print(f"    run {run + 1}/{n_runs} done")
    mean_gain = np.array(all_gain).mean(axis=0)
    mean_p = np.array(all_p).mean(axis=0)
    return feature_names, mean_gain, mean_p


def _simple_table(feature_names, mean_gain, mean_p):
    return pd.DataFrame({
        "Feature": feature_names,
        "Mean Total Gain": np.round(mean_gain, 2),
        "Mean p-value": np.round(mean_p, 3),
    })


def _logistic_pvalues(X: pd.DataFrame, y) -> pd.Series:
    X_const = sm.add_constant(X.to_numpy())
    result = sm.Logit(y, X_const).fit(disp=0)
    return pd.Series(result.pvalues[1:], index=X.columns)


def _empirical_logistic_pvalues(X: pd.DataFrame, y, num_permutations: int, seed: int) -> pd.Series:
    rng = np.random.default_rng(seed)
    X_const = sm.add_constant(X.to_numpy())
    result = sm.Logit(y, X_const).fit(disp=0)
    observed_coef = np.abs(result.params[1:])
    null_coef = np.zeros((num_permutations, X.shape[1]))
    for b in range(num_permutations):
        y_perm = rng.permutation(y)
        try:
            result_b = sm.Logit(y_perm, X_const).fit(disp=0)
            null_coef[b] = np.abs(result_b.params[1:])
        except Exception:
            null_coef[b] = 0.0
    p_values = (null_coef > observed_coef[None, :]).mean(axis=0)
    return pd.Series(p_values, index=X.columns)


def run_s1_s2_comparison():
    print("\n=== S1-S2: Comparison to statistical models ===")
    tables = {}
    for name, generator_fn in [("S1_binary_linear", binary_linear), ("S2_binary_nonlinear", binary_nonlinear)]:
        print(f"\n-- {name}, N_RUNS={N_RUNS} --")
        logit_rows, emp_logit_rows, xgb_p_rows = [], [], []
        feature_names = None
        for run in range(N_RUNS):
            seed = BASE_SEED + 10000 * run
            X, y, _ = generator_fn(N_SAMPLES, seed)
            feature_names = list(X.columns)
            logit_rows.append(_logistic_pvalues(X, y.astype(float)).values)
            emp_logit_rows.append(_empirical_logistic_pvalues(X, y.astype(float), N_PERMUTATIONS, seed).values)
            result = target_permutation_test(X, y, task="classification", seed=seed + 777)
            xgb_p_rows.append([result.p_values[f] for f in feature_names])
            print(f"    run {run + 1}/{N_RUNS} done")

        df = pd.DataFrame({
            "Feature": feature_names,
            "Logistic": np.round(np.mean(logit_rows, axis=0), 3),
            "Emp. Logistic": np.round(np.mean(emp_logit_rows, axis=0), 3),
            "Emp. XGBoost": np.round(np.mean(xgb_p_rows, axis=0), 3),
        })
        df.to_csv(os.path.join(RESULTS_DIR, f"table_{name}.csv"), index=False)
        tables[name] = df
    return tables


def run_s3_to_s7_table3():
    scenarios = [
        ("S3", "continuous_linear_independent", lambda seed: continuous_linear_independent(N_SAMPLES, seed), "regression"),
        ("S4", "continuous_nonlinear_independent", lambda seed: continuous_nonlinear_independent(N_SAMPLES, seed), "regression"),
        ("S5", "linear_correlated_X1_X2_X3", lambda seed: linear_correlated_true_predictors(N_SAMPLES, seed), "regression"),
        ("S6", "linear_X4_correlated_rho_0.60", lambda seed: irrelevant_correlated_predictor(N_SAMPLES, seed, rho=0.60, nonlinear=False), "regression"),
        ("S7", "nonlinear_X4_correlated_rho_0.60", lambda seed: irrelevant_correlated_predictor(N_SAMPLES, seed, rho=0.60, nonlinear=True), "regression"),
    ]
    rows = []
    for label, condition, generator_fn, task in scenarios:
        feature_names, mean_gain, mean_p = _run_averaged(lambda seed, gf=generator_fn: gf(seed), task=task)
        row = {"Scenario": label, "Condition": condition}
        row.update({f: round(p, 3) for f, p in zip(feature_names, mean_p)})
        rows.append(row)
    table3 = pd.DataFrame(rows)
    table3.to_csv(os.path.join(RESULTS_DIR, "table3_S3_to_S7.csv"), index=False)
    return table3


def run_s8_rho_sweep():
    rhos = [0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    x4_pvalues = []
    for i, rho in enumerate(rhos):
        feature_names, mean_gain, mean_p = _run_averaged(
            lambda seed, r=rho: irrelevant_correlated_predictor(N_SAMPLES, seed, rho=r, nonlinear=False),
            task="regression", seed_offset=100000 * i,
        )
        x4_pvalues.append(mean_p[feature_names.index("X4")])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(rhos, x4_pvalues, "s-", color="tab:blue", label="Emp. p-values of X4")
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("Empirical P-value")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "figure_S8_rho_sweep.png"), dpi=150)
    df = pd.DataFrame({"rho": rhos, "p_X4": x4_pvalues})
    df.to_csv(os.path.join(RESULTS_DIR, "S8_rho_sweep.csv"), index=False)
    return df


def run_s9_beta_sweep():
    betas = [0.10, 0.12, 0.14, 0.16, 0.18, 0.20]
    x2_pvalues, x3_pvalues = [], []
    for i, beta in enumerate(betas):
        feature_names, mean_gain, mean_p = _run_averaged(
            lambda seed, b=beta: weak_effect_beta_independent(N_SAMPLES, seed, b),
            task="regression", params=S9_XGB_PARAMS, seed_offset=100000 * i,
        )
        x2_pvalues.append(mean_p[feature_names.index("X2")])
        x3_pvalues.append(mean_p[feature_names.index("X3")])
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.plot(betas, x2_pvalues, "s-", color="tab:blue", label="Emp. p-values of X2")
    ax.plot(betas, x3_pvalues, "d-", color="tab:red", label="Emp. p-values of X3")
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel("Empirical P-value")
    ax.set_ylim(-0.02, 1.02)
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "figure_S9_beta_sweep.png"), dpi=150)
    df = pd.DataFrame({"beta": betas, "p_X2": x2_pvalues, "p_X3": x3_pvalues})
    df.to_csv(os.path.join(RESULTS_DIR, "S9_beta_sweep.csv"), index=False)
    return df


def run_cardinality_bias_sweep():
    cardinalities = [2, 5, 10, 20, 50, 100, 200, 500]
    raw_gain_rows, pvalue_rows = [], []
    for n_cat in cardinalities:
        feature_names, mean_gain, mean_p = _run_averaged(
            lambda seed, nc=n_cat: cardinality_bias(N_SAMPLES, seed, n_categories=nc),
            task="regression",
        )
        idx = feature_names.index("X_cat")
        raw_gain_rows.append(mean_gain[idx])
        pvalue_rows.append(mean_p[idx])
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(cardinalities, raw_gain_rows, "o-", color="tab:orange")
    ax1.set_xscale("log")
    ax1.set_xlabel("Number of categories in X_cat (log scale)")
    ax1.set_ylabel("Mean raw Total Gain (X_cat)")
    ax2.plot(cardinalities, pvalue_rows, "s-", color="tab:blue")
    ax2.set_xscale("log")
    ax2.set_ylim(-0.02, 1.02)
    ax2.set_xlabel("Number of categories in X_cat (log scale)")
    ax2.set_ylabel("Mean empirical p-value (X_cat)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "figure_cardinality_bias_sweep.png"), dpi=150)
    df = pd.DataFrame({"n_categories": cardinalities, "raw_gain_X_cat": raw_gain_rows, "p_value_X_cat": pvalue_rows})
    df.to_csv(os.path.join(RESULTS_DIR, "cardinality_bias_sweep.csv"), index=False)
    return df


def run_fdr_calibration_check(n_replications: int = 30, n_null_features: int = 5, n_samples: int = 500):
    all_pvalues = []
    for rep in range(n_replications):
        seed = BASE_SEED + 10000 * rep
        X, y, _ = all_null(n_samples, seed, n_null_features=n_null_features)
        result = target_permutation_test(X, y, task="regression", seed=seed + 777)
        all_pvalues.extend(result.p_values.tolist())
    all_pvalues = np.array(all_pvalues)
    alphas = [0.01, 0.05, 0.10, 0.20, 0.50]
    observed_rates = [(all_pvalues <= a).mean() for a in alphas]
    calib_df = pd.DataFrame({"alpha": alphas, "observed_false_positive_rate": observed_rates})
    calib_df.to_csv(os.path.join(RESULTS_DIR, "fdr_calibration.csv"), index=False)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
    ax.plot(alphas, observed_rates, "o-", color="tab:red", label="Observed")
    ax.set_xlabel(r"Nominal significance threshold $\alpha$")
    ax.set_ylabel("Observed false-positive rate")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "figure_fdr_calibration.png"), dpi=150)
    return calib_df


def run_runtime_scaling(n_repeats: int = 3):
    def _timed(n_val, n_perm):
        times = []
        for _ in range(n_repeats):
            X, y, _ = continuous_linear_independent(n_val, BASE_SEED)
            start = time.time()
            target_permutation_test(X, y, task="regression", num_permutations=n_perm, seed=BASE_SEED + 777)
            times.append(time.time() - start)
        return np.mean(times)

    N_values = [25, 50, 100, 200]
    times_vs_N = [_timed(2000, Np) for Np in N_values]
    n_values = [500, 1000, 2000, 5000]
    times_vs_n = [_timed(n_val, 100) for n_val in n_values]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
    ax1.plot(N_values, times_vs_N, "o-", color="tab:green")
    ax1.set_xlabel("Number of permutations N")
    ax1.set_ylabel("Wall-clock time (s)")
    ax2.plot(n_values, times_vs_n, "s-", color="tab:purple")
    ax2.set_xlabel("Dataset size n")
    ax2.set_ylabel("Wall-clock time (s)")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS_DIR, "figure_runtime_scaling.png"), dpi=150)
    df_N = pd.DataFrame({"N_permutations": N_values, "seconds": times_vs_N})
    df_n = pd.DataFrame({"n_samples": n_values, "seconds": times_vs_n})
    df_N.to_csv(os.path.join(RESULTS_DIR, "runtime_vs_N.csv"), index=False)
    df_n.to_csv(os.path.join(RESULTS_DIR, "runtime_vs_n.csv"), index=False)
    return df_N, df_n


def run_small_sample_sweep():
    sample_sizes = [200, 500, 1000, 2000, 5000]
    rows = []
    for n in sample_sizes:
        feature_names, mean_gain, mean_p = _run_averaged(lambda seed, nn=n: binary_linear(nn, seed), task="classification")
        row = {"n_samples": n}
        row.update({f: round(p, 3) for f, p in zip(feature_names, mean_p)})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(RESULTS_DIR, "small_sample_sweep.csv"), index=False)
    return df


if __name__ == "__main__":
    run_s1_s2_comparison()
    run_s3_to_s7_table3()
    run_s8_rho_sweep()
    run_s9_beta_sweep()
    run_cardinality_bias_sweep()
    run_fdr_calibration_check()
    run_runtime_scaling()
    run_small_sample_sweep()
    print(f"\nAll simulation-study outputs written to: {os.path.abspath(RESULTS_DIR)}")
