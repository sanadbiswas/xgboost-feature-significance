"""
Simulated data generators for the proof-of-concept experiments.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit

FEATURES = ["X1", "X2", "X3", "X4", "X5"]
TRUTH = {"X1": True, "X2": True, "X3": True, "X4": False, "X5": False}


def _df(*cols) -> pd.DataFrame:
    return pd.DataFrame(np.column_stack(cols), columns=FEATURES)


def _standard_normal_5(n, rng):
    return [rng.normal(0, 1, n) for _ in range(5)]


def binary_linear(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x1, x2, x3, x4, x5 = _standard_normal_5(n, rng)
    eps = rng.normal(0, 1, n)
    eta = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
    y = (expit(eta) > 0.5).astype(int)
    return _df(x1, x2, x3, x4, x5), y, "binary_linear_independent"


def binary_nonlinear(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.lognormal(mean=0.0, sigma=1.0, size=n)
    x3 = rng.normal(0, 1, n)
    x4 = rng.normal(0, 1, n)
    x5 = rng.normal(0, 1, n)
    eps = rng.normal(0, 1, n)
    eta = 0.8 * x1 ** 2 + 0.6 * np.log(x2) + 0.7 * np.sin(x3) + eps
    y = (expit(eta) > 0.5).astype(int)
    return _df(x1, x2, x3, x4, x5), y, "binary_nonlinear_independent"


def continuous_linear_independent(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x1, x2, x3, x4, x5 = _standard_normal_5(n, rng)
    eps = rng.normal(0, 1, n)
    y = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
    return _df(x1, x2, x3, x4, x5), y, "continuous_linear_independent"


def continuous_nonlinear_independent(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x1, x2, x3, x4, x5 = _standard_normal_5(n, rng)
    eps = rng.normal(0, 1, n)
    x2_pos = np.abs(x2) + 1e-6
    y = 0.8 * x1 ** 2 + 0.6 * np.log(x2_pos) + 0.7 * np.sin(x3) + eps
    return _df(x1, x2, x3, x4, x5), y, "continuous_nonlinear_independent"


def _corr123(n, rng):
    cov = np.array([
        [1.0, 0.8, 0.6],
        [0.8, 1.0, 0.7],
        [0.6, 0.7, 1.0],
    ])
    return rng.multivariate_normal(np.zeros(3), cov, size=n)


def linear_correlated_true_predictors(n: int, seed: int):
    rng = np.random.default_rng(seed)
    x123 = _corr123(n, rng)
    x1, x2, x3 = x123.T
    x4 = rng.normal(0, 1, n)
    x5 = rng.normal(0, 1, n)
    eps = rng.normal(0, 1, n)
    y = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
    return _df(x1, x2, x3, x4, x5), y, "linear_correlated_X1_X2_X3"


def _x4_from_common_factor(x123, rho, rng):
    z = x123.mean(axis=1)
    z = (z - z.mean()) / z.std(ddof=0)
    e = rng.normal(0, 1, len(z))
    e = (e - e.mean()) / e.std(ddof=0)
    x4 = rho * z + np.sqrt(max(0.0, 1 - rho ** 2)) * e
    return (x4 - x4.mean()) / x4.std(ddof=0)


def irrelevant_correlated_predictor(n: int, seed: int, rho: float = 0.6, nonlinear: bool = False):
    rng = np.random.default_rng(seed)
    x123 = _corr123(n, rng)
    x1, x2, x3 = x123.T
    x4 = _x4_from_common_factor(x123, rho, rng)
    x5 = rng.normal(0, 1, n)
    eps = rng.normal(0, 1, n)

    if nonlinear:
        x2_pos = np.abs(x2) + 1e-6
        y = 0.8 * x1 ** 2 + 0.6 * np.log(x2_pos) + 0.7 * np.sin(x3) + eps
        condition = f"nonlinear_X4_correlated_rho_{rho:.2f}"
    else:
        y = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
        condition = f"linear_X4_correlated_rho_{rho:.2f}"

    return _df(x1, x2, x3, x4, x5), y, condition


def weak_effect_beta_independent(n: int, seed: int, beta: float):
    rng = np.random.default_rng(seed)
    x1, x2, x3, x4, x5 = _standard_normal_5(n, rng)
    eps = rng.normal(0, 1, n)
    y = x1 + beta * x2 + beta * x3 + eps
    return _df(x1, x2, x3, x4, x5), y, "weak_effect_beta_independent"


def cardinality_bias(n: int, seed: int, n_categories: int = 10):
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
    eps = rng.normal(0, 1, n)
    y = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
    x_cat = rng.integers(0, n_categories, size=n).astype(float)
    X = pd.DataFrame({"X1": x1, "X2": x2, "X3": x3, "X_cat": x_cat})
    return X, y, f"cardinality_bias_n_categories_{n_categories}"


def all_null(n: int, seed: int, n_null_features: int = 5):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({f"Xnull{i}": rng.normal(0, 1, n) for i in range(n_null_features)})
    y = rng.normal(0, 1, n)
    return X, y, "all_null"
