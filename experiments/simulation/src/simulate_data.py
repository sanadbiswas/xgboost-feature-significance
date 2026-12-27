"""
Simulated data generators for the proof-of-concept experiments.

Ported EXACTLY from the uploaded reference package's
xgb_tpt/data_generation.py -- only the code STYLE changed, not the
underlying data-generating processes. Notable differences from this
project's earlier drafts, all carried over deliberately:

  - S2 (binary_nonlinear) draws X2 directly from a LogNormal
    distribution rather than abs(normal)+eps -- a real correction, per
    the reference package's own comment ("CORRECTED S2 ONLY"). This
    correction is NOT applied to S4/S7 (continuous_nonlinear_independent,
    irrelevant_correlated_predictor's nonlinear branch), which
    retain the abs()+eps construction used in the original design -- matching the
    reference package's explicit scoping of the fix to S2 only.
  - X4's correlation with X1/X2/X3 (S6, S7, S8) is built via a
    common-factor construction (X4 = rho*mean(X1,X2,X3) + sqrt(1-rho^2)*noise,
    both standardized), NOT a joint 4-variable covariance matrix. This
    is always mathematically valid for any rho in [-1,1] by
    construction, avoiding the positive-semidefinite validity problem
    this project's earlier direct-covariance approach had at rho=0.9.
  - S9 (weak_effect_beta_independent) uses INDEPENDENT features and an
    all-POSITIVE target equation (Y = X1 + beta*X2 + beta*X3), matching
    what the original neural-network paper's code actually executed
    (the correlated-feature line was commented out there) rather than
    the correlated, sign-flipped version this project had been testing.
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
    """S1 / Table 1: linear X-Y association, binary Y, independent features.
        P(Y=1) = sigmoid(0.8*X1 + 0.6*X2 + 0.7*X3 + eps)
    """
    rng = np.random.default_rng(seed)
    x1, x2, x3, x4, x5 = _standard_normal_5(n, rng)
    eps = rng.normal(0, 1, n)
    eta = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
    y = (expit(eta) > 0.5).astype(int)
    return _df(x1, x2, x3, x4, x5), y, "binary_linear_independent"


def binary_nonlinear(n: int, seed: int):
    """S2 / Table 2: non-linear X-Y association, binary Y, independent
    features. X2 drawn directly from a positive-support LogNormal
    distribution (the corrected approach) instead of abs(normal).
        P(Y=1) = sigmoid(0.8*X1^2 + 0.6*log(X2) + 0.7*sin(X3) + eps)
    """
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0, 1, n)
    x2 = rng.lognormal(mean=0.0, sigma=1.0, size=n)  # corrected
    x3 = rng.normal(0, 1, n)
    x4 = rng.normal(0, 1, n)
    x5 = rng.normal(0, 1, n)
    eps = rng.normal(0, 1, n)
    eta = 0.8 * x1 ** 2 + 0.6 * np.log(x2) + 0.7 * np.sin(x3) + eps
    y = (expit(eta) > 0.5).astype(int)
    return _df(x1, x2, x3, x4, x5), y, "binary_nonlinear_independent"


def continuous_linear_independent(n: int, seed: int):
    """S3: linear X-Y association, continuous Y, independent features.
        Y = 0.8*X1 + 0.6*X2 + 0.7*X3 + eps
    """
    rng = np.random.default_rng(seed)
    x1, x2, x3, x4, x5 = _standard_normal_5(n, rng)
    eps = rng.normal(0, 1, n)
    y = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
    return _df(x1, x2, x3, x4, x5), y, "continuous_linear_independent"


def continuous_nonlinear_independent(n: int, seed: int):
    """S4: non-linear X-Y association, continuous Y, independent
    features. Retains the abs()+eps construction for X2 (only S2
    received the LogNormal correction).
        Y = 0.8*X1^2 + 0.6*log(X2) + 0.7*sin(X3) + eps
    """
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
    """S5 / Table 3 row 3: X1, X2, X3 correlated (0.8/0.6/0.7), linear Y.
        Y = 0.8*X1 + 0.6*X2 + 0.7*X3 + eps
    """
    rng = np.random.default_rng(seed)
    x123 = _corr123(n, rng)
    x1, x2, x3 = x123.T
    x4 = rng.normal(0, 1, n)
    x5 = rng.normal(0, 1, n)
    eps = rng.normal(0, 1, n)
    y = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
    return _df(x1, x2, x3, x4, x5), y, "linear_correlated_X1_X2_X3"


def _x4_from_common_factor(x123, rho, rng):
    """Constructs X4 correlated with X1/X2/X3 at approximately `rho`
    via a common-factor model: X4 = rho*Z + sqrt(1-rho^2)*noise, where
    Z is the standardized mean of X1/X2/X3. Valid for ANY rho in
    [-1, 1] by construction -- no covariance-matrix validity check
    needed, unlike a direct joint covariance matrix approach."""
    z = x123.mean(axis=1)
    z = (z - z.mean()) / z.std(ddof=0)
    e = rng.normal(0, 1, len(z))
    e = (e - e.mean()) / e.std(ddof=0)
    x4 = rho * z + np.sqrt(max(0.0, 1 - rho ** 2)) * e
    return (x4 - x4.mean()) / x4.std(ddof=0)


def irrelevant_correlated_predictor(n: int, seed: int, rho: float = 0.6, nonlinear: bool = False):
    """S6/S7/S8 / Table 3 rows 4-5 and Figure 2a: X4 is a null feature
    (excluded from the Y equation) correlated with X1/X2/X3 at `rho`
    via the common-factor construction above.
        Linear:    Y = 0.8*X1 + 0.6*X2 + 0.7*X3 + eps
        Nonlinear: Y = 0.8*X1^2 + 0.6*log(|X2|+eps) + 0.7*sin(X3) + eps
                   (old abs() style, NOT the S2 LogNormal correction)
    """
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
    """S9 / Figure 2b: X1 dominates X2 and X3 (coefficient 1.0 vs.
    beta), INDEPENDENT features (matching what the original
    neural-network paper's code actually executed), all-positive
    coefficients (no sign flip).
        Y = X1 + beta*X2 + beta*X3 + eps
    """
    rng = np.random.default_rng(seed)
    x1, x2, x3, x4, x5 = _standard_normal_5(n, rng)
    eps = rng.normal(0, 1, n)
    y = x1 + beta * x2 + beta * x3 + eps
    return _df(x1, x2, x3, x4, x5), y, "weak_effect_beta_independent"


# ==========================================================================
# Additional experiments (not in the reference package): cardinality bias,
# false-discovery-rate calibration, and small-sample behavior. Built to
# match this file's conventions (named pandas DataFrame output, same
# np.random.default_rng(seed) usage) for consistency with S1-S9 above.
# ==========================================================================

def cardinality_bias(n: int, seed: int, n_categories: int = 10):
    """A null categorical feature (X_cat) with `n_categories` uniformly
    random labels and NO relationship to Y, alongside X1-X3 which carry
    genuine linear signal. Used to demonstrate that raw Gain is biased
    upward by cardinality while the target-permutation p-value is not.
        Y = 0.8*X1 + 0.6*X2 + 0.7*X3 + eps   (X_cat NOT in this equation)
    """
    rng = np.random.default_rng(seed)
    x1, x2, x3 = rng.normal(0, 1, n), rng.normal(0, 1, n), rng.normal(0, 1, n)
    eps = rng.normal(0, 1, n)
    y = 0.8 * x1 + 0.6 * x2 + 0.7 * x3 + eps
    x_cat = rng.integers(0, n_categories, size=n).astype(float)
    X = pd.DataFrame({"X1": x1, "X2": x2, "X3": x3, "X_cat": x_cat})
    return X, y, f"cardinality_bias_n_categories_{n_categories}"


def all_null(n: int, seed: int, n_null_features: int = 5):
    """Every feature is pure noise, independent of Y by construction --
    used for the false-discovery-rate calibration check."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame({
        f"Xnull{i}": rng.normal(0, 1, n) for i in range(n_null_features)
    })
    y = rng.normal(0, 1, n)
    return X, y, "all_null"
