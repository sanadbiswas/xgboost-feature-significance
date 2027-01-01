"""Target-permutation significance test for gradient-boosting feature importance.

The test asks, for every feature j: is the observed importance T_j larger than
the importance the same model assigns to that feature when the link between
X and y has been destroyed?

Procedure
---------
1. Fit the model on (X, y) and record each feature's Total Gain, T_j.
2. Shuffle y (X is left untouched), refit the identical model, and record the
   Total Gain again. Repeat B times to obtain a null distribution per feature.
3. Report the share of null values that are at least as large as the observed one.

Only y changes between the observed fit and the permuted fits: the
hyperparameters and the model random seed are held fixed.

What the p-value does and does not mean
---------------------------------------
The null hypothesis is "y is independent of X as a whole". A small p-value says
the feature's importance is unusually large relative to that null. It is not a
test of a feature's unique contribution given the other features, and it is not
evidence of a causal effect. A noise feature that is strongly correlated with
real predictors can be flagged (see the rho = 0.9 simulation in the paper).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike

Backend = Literal["xgboost", "lightgbm"]
Task = Literal["auto", "classification", "regression"]
Correction = Literal["none", "plus_one"]

#: Offset added to ``random_state`` to seed the permutation draws (paper setting).
PERMUTATION_SEED_OFFSET = 123

#: Significance-model settings used in the paper's simulation study.
DEFAULT_XGB_PARAMS: dict = dict(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1.0,
    gamma=0.0,
    reg_alpha=0.0,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=-1,
    verbosity=0,
)

DEFAULT_LGBM_PARAMS: dict = dict(
    n_estimators=300,
    max_depth=3,
    num_leaves=7,
    learning_rate=0.05,
    subsample=0.8,
    subsample_freq=1,
    colsample_bytree=0.8,
    min_child_samples=20,
    reg_alpha=0.0,
    reg_lambda=1.0,
    n_jobs=-1,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
)

#: Significance-model settings used in the paper's real-data study (with B = 200).
REAL_DATA_XGB_PARAMS: dict = dict(
    n_estimators=500,
    max_depth=2,
    learning_rate=0.03,
    subsample=1.0,
    colsample_bytree=1.0,
    min_child_weight=5.0,
    gamma=0.05,
    reg_alpha=0.05,
    reg_lambda=1.0,
    tree_method="hist",
    n_jobs=-1,
    verbosity=0,
)


def default_params(backend: Backend) -> dict:
    """Return a copy of the default significance-model parameters."""
    if backend == "xgboost":
        return dict(DEFAULT_XGB_PARAMS)
    if backend == "lightgbm":
        return dict(DEFAULT_LGBM_PARAMS)
    raise ValueError("backend must be 'xgboost' or 'lightgbm'")


def infer_task(y: ArrayLike) -> str:
    """Guess the task from the target: few distinct or non-numeric values -> classification."""
    s = pd.Series(np.asarray(y).ravel())
    if s.dtype == bool or not pd.api.types.is_numeric_dtype(s):
        return "classification"
    n_unique = s.nunique(dropna=True)
    if pd.api.types.is_integer_dtype(s) and n_unique <= 20:
        return "classification"
    if n_unique <= 2:
        return "classification"
    return "regression"


def empirical_p_values(observed: np.ndarray, null: np.ndarray, correction: Correction = "none") -> np.ndarray:
    """Compute per-feature p-values from observed statistics and a (B, p) null array.

    ``"none"``      p = #{null >= observed} / B
    ``"plus_one"``  p = (#{null >= observed} + 1) / (B + 1)

    Ties count against the feature. This matters for a feature that the observed
    model never splits on: its gain is 0, every null value is at least 0, so p = 1.
    Version 1.0.0 used a strict ``>``, which gave p = 0 to a feature that was never
    used in any fit.

    The plus-one form can never return exactly zero and is the standard
    finite-sample-valid permutation p-value. Use it when p-values feed a
    multiple-testing procedure.
    """
    observed = np.asarray(observed, dtype=float)
    null = np.asarray(null, dtype=float)
    if null.ndim != 2 or null.shape[1] != observed.shape[0]:
        raise ValueError("null must have shape (n_permutations, n_features)")
    exceed = (null >= observed[None, :]).sum(axis=0)
    b = null.shape[0]
    if correction == "none":
        return exceed / float(b)
    if correction == "plus_one":
        return (exceed + 1.0) / (b + 1.0)
    raise ValueError("correction must be 'none' or 'plus_one'")


@dataclass
class TargetPermutationResult:
    """Output of :func:`target_permutation_test`."""

    backend: str
    task: str
    feature_names: list[str]
    observed_importance: pd.Series
    p_values: pd.Series
    null_importance: np.ndarray = field(repr=False)
    n_permutations: int = 0
    correction: str = "none"
    params: dict = field(default_factory=dict, repr=False)

    def to_frame(self) -> pd.DataFrame:
        """Return one row per feature, most significant first."""
        null_mean = self.null_importance.mean(axis=0)
        frame = pd.DataFrame(
            {
                "feature": self.feature_names,
                "observed_total_gain": self.observed_importance.to_numpy(),
                "null_mean_total_gain": null_mean,
                "null_q95_total_gain": np.quantile(self.null_importance, 0.95, axis=0),
                "p_value": self.p_values.to_numpy(),
            }
        )
        return frame.sort_values(
            ["p_value", "observed_total_gain"], ascending=[True, False], kind="stable"
        ).reset_index(drop=True)

    def selected_features(self, alpha: float = 0.05) -> list[str]:
        """Return the features with p <= alpha, in their original column order."""
        return [f for f in self.feature_names if self.p_values[f] <= alpha]

    # Backwards-compatible name used by the experiment scripts.
    significant_features = selected_features

    def recompute_p_values(self, correction: Correction) -> pd.Series:
        """Return p-values under another correction, from the stored null (no refitting)."""
        values = empirical_p_values(self.observed_importance.to_numpy(), self.null_importance, correction)
        return pd.Series(values, index=self.feature_names, dtype=float)


def _prepare_xy(
    X: pd.DataFrame | ArrayLike, y: ArrayLike, task: Task
) -> tuple[pd.DataFrame, np.ndarray, str]:
    """Return X as a DataFrame with text column names, the encoded target and the task."""
    if not isinstance(X, pd.DataFrame):
        X = pd.DataFrame(np.asarray(X))
        X.columns = [f"f{j}" for j in range(X.shape[1])]
    else:
        X = X.copy()
        X.columns = [str(c) for c in X.columns]
    if X.columns.duplicated().any():
        raise ValueError("X has duplicate column names")

    y_arr = np.asarray(y).ravel()
    if len(y_arr) != len(X):
        raise ValueError("X and y have different numbers of rows")
    if pd.isna(pd.Series(y_arr)).any():
        raise ValueError("y contains missing values")

    resolved = infer_task(y_arr) if task == "auto" else task
    if resolved not in ("classification", "regression"):
        raise ValueError("task must be 'auto', 'classification' or 'regression'")
    if resolved == "classification":
        # Encode labels as 0..K-1, which both backends expect.
        _, y_arr = np.unique(y_arr, return_inverse=True)
    else:
        y_arr = y_arr.astype(float)
    return X, y_arr, resolved


def _make_model(backend: Backend, task: str, params: dict, seed: int, X: pd.DataFrame) -> Any:  # noqa: ANN401
    """Build an unfitted scikit-learn style model for the chosen backend and task."""
    p = dict(params)
    p["random_state"] = seed
    if backend == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        if any(isinstance(t, pd.CategoricalDtype) for t in X.dtypes):
            p.setdefault("enable_categorical", True)
        # The objective is left to XGBoost: binary:logistic for two classes,
        # multi:softprob for more, reg:squarederror for regression.
        return XGBClassifier(**p) if task == "classification" else XGBRegressor(**p)
    if backend == "lightgbm":
        from lightgbm import LGBMClassifier, LGBMRegressor

        return LGBMClassifier(**p) if task == "classification" else LGBMRegressor(**p)
    raise ValueError("backend must be 'xgboost' or 'lightgbm'")


def _total_gain(backend: Backend, model: Any, feature_names: list[str]) -> np.ndarray:  # noqa: ANN401
    """Read the Total Gain of every feature from a fitted model."""
    if backend == "xgboost":
        raw = model.get_booster().get_score(importance_type="total_gain")
        # Features that are never used in a split are absent from the dict: gain 0.
        return np.array([float(raw.get(f, raw.get(f"f{j}", 0.0))) for j, f in enumerate(feature_names)])
    values = model.booster_.feature_importance(importance_type="gain")
    return np.asarray(values, dtype=float)


def target_permutation_test(
    X: pd.DataFrame | ArrayLike,
    y: ArrayLike,
    *,
    task: Task = "auto",
    backend: Backend = "xgboost",
    params: dict | None = None,
    n_permutations: int = 200,
    correction: Correction = "none",
    random_state: int = 42,
    verbose: bool = False,
) -> TargetPermutationResult:
    """Compute empirical p-values for Total Gain feature importance.

    Parameters
    ----------
    X : DataFrame or array of shape (n_samples, n_features)
        Predictors. Run this on training data only, so the test set stays untouched.
    y : array-like of shape (n_samples,)
        Target. Class labels of any type, or a numeric response.
    task : {"auto", "classification", "regression"}
        "auto" infers the task from ``y``, see :func:`infer_task`.
    backend : {"xgboost", "lightgbm"}
        Library that fits the significance model.
    params : dict, optional
        Significance-model hyperparameters. Defaults to the paper's simulation
        settings. They are used unchanged for the observed and all permuted fits.
    n_permutations : int
        Number of target permutations B. The smallest non-zero p-value is 1/B,
        so use at least 100; the paper uses 100 (simulation) and 200 (real data).
    correction : {"none", "plus_one"}
        p-value rule, see :func:`empirical_p_values`. Ties count against the feature.
    random_state : int
        Seeds the model and (with a fixed offset) the permutation draws.
    verbose : bool
        Print progress every 10% of the permutations.

    Returns
    -------
    TargetPermutationResult

    Notes
    -----
    Cost is (B + 1) model fits. Runtime grows linearly in B.

    """
    if n_permutations < 1:
        raise ValueError("n_permutations must be >= 1")
    X, y_arr, task_resolved = _prepare_xy(X, y, task)
    feature_names = list(X.columns)
    model_params = default_params(backend) if params is None else dict(params)

    def fit_gain(target: np.ndarray) -> np.ndarray:
        model = _make_model(backend, task_resolved, model_params, random_state, X)
        model.fit(X, target)
        return _total_gain(backend, model, feature_names)

    observed = fit_gain(y_arr)

    rng = np.random.default_rng(PERMUTATION_SEED_OFFSET + random_state)
    null = np.zeros((n_permutations, len(feature_names)), dtype=float)
    step = max(1, n_permutations // 10)
    for b in range(n_permutations):
        null[b, :] = fit_gain(rng.permutation(y_arr))
        if verbose and ((b + 1) % step == 0 or b + 1 == n_permutations):
            print(f"permutation {b + 1}/{n_permutations}", flush=True)

    p_values = empirical_p_values(observed, null, correction)
    return TargetPermutationResult(
        backend=backend,
        task=task_resolved,
        feature_names=feature_names,
        observed_importance=pd.Series(observed, index=feature_names, dtype=float),
        p_values=pd.Series(p_values, index=feature_names, dtype=float),
        null_importance=null,
        n_permutations=n_permutations,
        correction=correction,
        params=model_params,
    )
