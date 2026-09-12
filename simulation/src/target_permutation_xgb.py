"""
Target Permutation Test for Feature Significance in XGBoost.

Modeling setup ported EXACTLY from the uploaded reference package
(xgboost_target_permutation_modular_10run_S9_updated), specifically its
xgb_tpt/config.py, xgb_tpt/models.py, xgb_tpt/importance.py, and
xgb_tpt/permutation_test.py -- only the code STYLE has changed (back to
this project's earlier flat-function style), not the underlying setup.

Key things carried over exactly:
  - Default XGBoost hyperparameters: n_estimators=300, max_depth=3,
    learning_rate=0.05, subsample=0.8, colsample_bytree=0.8,
    min_child_weight=1.0, gamma=0.0, reg_alpha=0.0, reg_lambda=1.0,
    tree_method="hist" (NOT the n_estimators=400/max_depth=4/subsample=0.9
    setup used in this project's earlier drafts).
  - N_PERMUTATIONS=100 (not 200).
  - Feature importance is extracted by NAME (X requires named pandas
    columns), with a fallback to XGBoost's generic f0/f1/... naming --
    matching the reference package's more robust extract_importance,
    rather than this project's earlier index-parsing approach.
  - Final-paper seed rule: the observed model and every permuted model use
    the SAME fixed model random_state, so only the target vector changes.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from dataclasses import dataclass
from xgboost import XGBClassifier, XGBRegressor

DEFAULT_XGB_PARAMS = dict(
    n_estimators=300,
    max_depth=3,
    learning_rate=0.05,
    subsample=0.8,
    colsample_bytree=0.8,
    min_child_weight=1.0,
    gamma=0.0,
    reg_alpha=0.0,
    reg_lambda=1.0,
    n_jobs=-1,
    tree_method="hist",
    verbosity=0,
)

N_PERMUTATIONS = 100
PERM_RANDOM_SEED = 123


@dataclass
class TargetPermutationResult:
    feature_names: list
    observed_gain: pd.Series
    p_values: pd.Series

    def to_frame(self) -> pd.DataFrame:
        df = pd.DataFrame({
            "feature": self.feature_names,
            "observed_total_gain": [self.observed_gain[f] for f in self.feature_names],
            "p_value": [self.p_values[f] for f in self.feature_names],
        })
        return df.sort_values("p_value", kind="stable").reset_index(drop=True)

    def significant_features(self, alpha: float = 0.10) -> list:
        return [f for f in self.feature_names if self.p_values[f] <= alpha]


def _make_model(task: str, params: dict, seed: int):
    common = dict(params)
    common["random_state"] = seed
    if task == "classification":
        return XGBClassifier(objective="binary:logistic", eval_metric="logloss", **common)
    if task == "regression":
        return XGBRegressor(objective="reg:squarederror", eval_metric="rmse", **common)
    raise ValueError("task must be 'classification' or 'regression'")


def _extract_importance(model, feature_names: list, importance_type: str = "total_gain") -> pd.Series:
    raw = model.get_booster().get_score(importance_type=importance_type)
    vals = {}
    for j, f in enumerate(feature_names):
        vals[f] = float(raw.get(f, raw.get(f"f{j}", 0.0)))
    return pd.Series(vals, dtype=float)


def target_permutation_test(
    X: pd.DataFrame,
    y,
    task: str = "classification",
    params: dict = None,
    num_permutations: int = N_PERMUTATIONS,
    seed: int = 42,
) -> TargetPermutationResult:
    params = params or DEFAULT_XGB_PARAMS
    feature_names = list(X.columns)

    model = _make_model(task, params, seed)
    model.fit(X, y)
    observed = _extract_importance(model, feature_names)

    rng = np.random.default_rng(PERM_RANDOM_SEED + seed)
    null = np.zeros((num_permutations, len(feature_names)), dtype=float)
    y = np.asarray(y)

    for b in range(num_permutations):
        y_perm = rng.permutation(y)
        m = _make_model(task, params, seed)
        m.fit(X, y_perm)
        null[b, :] = _extract_importance(m, feature_names).to_numpy()

    p_values = pd.Series(
        {f: float(np.mean(null[:, j] > observed[f])) for j, f in enumerate(feature_names)}
    )

    return TargetPermutationResult(feature_names=feature_names, observed_gain=observed, p_values=p_values)


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    n = 5000
    X = pd.DataFrame({f"X{i+1}": rng.normal(0, 1, n) for i in range(5)})
    eps = rng.normal(0, 1, n)
    eta = 0.8 * X["X1"] + 0.6 * X["X2"] + 0.7 * X["X3"] + eps
    y = (1 / (1 + np.exp(-eta)) > 0.5).astype(int)

    result = target_permutation_test(X, y, task="classification", seed=42)
    print(result.to_frame())
