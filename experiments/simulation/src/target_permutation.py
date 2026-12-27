"""Target-permutation feature-significance test for XGBoost and LightGBM.

The two model backends use the same data, permutation draws, model seed,
number of permutations, and empirical p-value definition. The observed fit
and every permuted-target fit use the same model random seed so that the
only stochastic quantity deliberately changed by the test is y.

For XGBoost, independent permuted-target fits can be distributed across
multiple CUDA devices. On a two-GPU workstation the default device list is
``cuda:0`` and ``cuda:1``.

The empirical p-value follows the original target-permutation definition

    p_j = sum_b I(T_j^(b) > T_j) / B

using the strict exceedance proportion across the permuted-target fits.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from lightgbm import LGBMClassifier, LGBMRegressor
from xgboost import XGBClassifier, XGBRegressor

ModelName = Literal["xgboost", "lightgbm"]
TaskName = Literal["classification", "regression"]

DEFAULT_N_PERMUTATIONS = 100
PERM_RANDOM_SEED_OFFSET = 123

# The runner can override these values at startup.
XGB_DEVICES = ["cuda:0", "cuda:1"]
XGB_MAX_WORKERS = 2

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
    n_jobs=8,
    tree_method="hist",
    device="cuda:0",
    verbosity=0,
)

DEFAULT_LGBM_PARAMS = dict(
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
    device_type="cpu",
)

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
    n_jobs=8,
    tree_method="hist",
    device="cuda:0",
    verbosity=0,
)

S9_LGBM_PARAMS = dict(
    n_estimators=600,
    max_depth=2,
    num_leaves=4,
    learning_rate=0.03,
    subsample=1.0,
    subsample_freq=0,
    colsample_bytree=1.0,
    min_child_samples=20,
    reg_alpha=0.0,
    reg_lambda=1.0,
    n_jobs=-1,
    deterministic=True,
    force_col_wise=True,
    verbosity=-1,
    device_type="cpu",
)


@dataclass
class TargetPermutationResult:
    model_name: str
    feature_names: list[str]
    observed_importance: pd.Series
    p_values: pd.Series

    def to_frame(self) -> pd.DataFrame:
        return (
            pd.DataFrame(
                {
                    "model": self.model_name,
                    "feature": self.feature_names,
                    "observed_total_gain": [
                        self.observed_importance[f] for f in self.feature_names
                    ],
                    "p_value": [self.p_values[f] for f in self.feature_names],
                }
            )
            .sort_values(["p_value", "feature"], kind="stable")
            .reset_index(drop=True)
        )

    def significant_features(self, alpha: float = 0.05) -> list[str]:
        return [f for f in self.feature_names if self.p_values[f] <= alpha]


def configure_xgboost_parallel(devices: list[str], threads_per_gpu: int = 8) -> None:
    """Configure the CUDA devices used by XGBoost permutation fits."""
    global XGB_DEVICES, XGB_MAX_WORKERS

    clean = [str(d).strip() for d in devices if str(d).strip()]
    if not clean:
        clean = ["cpu"]

    XGB_DEVICES = clean
    XGB_MAX_WORKERS = len(clean) if all(d.startswith("cuda") for d in clean) else 1

    threads = max(1, int(threads_per_gpu))
    DEFAULT_XGB_PARAMS["device"] = clean[0]
    DEFAULT_XGB_PARAMS["n_jobs"] = threads
    S9_XGB_PARAMS["device"] = clean[0]
    S9_XGB_PARAMS["n_jobs"] = threads


def default_params(model_name: ModelName, s9: bool = False) -> dict:
    if model_name == "xgboost":
        return dict(S9_XGB_PARAMS if s9 else DEFAULT_XGB_PARAMS)
    if model_name == "lightgbm":
        return dict(S9_LGBM_PARAMS if s9 else DEFAULT_LGBM_PARAMS)
    raise ValueError("model_name must be 'xgboost' or 'lightgbm'")


def _make_model(model_name: ModelName, task: TaskName, params: dict, seed: int):
    p = dict(params)
    p["random_state"] = seed

    if model_name == "xgboost":
        if task == "classification":
            return XGBClassifier(
                objective="binary:logistic", eval_metric="logloss", **p
            )
        if task == "regression":
            return XGBRegressor(
                objective="reg:squarederror", eval_metric="rmse", **p
            )

    if model_name == "lightgbm":
        if task == "classification":
            return LGBMClassifier(objective="binary", **p)
        if task == "regression":
            return LGBMRegressor(objective="regression", **p)

    raise ValueError("Unsupported model/task combination")


def _extract_total_gain(model_name: ModelName, model, feature_names: list[str]) -> pd.Series:
    if model_name == "xgboost":
        raw = model.get_booster().get_score(importance_type="total_gain")
        values = {
            f: float(raw.get(f, raw.get(f"f{j}", 0.0)))
            for j, f in enumerate(feature_names)
        }
        return pd.Series(values, dtype=float)

    if model_name == "lightgbm":
        values = model.booster_.feature_importance(importance_type="gain")
        return pd.Series(values.astype(float), index=feature_names, dtype=float)

    raise ValueError("Unknown model_name")


def _fit_one_permutation(
    X: pd.DataFrame,
    y_perm: np.ndarray,
    *,
    model_name: ModelName,
    task: TaskName,
    params: dict,
    seed: int,
    feature_names: list[str],
    device: str | None = None,
) -> np.ndarray:
    p = dict(params)
    if model_name == "xgboost" and device is not None:
        p["device"] = device

    model = _make_model(model_name, task, p, seed)
    model.fit(X, y_perm)
    return _extract_total_gain(model_name, model, feature_names).to_numpy()


def target_permutation_test(
    X: pd.DataFrame,
    y,
    *,
    model_name: ModelName,
    task: TaskName,
    params: dict | None = None,
    num_permutations: int = DEFAULT_N_PERMUTATIONS,
    seed: int = 42,
) -> TargetPermutationResult:
    """Run one target-permutation feature-significance test."""
    if not isinstance(X, pd.DataFrame):
        raise TypeError("X must be a pandas DataFrame with named columns")
    if num_permutations < 1:
        raise ValueError("num_permutations must be >= 1")

    feature_names = list(X.columns)
    model_params = default_params(model_name) if params is None else dict(params)

    if model_name == "xgboost":
        observed_params = dict(model_params)
        observed_params["device"] = XGB_DEVICES[0]
    else:
        observed_params = model_params

    observed_model = _make_model(model_name, task, observed_params, seed)
    observed_model.fit(X, y)
    observed = _extract_total_gain(model_name, observed_model, feature_names)

    y_arr = np.asarray(y)
    rng = np.random.default_rng(PERM_RANDOM_SEED_OFFSET + seed)
    y_permutations = [rng.permutation(y_arr) for _ in range(num_permutations)]

    if model_name == "xgboost" and XGB_MAX_WORKERS > 1:
        # Independent target permutations are distributed across the available
        # CUDA devices. Each thread fits its own XGBoost model on one GPU.
        def run_job(item):
            b, y_perm = item
            device = XGB_DEVICES[b % len(XGB_DEVICES)]
            return _fit_one_permutation(
                X,
                y_perm,
                model_name=model_name,
                task=task,
                params=model_params,
                seed=seed,
                feature_names=feature_names,
                device=device,
            )

        with ThreadPoolExecutor(max_workers=XGB_MAX_WORKERS) as executor:
            null_rows = list(executor.map(run_job, enumerate(y_permutations)))
        null = np.vstack(null_rows)
    else:
        null = np.zeros((num_permutations, len(feature_names)), dtype=float)
        for b, y_perm in enumerate(y_permutations):
            null[b, :] = _fit_one_permutation(
                X,
                y_perm,
                model_name=model_name,
                task=task,
                params=model_params,
                seed=seed,
                feature_names=feature_names,
            )

    exceedances = (null > observed.to_numpy()[None, :]).sum(axis=0)
    pvals = exceedances / float(num_permutations)
    p_values = pd.Series(pvals, index=feature_names, dtype=float)

    return TargetPermutationResult(
        model_name=model_name,
        feature_names=feature_names,
        observed_importance=observed,
        p_values=p_values,
    )
