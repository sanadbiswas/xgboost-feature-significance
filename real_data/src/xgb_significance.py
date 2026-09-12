from __future__ import annotations

import numpy as np
import pandas as pd
import xgboost as xgb


def make_xgb(task, n_classes=None, seed=42, device="cpu", **params):
    common = dict(tree_method="hist", device=device, random_state=seed, n_jobs=-1, verbosity=0)
    common.update(params)
    if task == "classification":
        if n_classes == 2:
            common["objective"] = "binary:logistic"
            common["eval_metric"] = "auc"
        else:
            common["objective"] = "multi:softprob"
            common["eval_metric"] = "mlogloss"
            common["num_class"] = int(n_classes)
        return xgb.XGBClassifier(**common)
    common["objective"] = "reg:squarederror"
    common["eval_metric"] = "rmse"
    return xgb.XGBRegressor(**common)


def total_gain(model, feature_names):
    score = model.get_booster().get_score(importance_type="total_gain")
    return np.array([float(score.get(str(feature), 0.0)) for feature in feature_names], dtype=float)


def run_xgb_target_permutation(X, y, task, tuned_params, n_classes=None, n_permutations=200, seed=42, device="cpu"):
    if tuned_params is None:
        raise ValueError("tuned_params must be supplied after XGBoost tuning.")
    X = X.reset_index(drop=True)
    y = np.asarray(y)
    feature_names = list(X.columns)
    observed_model = make_xgb(task=task, n_classes=n_classes, seed=seed, device=device, **tuned_params)
    observed_model.fit(X, y)
    observed = total_gain(observed_model, feature_names)
    null = np.zeros((n_permutations, len(feature_names)), dtype=float)
    rng = np.random.default_rng(seed + 1000)
    for b in range(n_permutations):
        y_perm = rng.permutation(y)
        perm_model = make_xgb(task=task, n_classes=n_classes, seed=seed, device=device, **tuned_params)
        perm_model.fit(X, y_perm)
        null[b] = total_gain(perm_model, feature_names)
        if b == 0 or (b + 1) % 10 == 0 or (b + 1) == n_permutations:
            print(f"    permutation {b+1}/{n_permutations}")
    p_values = np.mean(null > observed[None, :], axis=0)
    results = pd.DataFrame({
        "feature": feature_names,
        "observed_total_gain": observed,
        "mean_null_total_gain": null.mean(axis=0),
        "p_value": p_values,
    }).sort_values(["p_value", "observed_total_gain"], ascending=[True, False]).reset_index(drop=True)
    return results, null


def select_features(pvalues, all_features, alpha):
    if alpha >= 1.0:
        return list(all_features)
    selected = pvalues.loc[pvalues["p_value"] <= alpha, "feature"].tolist()
    if not selected:
        selected = [pvalues.iloc[0]["feature"]]
    return selected
