from __future__ import annotations

from pathlib import Path
import time
import json
import numpy as np
import pandas as pd
import torch

from config import (
    SEED,
    ALPHA_LEVELS,
    N_PERMUTATIONS,
    N_TRIALS,
    PREDICTIVE_SAMPLE_CAP,
)
from data_utils import (
    load_openml_dataset,
    prepare_target,
    sample_rows,
    split_60_20_20,
    TabularPreprocessor,
    safe_name,
)
from xgb_significance import run_xgb_target_permutation, select_features
from tree_models import tune_xgboost, tune_xgboost_params, fit_xgboost_from_params, tune_lightgbm
from dnn_tf import tune_dnn, predict_dnn
from tabnet_model import tune_tabnet, predict_tabnet
from tabtransformer_torch import tune_tabtransformer, predict_tabtransformer
from node_torch import tune_node, predict_node
from metrics import classification_metrics, regression_metrics


def evaluate_prediction(task, y_test, pred):
    if task == "classification":
        return classification_metrics(y_test, pred)
    return regression_metrics(y_test, pred)


def run_dataset(dataset_name, data_id, task, output_dir, n_permutations=N_PERMUTATIONS, n_trials=N_TRIALS, alpha_levels=ALPHA_LEVELS, seed=SEED, predictive_sample_cap=PREDICTIVE_SAMPLE_CAP, node_fast_check=False):
    out = Path(output_dir)
    folder = out / safe_name(dataset_name)
    folder.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 100)
    print(f"{dataset_name} | {task}")
    print("=" * 100)

    ds, X, y_raw = load_openml_dataset(data_id)
    X, y, label_encoder, n_classes = prepare_target(X, y_raw, task)
    X, y = sample_rows(X, y, task, predictive_sample_cap, seed=seed)

    X_train_raw, X_val_raw, X_test_raw, y_train, y_val, y_test = split_60_20_20(X, y, task, seed=seed)

    prep = TabularPreprocessor().fit(X_train_raw)
    X_train = prep.transform(X_train_raw)
    X_val = prep.transform(X_val_raw)
    X_test = prep.transform(X_test_raw)

    y_train = np.asarray(y_train)
    y_val = np.asarray(y_val)
    y_test = np.asarray(y_test)

    print(f"OpenML: {ds.name} ({ds.dataset_id})")
    print(f"Rows used={len(X):,}, features={X.shape[1]}")
    print(f"Train={len(X_train):,}, Val={len(X_val):,}, Test={len(X_test):,}")

    xgb_device = "cuda" if torch.cuda.is_available() else "cpu"

    print("Step 1A: tune XGBoost for the significance test")
    significance_xgb_params, significance_xgb_val_score = tune_xgboost_params(
        np.asarray(X_train, dtype=np.float32), y_train,
        np.asarray(X_val, dtype=np.float32), y_val,
        task, n_classes, n_trials, seed, xgb_device,
    )

    with open(folder / "significance_xgb_tuning.json", "w") as f:
        json.dump({
            "best_params": significance_xgb_params,
            "best_validation_score": float(significance_xgb_val_score),
            "tuning_data": "train/validation",
            "permutation_data": "full training set",
            "fixed_model_seed": int(seed),
        }, f, indent=2)

    X_perm = X_train.reset_index(drop=True)
    y_perm = y_train.copy()

    print(f"Permutation rows={len(X_perm):,} (FULL TRAINING SET)")
    print(f"XGBoost device={xgb_device}")
    print("Step 1B: XGBoost target permutation")

    pvalues, null = run_xgb_target_permutation(
        X=X_perm, y=y_perm, task=task,
        tuned_params=significance_xgb_params,
        n_classes=n_classes,
        n_permutations=n_permutations,
        seed=seed,
        device=xgb_device,
    )

    pvalues.to_csv(folder / "feature_pvalues.csv", index=False)
    np.save(folder / "null_total_gain.npy", null)

    feature_rows = []
    feature_sets = {}
    for alpha in alpha_levels:
        selected = select_features(pvalues, list(X_train.columns), alpha)
        feature_sets[alpha] = selected
        feature_rows.append({
            "alpha": alpha,
            "n_features": len(selected),
            "selected_features": "|".join(selected),
        })
        print(f"alpha={alpha:.2f}: {len(selected)} features")

    pd.DataFrame(feature_rows).to_csv(folder / "feature_sets.csv", index=False)

    rows = []
    params_out = {}

    for alpha in alpha_levels:
        selected = feature_sets[alpha]
        Xtr = np.asarray(X_train[selected], dtype=np.float32)
        Xva = np.asarray(X_val[selected], dtype=np.float32)
        Xte = np.asarray(X_test[selected], dtype=np.float32)

        print("\n" + "-" * 80)
        print(f"Alpha {alpha:.2f} | {len(selected)} features")
        print("-" * 80)

        print("  XGBoost")
        t0 = time.time()
        if float(alpha) >= 1.0:
            params = significance_xgb_params
            val_score = significance_xgb_val_score
            model = fit_xgboost_from_params(Xtr, y_train, params, task, n_classes, seed, xgb_device)
        else:
            model, params, val_score = tune_xgboost(Xtr, y_train, Xva, y_val, task, n_classes, n_trials, seed, xgb_device)
        pred = model.predict_proba(Xte) if task == "classification" else model.predict(Xte)
        met = evaluate_prediction(task, y_test, pred)
        rows.append({"dataset": dataset_name, "task": task, "alpha": alpha, "n_features": len(selected), "model": "XGBoost", **met, "seconds": time.time() - t0})
        params_out[f"alpha_{alpha}_XGBoost"] = {"best_params": params, "best_validation_score": float(val_score)}

        print("  LightGBM")
        t0 = time.time()
        model, params, val_score = tune_lightgbm(Xtr, y_train, Xva, y_val, task, n_classes, n_trials, seed)
        pred = model.predict_proba(Xte) if task == "classification" else model.predict(Xte)
        met = evaluate_prediction(task, y_test, pred)
        rows.append({"dataset": dataset_name, "task": task, "alpha": alpha, "n_features": len(selected), "model": "LightGBM", **met, "seconds": time.time() - t0})
        params_out[f"alpha_{alpha}_LightGBM"] = {"best_params": params, "best_validation_score": float(val_score), "subsample_freq": 1}

        print("  DNN")
        t0 = time.time()
        model, params, val_score, y_scaler = tune_dnn(Xtr, y_train, Xva, y_val, task, n_classes, n_trials, seed)
        pred = predict_dnn(model, Xte, task, n_classes, y_scaler)
        met = evaluate_prediction(task, y_test, pred)
        rows.append({"dataset": dataset_name, "task": task, "alpha": alpha, "n_features": len(selected), "model": "DNN", **met, "seconds": time.time() - t0})
        params_out[f"alpha_{alpha}_DNN"] = {"best_params": params, "best_validation_score": float(val_score)}

        print("  TabNet")
        t0 = time.time()
        model, params, val_score, y_scaler = tune_tabnet(Xtr, y_train, Xva, y_val, task, n_classes, n_trials, seed)
        pred = predict_tabnet(model, Xte, task, n_classes, y_scaler)
        met = evaluate_prediction(task, y_test, pred)
        rows.append({"dataset": dataset_name, "task": task, "alpha": alpha, "n_features": len(selected), "model": "TabNet", **met, "seconds": time.time() - t0})
        params_out[f"alpha_{alpha}_TabNet"] = {"best_params": params, "best_validation_score": float(val_score)}

        print("  TabTransformer")
        t0 = time.time()
        model, device, params, val_score, y_scaler = tune_tabtransformer(Xtr, y_train, Xva, y_val, task, n_classes, n_trials, seed)
        pred = predict_tabtransformer(model, device, Xte, task, n_classes, y_scaler)
        met = evaluate_prediction(task, y_test, pred)
        rows.append({"dataset": dataset_name, "task": task, "alpha": alpha, "n_features": len(selected), "model": "TabTransformer", **met, "seconds": time.time() - t0})
        params_out[f"alpha_{alpha}_TabTransformer"] = {"best_params": params, "best_validation_score": float(val_score)}

        print("  NODE")
        t0 = time.time()
        if node_fast_check:
            model, device, params, val_score, y_scaler = tune_node(Xtr, y_train, Xva, y_val, task, n_classes, n_trials, seed, n_trees_range=(10, 40), depth_range=(2, 6))
        else:
            model, device, params, val_score, y_scaler = tune_node(Xtr, y_train, Xva, y_val, task, n_classes, n_trials, seed)
        pred = predict_node(model, device, Xte, task, n_classes, y_scaler)
        met = evaluate_prediction(task, y_test, pred)
        rows.append({"dataset": dataset_name, "task": task, "alpha": alpha, "n_features": len(selected), "model": "NODE", **met, "seconds": time.time() - t0})
        params_out[f"alpha_{alpha}_NODE"] = {"best_params": params, "best_validation_score": float(val_score)}

        pd.DataFrame(rows).to_csv(folder / "results_partial.csv", index=False)
        with open(folder / "best_params_partial.json", "w") as f:
            json.dump(params_out, f, indent=2)

    results = pd.DataFrame(rows)
    results.to_csv(folder / "results.csv", index=False)
    with open(folder / "best_params.json", "w") as f:
        json.dump(params_out, f, indent=2)

    with open(folder / "metadata.json", "w") as f:
        json.dump({
            "dataset": dataset_name,
            "openml_id": int(data_id),
            "openml_name": ds.name,
            "target_attribute": ds.default_target_attribute,
            "task": task,
            "rows_used": int(len(X)),
            "n_features_loaded": int(X.shape[1]),
            "split": "60/20/20",
            "n_permutations": int(n_permutations),
            "n_trials": int(n_trials),
            "permutation_rows": int(len(X_perm)),
            "permutation_uses_full_training_set": True,
            "significance_uses_tuned_xgboost_params": True,
            "same_model_seed_for_observed_and_permutations": True,
            "xgb_significance_seed": int(seed),
            "alpha_levels": list(alpha_levels),
            "predictive_sample_cap": predictive_sample_cap,
            "final_training_protocol": "model weights on training set only; validation for hyperparameter selection/early stopping; test untouched",
            "lightgbm_subsample_freq": 1,
            "node_fast_check": bool(node_fast_check),
        }, f, indent=2)

    (folder / "COMPLETE.txt").write_text("PASS\n")
    return results


def run_task(task, registry, output_dir, **kwargs):
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    frames = []
    summary = []
    for name, data_id in registry.items():
        try:
            df = run_dataset(name, data_id, task, output_dir, **kwargs)
            frames.append(df)
            summary.append({"dataset": name, "openml_id": data_id, "task": task, "status": "PASS", "n_rows": len(df)})
        except Exception as e:
            print("ERROR:", name, repr(e))
            summary.append({"dataset": name, "openml_id": data_id, "task": task, "status": "FAIL", "error": repr(e)})
        pd.DataFrame(summary).to_csv(out / f"{task}_summary.csv", index=False)
        if frames:
            pd.concat(frames, ignore_index=True).to_csv(out / f"{task}_all_results_partial.csv", index=False)
    all_results = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    all_results.to_csv(out / f"{task}_all_results.csv", index=False)
    return pd.DataFrame(summary), all_results
