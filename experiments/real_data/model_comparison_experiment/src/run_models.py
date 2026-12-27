#!/usr/bin/env python
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from config import (
    ALPHAS, DATASETS, MODEL_NAMES, N_TRIALS, SMOKE_TRIALS,
    MAX_EPOCHS, PATIENCE, SMOKE_MAX_EPOCHS, SMOKE_PATIENCE, SMOKE_SAMPLE_CAP, SEED,
)
from data_utils import (
    find_feature_results_root, load_selected_subsets, normalize_name,
    prepare_dataset, safe_slug,
)
from tree_models import tune_and_evaluate_tree_model


def parse_args():
    p = argparse.ArgumentParser(
        description="Evaluate predictive models on the XGBoost-selected feature subsets."
    )
    scope = p.add_mutually_exclusive_group()
    scope.add_argument("--classification", action="store_true")
    scope.add_argument("--regression", action="store_true")
    scope.add_argument("--both", action="store_true")
    p.add_argument("--dataset", type=str, default=None)
    p.add_argument("--models", nargs="+", default=None,
                   help="lightgbm catboost random_forest tabm tabtransformer")
    p.add_argument("--device", type=str, default="cpu",
                   help="cpu, cuda:0, or cuda:1")
    p.add_argument("--trials", type=int, default=N_TRIALS)
    p.add_argument("--cpu-threads", type=int, default=None)
    p.add_argument("--feature-results", type=str, default=None,
                   help="Path to the completed XGBoost real_data_results folder.")
    p.add_argument("--output", type=str, default="model_comparison_results")
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--overwrite", action="store_true")
    p.add_argument("--list", action="store_true")
    p.add_argument("--combine", action="store_true",
                   help="Combine completed model CSV files and exit.")
    return p.parse_args()


def resolve_models(raw):
    if not raw:
        raise ValueError("Use --models to choose one or more models.")
    out = []
    for item in raw:
        key = item.strip().lower().replace("-", "_").replace(" ", "_")
        if key == "randomforest":
            key = "random_forest"
        if key not in MODEL_NAMES:
            raise ValueError(f"Unknown model: {item}")
        canonical = MODEL_NAMES[key]
        if canonical not in out:
            out.append(canonical)
    return out


def resolve_specs(args):
    specs = list(DATASETS)
    if args.dataset:
        wanted = normalize_name(args.dataset)
        hits = [d for d in specs if normalize_name(d.name) == wanted]
        if not hits:
            raise ValueError(f"Unknown dataset: {args.dataset}")
        specs = hits
    elif args.classification:
        specs = [d for d in specs if d.task == "classification"]
    elif args.regression:
        specs = [d for d in specs if d.task == "regression"]
    return specs


def model_slug(name):
    return name.lower().replace(" ", "_")


def subset_signature(features):
    return hashlib.sha1("|||".join(features).encode("utf-8")).hexdigest()[:12]


def check_device(model, device):
    if model in ("LightGBM", "CatBoost", "Random Forest"):
        if device != "cpu":
            raise ValueError(f"{model} is configured for CPU in this experiment. Use --device cpu.")
        return
    if not device.startswith("cuda:"):
        raise ValueError(f"{model} is configured for GPU. Use --device cuda:0 or cuda:1.")
    import torch
    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is not available to PyTorch.")
    index = int(device.split(":", 1)[1])
    if index >= torch.cuda.device_count():
        raise RuntimeError(
            f"Requested {device}, but only {torch.cuda.device_count()} CUDA device(s) are visible."
        )
    print(f"GPU: {device} | {torch.cuda.get_device_name(index)}")


def atomic_csv(df, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    df.to_csv(tmp, index=False)
    os.replace(tmp, path)


def flatten_result(model, spec, alpha, features, signature, result, reused=False):
    row = {
        "dataset": spec.name,
        "task": spec.task,
        "openml_id": spec.openml_id,
        "model": model,
        "alpha": float(alpha),
        "n_selected_features": len(features),
        "subset_signature": signature,
        "subset_reused": bool(reused),
        "validation_score": result["validation_score"],
        "runtime_seconds": result["runtime_seconds"],
        "status": "completed",
    }
    row.update({f"test_{k}": v for k, v in result["metrics"].items()})
    if "final_epochs" in result:
        row["final_epochs"] = result["final_epochs"]
    return row


def load_existing(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path)
    except Exception:
        return pd.DataFrame()


def enrich_result_table(df):
    if df.empty:
        return df

    out = df.copy()
    out["feature_reduction_percent"] = np.nan
    out["test_roc_auc_change_vs_all"] = np.nan
    out["test_r2_change_vs_all"] = np.nan

    # Baselines are model-specific: every model is compared with its own
    # all-feature (alpha = 1.00) result on the same dataset.
    model_col = out["model"] if "model" in out.columns else pd.Series("", index=out.index)
    keys = pd.DataFrame({"dataset": out["dataset"], "model": model_col}).dropna().drop_duplicates()
    for dataset, model_name in keys.itertuples(index=False):
        mask = (out["dataset"] == dataset) & (model_col == model_name)
        block = out.loc[mask]
        baseline = block[np.isclose(block["alpha"].astype(float), 1.0)]
        if baseline.empty:
            continue

        n_all = float(baseline.iloc[0]["n_selected_features"])
        if n_all > 0:
            out.loc[mask, "feature_reduction_percent"] = (
                100.0 * (n_all - out.loc[mask, "n_selected_features"].astype(float)) / n_all
            )

        task = str(baseline.iloc[0]["task"])
        if task == "classification" and "test_roc_auc" in out.columns:
            base = baseline.iloc[0].get("test_roc_auc", np.nan)
            if pd.notna(base):
                out.loc[mask, "test_roc_auc_change_vs_all"] = (
                    out.loc[mask, "test_roc_auc"].astype(float) - float(base)
                )
        elif task == "regression" and "test_r2" in out.columns:
            base = baseline.iloc[0].get("test_r2", np.nan)
            if pd.notna(base):
                out.loc[mask, "test_r2_change_vs_all"] = (
                    out.loc[mask, "test_r2"].astype(float) - float(base)
                )

    return out


def save_result_tables(rows, result_file, output_root, model):
    df = enrich_result_table(pd.DataFrame(rows))
    atomic_csv(df, result_file)

    if df.empty:
        return

    for dataset in df["dataset"].dropna().unique():
        dataset_df = (
            df[df["dataset"] == dataset]
            .sort_values("alpha", ascending=False)
            .reset_index(drop=True)
        )
        dataset_dir = output_root / model_slug(model) / safe_slug(dataset)
        atomic_csv(dataset_df, dataset_dir / "alpha_results.csv")


def save_best_params(output_root, model, spec, signature, result):
    d = output_root / model_slug(model) / safe_slug(spec.name)
    d.mkdir(parents=True, exist_ok=True)
    payload = {
        "dataset": spec.name,
        "task": spec.task,
        "model": model,
        "subset_signature": signature,
        "validation_score": result["validation_score"],
        "best_params": result["best_params"],
    }
    if "final_epochs" in result:
        payload["final_epochs"] = result["final_epochs"]
    with open(d / f"subset_{signature}_best_params.json", "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def run_one_model(model, specs, args, feature_root, output_root):
    check_device(model, args.device)
    n_trials = SMOKE_TRIALS if args.smoke else args.trials
    max_epochs = SMOKE_MAX_EPOCHS if args.smoke else MAX_EPOCHS
    patience = SMOKE_PATIENCE if args.smoke else PATIENCE
    sample_cap = SMOKE_SAMPLE_CAP if args.smoke else None

    model_dir = output_root / model_slug(model)
    result_file = model_dir / "results.csv"
    existing = load_existing(result_file)
    rows = existing.to_dict("records") if not existing.empty else []

    completed_keys = set()
    signature_cache = {}
    if not existing.empty:
        for _, r in existing.iterrows():
            completed_keys.add((str(r["dataset"]), float(r["alpha"])))
            sig = str(r.get("subset_signature", ""))
            if sig and str(r.get("status", "")) == "completed":
                signature_cache[(str(r["dataset"]), sig)] = r.to_dict()

    print("\n" + "=" * 100)
    print(f"MODEL: {model}")
    print(f"DEVICE: {args.device}")
    print(f"OPTUNA TRIALS PER UNIQUE SUBSET: {n_trials}")
    print(f"MODE: {'SMOKE' if args.smoke else 'FULL'}")
    print("=" * 100)

    for di, spec in enumerate(specs, start=1):
        print(f"\n[{di}/{len(specs)}] DATASET: {spec.name} | {spec.task}")
        data = prepare_dataset(spec, sample_cap=sample_cap)
        subsets = load_selected_subsets(feature_root, spec.name, data.feature_names)
        lookup = {f: i for i, f in enumerate(data.feature_names)}
        print(
            f"Rows: {len(data.y_train)+len(data.y_val)+len(data.y_test):,} | "
            f"features: {len(data.feature_names)} | "
            f"split: {len(data.y_train):,}/{len(data.y_val):,}/{len(data.y_test):,}"
        )

        for alpha in ALPHAS:
            key = (spec.name, float(alpha))
            features = subsets[alpha]
            sig = subset_signature(features)
            print("\n" + "-" * 86)
            print(
                f"MODEL={model} | DATASET={spec.name} | ALPHA={alpha:.2f} | "
                f"FEATURES={len(features)} | DEVICE={args.device}"
            )
            print("-" * 86)

            if key in completed_keys and not args.overwrite:
                print("Already completed -> SKIPPING")
                continue

            cached = signature_cache.get((spec.name, sig))
            if cached is not None and not args.overwrite:
                print("Identical feature subset already evaluated -> REUSING")
                newrow = dict(cached)
                newrow["alpha"] = float(alpha)
                newrow["subset_reused"] = True
                rows = [r for r in rows if not (r.get("dataset") == spec.name and float(r.get("alpha", -1)) == float(alpha))]
                rows.append(newrow)
                save_result_tables(rows, result_file, output_root, model)
                completed_keys.add(key)
                continue

            idx = [lookup[f] for f in features]
            Xtr = data.X_train[:, idx]
            Xv = data.X_val[:, idx]
            Xte = data.X_test[:, idx]
            prefix = f"  {model} | {spec.name} | a={alpha:.2f} | "

            start = time.perf_counter()
            if model in ("LightGBM", "CatBoost", "Random Forest"):
                result = tune_and_evaluate_tree_model(
                    model, Xtr, data.y_train, Xv, data.y_val, Xte, data.y_test,
                    spec.task, data.n_classes,
                    n_trials=n_trials, seed=SEED,
                    cpu_threads=args.cpu_threads,
                    progress_prefix=prefix,
                )
            elif model == "TabM":
                from tabm_model import tune_and_evaluate_tabm
                result = tune_and_evaluate_tabm(
                    Xtr, data.y_train, Xv, data.y_val, Xte, data.y_test,
                    spec.task, data.n_classes,
                    n_trials=n_trials, seed=SEED, device=args.device,
                    max_epochs=max_epochs, patience=patience,
                    progress_prefix=prefix,
                )
            elif model == "TabTransformer":
                from tabtransformer_torch import tune_and_evaluate_tabtransformer
                result = tune_and_evaluate_tabtransformer(
                    Xtr, data.y_train, Xv, data.y_val, Xte, data.y_test,
                    spec.task, data.n_classes,
                    n_trials=n_trials, seed=SEED, device=args.device,
                    max_epochs=max_epochs, patience=patience,
                    progress_prefix=prefix,
                )
            else:
                raise ValueError(model)

            row = flatten_result(model, spec, alpha, features, sig, result)
            rows = [r for r in rows if not (r.get("dataset") == spec.name and float(r.get("alpha", -1)) == float(alpha))]
            rows.append(row)
            signature_cache[(spec.name, sig)] = row
            completed_keys.add(key)
            save_best_params(output_root, model, spec, sig, result)
            save_result_tables(rows, result_file, output_root, model)

            primary = row.get("test_roc_auc") if spec.task == "classification" else row.get("test_r2")
            print(
                f"COMPLETED | primary test metric={primary:.6f} | "
                f"elapsed={(time.perf_counter()-start)/60:.1f} min"
            )

    print(f"\n{model} results: {result_file.resolve()}")


def combine_results(output_root):
    frames = []
    for model in ("LightGBM", "CatBoost", "Random Forest", "TabM", "TabTransformer"):
        p = output_root / model_slug(model) / "results.csv"
        if p.exists():
            frames.append(pd.read_csv(p))
    combined = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    combined = enrich_result_table(combined)
    if not combined.empty:
        order = {d.name: i for i, d in enumerate(DATASETS)}
        model_order = {m: i for i, m in enumerate(("LightGBM", "CatBoost", "Random Forest", "TabM", "TabTransformer"))}
        combined["_d"] = combined["dataset"].map(order)
        combined["_m"] = combined["model"].map(model_order)
        combined = combined.sort_values(["_m", "_d", "alpha"], ascending=[True, True, False]).drop(columns=["_d", "_m"])
    path = output_root / "all_model_results.csv"
    atomic_csv(combined, path)
    print(f"Combined results: {path.resolve()}")


def main():
    args = parse_args()
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    if args.list:
        print("Datasets:")
        for d in DATASETS:
            print(f"  {d.name:20s} | {d.task:14s} | OpenML {d.openml_id}")
        print("\nModels: LightGBM, CatBoost, Random Forest, TabM, TabTransformer")
        return

    output_root = Path(args.output)
    output_root.mkdir(parents=True, exist_ok=True)

    if args.combine:
        combine_results(output_root)
        return

    models = resolve_models(args.models)
    specs = resolve_specs(args)
    feature_root = find_feature_results_root(args.feature_results)
    print(f"Selected features source: {feature_root}")
    print(f"Output root: {output_root.resolve()}")

    for model in models:
        run_one_model(model, specs, args, feature_root, output_root)

    combine_results(output_root)


if __name__ == "__main__":
    main()
