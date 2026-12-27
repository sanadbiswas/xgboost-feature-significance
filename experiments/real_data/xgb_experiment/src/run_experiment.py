#!/usr/bin/env python
"""
Paper-ready real-data experiment for target-permutation feature significance
with XGBoost.

Run examples
------------
Smoke test on CPU ACT:
    python src/run_experiment.py --dataset "CPU ACT" --smoke

Smoke test on all regression datasets:
    python src/run_experiment.py --regression --smoke

Smoke test on all classification datasets:
    python src/run_experiment.py --classification --smoke

Full regression study:
    python src/run_experiment.py --regression

Full classification study:
    python src/run_experiment.py --classification

Full 12-dataset study:
    python src/run_experiment.py --both

Run one dataset (task inferred):
    python src/run_experiment.py --dataset "CPU ACT"

Run one dataset with explicit task:
    python src/run_experiment.py --regression --dataset "CPU ACT"
    python src/run_experiment.py --classification --dataset "HELOC"
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import matplotlib.pyplot as plt
import numpy as np
import openml
import optuna
import pandas as pd
import sklearn
import xgboost as xgb

from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelBinarizer, OrdinalEncoder


# =============================================================================
# CONFIGURATION
# =============================================================================

SEED = 42
DEFAULT_PERMUTATIONS = 200
DEFAULT_OPTUNA_TRIALS = 50

SMOKE_PERMUTATIONS = 20
SMOKE_OPTUNA_TRIALS = 10

ALPHAS: Tuple[float, ...] = (1.00, 0.75, 0.50, 0.25, 0.10)

RESULT_ROOT = Path("real_data_results")

SIGNIFICANCE_XGB_PARAMS = {
    "n_estimators": 500,
    "max_depth": 2,
    "learning_rate": 0.03,
    "subsample": 1.0,
    "colsample_bytree": 1.0,
    "min_child_weight": 5.0,
    "gamma": 0.05,
    "reg_alpha": 0.05,
    "reg_lambda": 1.0,
}

DATASETS = {
    "HELOC": {"openml_id": 45026, "task": "classification"},
    "Covertype": {"openml_id": 150, "task": "classification"},
    "Higgs": {"openml_id": 44129, "task": "classification"},
    "Road Safety": {"openml_id": 45038, "task": "classification"},
    "Credit Default": {"openml_id": 45036, "task": "classification"},
    "Jannis": {"openml_id": 45021, "task": "classification"},
    "CPU ACT": {"openml_id": 44132, "task": "regression"},
    "POL": {"openml_id": 44133, "task": "regression"},
    "Superconduct": {"openml_id": 44148, "task": "regression"},
    "NASA PHM2008": {"openml_id": 42821, "task": "regression"},
    "SAT11 HAND": {"openml_id": 41980, "task": "regression"},
    "US Crime": {"openml_id": 42730, "task": "regression"},
}


@dataclass(frozen=True)
class RunConfig:
    names: List[str]
    permutations: int
    trials: int
    force_cpu: bool
    overwrite: bool
    smoke: bool
    label: str


# =============================================================================
# GENERAL HELPERS
# =============================================================================

def normalize_name(name: str) -> str:
    return name.strip().lower().replace("_", " ").replace("-", " ")


def safe_slug(name: str) -> str:
    return (
        name.lower()
        .replace(" ", "_")
        .replace("-", "_")
        .replace("/", "_")
    )


def subset_signature(features: Sequence[str]) -> str:
    joined = "|||".join(features)
    return hashlib.sha1(joined.encode("utf-8")).hexdigest()[:12]


def resolve_dataset_name(user_name: str) -> str:
    normalized = normalize_name(user_name)

    for canonical in DATASETS:
        if normalize_name(canonical) == normalized:
            return canonical

    aliases = {
        "cpu": "CPU ACT",
        "cpu act": "CPU ACT",
        "nasa": "NASA PHM2008",
        "nasa phm": "NASA PHM2008",
        "sat11": "SAT11 HAND",
        "sat11 hand": "SAT11 HAND",
        "house16h": "House_16H",
        "house 16h": "House_16H",
        "credit card default": "Credit Default",
    }

    if normalized in aliases:
        return aliases[normalized]

    raise ValueError(
        f'Unknown dataset "{user_name}". Use --list to see valid names.'
    )


def software_versions() -> Dict[str, object]:
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit_learn": sklearn.__version__,
        "xgboost": xgb.__version__,
        "optuna": optuna.__version__,
        "openml": openml.__version__,
    }

    try:
        import torch

        versions["torch"] = torch.__version__
        versions["cuda_available"] = bool(torch.cuda.is_available())
        versions["cuda_device_count"] = int(torch.cuda.device_count())

        if torch.cuda.is_available():
            versions["cuda_devices"] = [
                torch.cuda.get_device_name(i)
                for i in range(torch.cuda.device_count())
            ]
    except Exception:
        pass

    return versions


# =============================================================================
# CLI
# =============================================================================

def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Paper-ready real-data experiment for XGBoost "
            "target-permutation feature significance."
        )
    )

    scope = parser.add_mutually_exclusive_group()

    scope.add_argument(
        "--classification",
        action="store_true",
        help="Run all six classification datasets.",
    )

    scope.add_argument(
        "--regression",
        action="store_true",
        help="Run all six regression datasets.",
    )

    scope.add_argument(
        "--both",
        action="store_true",
        help="Run all 12 datasets.",
    )

    parser.add_argument(
        "--dataset",
        type=str,
        default=None,
        help=(
            'Run one dataset, e.g. --dataset "CPU ACT". '
            "May optionally be combined with --regression or --classification."
        ),
    )

    parser.add_argument(
        "--smoke",
        action="store_true",
        help=(
            "Use fast smoke-test settings. This is a modifier and can be "
            "combined with --dataset, --regression, --classification, or --both."
        ),
    )

    parser.add_argument(
        "--permutations",
        type=int,
        default=DEFAULT_PERMUTATIONS,
        help=f"Target permutations (default: {DEFAULT_PERMUTATIONS}).",
    )

    parser.add_argument(
        "--trials",
        type=int,
        default=DEFAULT_OPTUNA_TRIALS,
        help=f"Optuna trials per unique subset (default: {DEFAULT_OPTUNA_TRIALS}).",
    )

    parser.add_argument(
        "--cpu",
        action="store_true",
        help="Force CPU execution.",
    )

    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Rerun datasets even if final results already exist.",
    )

    parser.add_argument(
        "--list",
        action="store_true",
        help="List configured datasets and exit.",
    )

    return parser.parse_args()


def resolve_run_config(args: argparse.Namespace) -> RunConfig:
    """
    Resolve dataset scope and smoke/full settings.

    Individual datasets may be run either with automatic task inference:

        --dataset "HELOC"

    or with the task stated explicitly:

        --classification --dataset "HELOC"
        --regression --dataset "CPU ACT"

    If an explicit task does not match the dataset registry, execution stops
    with a clear error.
    """

    if args.dataset:
        if args.both:
            raise ValueError(
                "--both cannot be combined with --dataset. "
                "Use either --both or an individual dataset."
            )

        dataset_name = resolve_dataset_name(args.dataset)
        dataset_task = DATASETS[dataset_name]["task"]

        if args.classification and dataset_task != "classification":
            raise ValueError(
                f'"{dataset_name}" is configured as a {dataset_task} dataset, '
                "not classification."
            )

        if args.regression and dataset_task != "regression":
            raise ValueError(
                f'"{dataset_name}" is configured as a {dataset_task} dataset, '
                "not regression."
            )

        names = [dataset_name]

        if args.classification:
            label = "INDIVIDUAL CLASSIFICATION DATASET"
        elif args.regression:
            label = "INDIVIDUAL REGRESSION DATASET"
        else:
            label = f"INDIVIDUAL DATASET ({dataset_task.upper()})"

    elif args.classification:
        names = [
            name
            for name, info in DATASETS.items()
            if info["task"] == "classification"
        ]
        label = "CLASSIFICATION"

    elif args.regression:
        names = [
            name
            for name, info in DATASETS.items()
            if info["task"] == "regression"
        ]
        label = "REGRESSION"

    else:
        # --both and no scope both mean all datasets.
        names = list(DATASETS.keys())
        label = "BOTH CLASSIFICATION + REGRESSION"

    if args.smoke:
        permutations = SMOKE_PERMUTATIONS
        trials = SMOKE_OPTUNA_TRIALS
        label += " | SMOKE"
    else:
        permutations = args.permutations
        trials = args.trials

    if permutations < 1:
        raise ValueError("Number of permutations must be >= 1.")

    if trials < 1:
        raise ValueError("Number of Optuna trials must be >= 1.")

    return RunConfig(
        names=names,
        permutations=permutations,
        trials=trials,
        force_cpu=args.cpu,
        overwrite=args.overwrite,
        smoke=args.smoke,
        label=label,
    )


# =============================================================================
# DEVICE
# =============================================================================

def detect_device(force_cpu: bool = False) -> str:
    if force_cpu:
        return "cpu"

    try:
        import torch

        if torch.cuda.is_available() and torch.cuda.device_count() > 0:
            return "cuda:0"
    except Exception:
        pass

    return "cpu"


def xgb_device_params(device: str) -> Dict[str, object]:
    if device == "cpu":
        return {
            "device": "cpu",
            "tree_method": "hist",
            "n_jobs": max(1, (os.cpu_count() or 2) // 2),
        }

    return {
        "device": device,
        "tree_method": "hist",
        "n_jobs": 1,
    }


# =============================================================================
# DATA
# =============================================================================

def encode_classification_target(
    y: pd.Series,
) -> Tuple[np.ndarray, List[str]]:
    categorical = pd.Categorical(y)
    codes = categorical.codes.astype(np.int32)

    if np.any(codes < 0):
        raise ValueError(
            "Classification target contains unresolved missing values."
        )

    classes = [str(v) for v in categorical.categories]
    return codes, classes


def load_dataset(
    name: str,
) -> Tuple[pd.DataFrame, np.ndarray, str, Optional[List[str]]]:
    info = DATASETS[name]

    ds = openml.datasets.get_dataset(
        info["openml_id"],
        download_data=True,
        download_qualities=False,
        download_features_meta_data=True,
    )

    X, y, _, _ = ds.get_data(
        target=ds.default_target_attribute,
        dataset_format="dataframe",
    )

    X = X.copy()
    y = pd.Series(y).copy()

    X = X.dropna(axis=1, how="all")

    keep = ~y.isna()
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)

    task = info["task"]

    if task == "classification":
        y_encoded, classes = encode_classification_target(y)
        return X, y_encoded, task, classes

    y_numeric = pd.to_numeric(y, errors="coerce")
    keep = ~y_numeric.isna()

    X = X.loc[keep].reset_index(drop=True)
    y_numeric = (
        y_numeric.loc[keep]
        .reset_index(drop=True)
        .astype(np.float32)
    )

    return X, y_numeric.to_numpy(), task, None


def split_data(
    X: pd.DataFrame,
    y: np.ndarray,
    task: str,
):
    stratify = y if task == "classification" else None

    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X,
        y,
        test_size=0.20,
        random_state=SEED,
        stratify=stratify,
    )

    stratify_tv = y_trainval if task == "classification" else None

    X_train, X_val, y_train, y_val = train_test_split(
        X_trainval,
        y_trainval,
        test_size=0.25,
        random_state=SEED,
        stratify=stratify_tv,
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def build_preprocessor(
    X_train: pd.DataFrame,
):
    numeric_cols = [
        c
        for c in X_train.columns
        if pd.api.types.is_numeric_dtype(X_train[c])
    ]

    categorical_cols = [
        c for c in X_train.columns
        if c not in numeric_cols
    ]

    transformers = []

    if numeric_cols:
        transformers.append(
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                    ]
                ),
                numeric_cols,
            )
        )

    if categorical_cols:
        transformers.append(
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OrdinalEncoder(
                                handle_unknown="use_encoded_value",
                                unknown_value=-1,
                            ),
                        ),
                    ]
                ),
                categorical_cols,
            )
        )

    transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )

    return transformer, numeric_cols, categorical_cols


def preprocess_splits(
    X_train_df: pd.DataFrame,
    X_val_df: pd.DataFrame,
    X_test_df: pd.DataFrame,
):
    transformer, numeric_cols, categorical_cols = build_preprocessor(
        X_train_df
    )

    X_train = np.asarray(
        transformer.fit_transform(X_train_df),
        dtype=np.float32,
    )

    X_val = np.asarray(
        transformer.transform(X_val_df),
        dtype=np.float32,
    )

    X_test = np.asarray(
        transformer.transform(X_test_df),
        dtype=np.float32,
    )

    feature_names = list(numeric_cols) + list(categorical_cols)

    return X_train, X_val, X_test, feature_names


# =============================================================================
# XGBOOST
# =============================================================================

def make_xgb_model(
    task: str,
    params: Dict[str, float],
    device: str,
    random_state: int,
    n_classes: Optional[int] = None,
):
    common = {
        "learning_rate": params["learning_rate"],
        "n_estimators": int(params["n_estimators"]),
        "max_depth": int(params["max_depth"]),
        "subsample": params["subsample"],
        "colsample_bytree": params["colsample_bytree"],
        "min_child_weight": params["min_child_weight"],
        "gamma": params["gamma"],
        "reg_alpha": params["reg_alpha"],
        "reg_lambda": params["reg_lambda"],
        "random_state": int(random_state),
        "verbosity": 0,
        **xgb_device_params(device),
    }

    if task == "regression":
        return xgb.XGBRegressor(
            objective="reg:squarederror",
            eval_metric="rmse",
            **common,
        )

    if n_classes == 2:
        return xgb.XGBClassifier(
            objective="binary:logistic",
            eval_metric="logloss",
            **common,
        )

    return xgb.XGBClassifier(
        objective="multi:softprob",
        eval_metric="mlogloss",
        num_class=int(n_classes),
        **common,
    )


def extract_total_gain(
    model,
    feature_names: Sequence[str],
) -> np.ndarray:
    raw = model.get_booster().get_score(
        importance_type="total_gain"
    )

    gains = np.zeros(
        len(feature_names),
        dtype=np.float64,
    )

    for j, name in enumerate(feature_names):
        gains[j] = float(
            raw.get(
                f"f{j}",
                raw.get(str(name), 0.0),
            )
        )

    return gains


# =============================================================================
# SIGNIFICANCE
# =============================================================================

def fit_significance_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    task: str,
    device: str,
    feature_names: Sequence[str],
    n_classes: Optional[int],
) -> np.ndarray:
    model = make_xgb_model(
        task=task,
        params=SIGNIFICANCE_XGB_PARAMS,
        device=device,
        random_state=SEED,
        n_classes=n_classes,
    )

    model.fit(X_train, y_train)

    return extract_total_gain(
        model,
        feature_names,
    )


def run_significance_test(
    X_train: np.ndarray,
    y_train: np.ndarray,
    task: str,
    device: str,
    feature_names: Sequence[str],
    n_classes: Optional[int],
    n_permutations: int,
):
    print("\n[1/3] Target-permutation significance")

    observed = fit_significance_model(
        X_train,
        y_train,
        task,
        device,
        feature_names,
        n_classes,
    )

    null = np.zeros(
        (n_permutations, len(feature_names)),
        dtype=np.float64,
    )

    start = time.time()

    for b in range(n_permutations):
        rng = np.random.default_rng(
            SEED + 100000 + b
        )

        y_perm = rng.permutation(y_train)

        null[b] = fit_significance_model(
            X_train,
            y_perm,
            task,
            device,
            feature_names,
            n_classes,
        )

        done = b + 1

        if done == 1 or done % 10 == 0 or done == n_permutations:
            elapsed = time.time() - start
            print(
                f"  permutation {done}/{n_permutations} "
                f"| elapsed {elapsed / 60:.1f} min"
            )

    exceedances = (null > observed).sum(axis=0).astype(int)
    p_values = exceedances / float(n_permutations)

    return observed, null, exceedances, p_values


def build_alpha_subsets(
    feature_names: Sequence[str],
    p_values: np.ndarray,
) -> Dict[float, Tuple[str, ...]]:
    subsets = {}

    for alpha in ALPHAS:
        if alpha == 1.0:
            subsets[alpha] = tuple(feature_names)
        else:
            subsets[alpha] = tuple(
                feature_names[i]
                for i in range(len(feature_names))
                if p_values[i] <= alpha
            )

    return subsets


# =============================================================================
# DOWNSTREAM TUNING
# =============================================================================

def search_space(trial: optuna.Trial) -> Dict[str, float]:
    return {
        "learning_rate": trial.suggest_float(
            "learning_rate",
            0.001,
            0.1,
            log=True,
        ),
        "n_estimators": trial.suggest_int(
            "n_estimators",
            50,
            500,
        ),
        "max_depth": trial.suggest_int(
            "max_depth",
            1,
            5,
        ),
        "subsample": trial.suggest_float(
            "subsample",
            0.5,
            1.0,
        ),
        "colsample_bytree": trial.suggest_float(
            "colsample_bytree",
            0.5,
            1.0,
        ),
        "min_child_weight": trial.suggest_float(
            "min_child_weight",
            1.0,
            10.0,
        ),
        "gamma": trial.suggest_float(
            "gamma",
            0.0,
            0.5,
        ),
        "reg_alpha": 0.0,
        "reg_lambda": 1.0,
    }


def objective_value(
    task: str,
    y_val: np.ndarray,
    model,
    X_val: np.ndarray,
    n_classes: Optional[int],
) -> float:
    if task == "regression":
        pred = model.predict(X_val)
        return float(r2_score(y_val, pred))

    proba = model.predict_proba(X_val)

    if n_classes == 2:
        return float(
            roc_auc_score(
                y_val,
                proba[:, 1],
            )
        )

    return float(
        roc_auc_score(
            y_val,
            proba,
            multi_class="ovr",
            average="macro",
        )
    )


def tune_subset(
    X_train,
    y_train,
    X_val,
    y_val,
    task,
    device,
    n_classes,
    n_trials,
    label,
):
    print(f"\n  tuning: {label}")

    def objective(trial):
        params = search_space(trial)

        model = make_xgb_model(
            task=task,
            params=params,
            device=device,
            random_state=SEED,
            n_classes=n_classes,
        )

        model.fit(X_train, y_train)

        return objective_value(
            task,
            y_val,
            model,
            X_val,
            n_classes,
        )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=SEED),
    )

    study.optimize(
        objective,
        n_trials=n_trials,
        show_progress_bar=False,
    )

    best = dict(study.best_params)
    best["reg_alpha"] = 0.0
    best["reg_lambda"] = 1.0

    return best, float(study.best_value)


# =============================================================================
# TEST METRICS
# =============================================================================

def evaluate_regression(
    y_true,
    pred,
) -> Dict[str, float]:
    return {
        "r2": float(r2_score(y_true, pred)),
        "rmse": float(
            math.sqrt(
                mean_squared_error(
                    y_true,
                    pred,
                )
            )
        ),
        "mae": float(
            mean_absolute_error(
                y_true,
                pred,
            )
        ),
    }


def evaluate_classification(
    y_true,
    proba,
    n_classes,
) -> Dict[str, float]:
    if n_classes == 2:
        score = proba[:, 1]
        pred = (score >= 0.5).astype(int)

        return {
            "roc_auc": float(
                roc_auc_score(
                    y_true,
                    score,
                )
            ),
            "pr_auc": float(
                average_precision_score(
                    y_true,
                    score,
                )
            ),
            "accuracy": float(
                accuracy_score(
                    y_true,
                    pred,
                )
            ),
            "f1": float(
                f1_score(
                    y_true,
                    pred,
                    zero_division=0,
                )
            ),
        }

    pred = np.argmax(proba, axis=1)

    lb = LabelBinarizer()
    lb.fit(np.arange(n_classes))
    y_bin = lb.transform(y_true)

    return {
        "roc_auc": float(
            roc_auc_score(
                y_true,
                proba,
                multi_class="ovr",
                average="macro",
            )
        ),
        "pr_auc": float(
            average_precision_score(
                y_bin,
                proba,
                average="macro",
            )
        ),
        "accuracy": float(
            accuracy_score(
                y_true,
                pred,
            )
        ),
        "f1": float(
            f1_score(
                y_true,
                pred,
                average="macro",
                zero_division=0,
            )
        ),
    }


def refit_and_test(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    task,
    device,
    n_classes,
    best_params,
):
    X_full = np.concatenate(
        [X_train, X_val],
        axis=0,
    )

    y_full = np.concatenate(
        [y_train, y_val],
        axis=0,
    )

    model = make_xgb_model(
        task=task,
        params=best_params,
        device=device,
        random_state=SEED,
        n_classes=n_classes,
    )

    model.fit(X_full, y_full)

    if task == "regression":
        pred = model.predict(X_test)
        return evaluate_regression(y_test, pred)

    proba = model.predict_proba(X_test)
    return evaluate_classification(
        y_test,
        proba,
        n_classes,
    )


# =============================================================================
# OUTPUT HELPERS
# =============================================================================

def save_significance_results(
    dataset_dir,
    dataset_name,
    task,
    openml_id,
    feature_names,
    observed,
    null,
    exceedances,
    p_values,
):
    null_sd = (
        null.std(axis=0, ddof=1)
        if null.shape[0] > 1
        else np.zeros(len(feature_names))
    )

    df = pd.DataFrame(
        {
            "dataset": dataset_name,
            "task": task,
            "openml_id": openml_id,
            "feature_index": np.arange(len(feature_names)),
            "feature": feature_names,
            "observed_total_gain": observed,
            "null_mean_total_gain": null.mean(axis=0),
            "null_sd_total_gain": null_sd,
            "exceedances": exceedances,
            "n_permutations": null.shape[0],
            "p_value": p_values,
        }
    )

    df.sort_values(
        ["p_value", "observed_total_gain"],
        ascending=[True, False],
    ).to_csv(
        dataset_dir / "feature_pvalues.csv",
        index=False,
    )

    np.save(
        dataset_dir / "observed_total_gain.npy",
        observed,
    )

    np.save(
        dataset_dir / "null_total_gain.npy",
        null,
    )


def save_dataset_figures(
    dataset_dir: Path,
    dataset_name: str,
    task: str,
    results: pd.DataFrame,
):
    ordered = results.sort_values(
        "alpha",
        ascending=False,
    )

    fig, ax = plt.subplots(figsize=(7.2, 4.8))

    ax.plot(
        ordered["alpha"],
        ordered["n_selected_features"],
        marker="o",
        linewidth=2,
    )

    ax.set_xlabel("Significance level (α)")
    ax.set_ylabel("Number of selected features")
    ax.set_title(f"{dataset_name}: Feature Selection")
    ax.set_xticks(list(ALPHAS))
    ax.grid(False)

    fig.tight_layout()
    fig.savefig(
        dataset_dir / "feature_count_vs_alpha.png",
        dpi=300,
        bbox_inches="tight",
    )
    plt.close(fig)

    metric = "test_r2" if task == "regression" else "test_roc_auc"
    ylabel = "Test R²" if task == "regression" else "Test ROC-AUC"

    valid = ordered[
        ordered[metric].notna()
    ]

    if not valid.empty:
        fig, ax = plt.subplots(figsize=(7.2, 4.8))

        ax.plot(
            valid["alpha"],
            valid[metric],
            marker="o",
            linewidth=2,
        )

        ax.set_xlabel("Significance level (α)")
        ax.set_ylabel(ylabel)
        ax.set_title(f"{dataset_name}: Predictive Performance")
        ax.set_xticks(list(ALPHAS))
        ax.grid(False)

        fig.tight_layout()
        fig.savefig(
            dataset_dir / "performance_vs_alpha.png",
            dpi=300,
            bbox_inches="tight",
        )
        plt.close(fig)


# =============================================================================
# ONE DATASET
# =============================================================================

def run_one_dataset(
    name: str,
    config: RunConfig,
):
    info = DATASETS[name]
    dataset_dir = RESULT_ROOT / safe_slug(name)
    dataset_dir.mkdir(parents=True, exist_ok=True)

    final_file = dataset_dir / "alpha_results.csv"

    if final_file.exists() and not config.overwrite:
        print(f"\n{name}: completed already -> skipped")
        return

    print("\n" + "=" * 100)
    print(f"DATASET: {name}")
    print(f"TASK: {info['task']}")
    print(f"OPENML ID: {info['openml_id']}")
    print("=" * 100)

    X_df, y, task, class_names = load_dataset(name)

    n_classes = (
        len(np.unique(y))
        if task == "classification"
        else None
    )

    (
        X_train_df,
        X_val_df,
        X_test_df,
        y_train,
        y_val,
        y_test,
    ) = split_data(
        X_df,
        y,
        task,
    )

    (
        X_train,
        X_val,
        X_test,
        feature_names,
    ) = preprocess_splits(
        X_train_df,
        X_val_df,
        X_test_df,
    )

    device = detect_device(
        config.force_cpu
    )

    print(f"Rows: {len(X_df):,}")
    print(f"Features: {len(feature_names)}")
    print(f"Device: {device}")
    print(
        f"Split: train={len(y_train):,}, "
        f"validation={len(y_val):,}, "
        f"test={len(y_test):,}"
    )

    observed, null, exceedances, p_values = run_significance_test(
        X_train,
        y_train,
        task,
        device,
        feature_names,
        n_classes,
        config.permutations,
    )

    save_significance_results(
        dataset_dir,
        name,
        task,
        info["openml_id"],
        feature_names,
        observed,
        null,
        exceedances,
        p_values,
    )

    subsets = build_alpha_subsets(
        feature_names,
        p_values,
    )

    print("\n[2/3] Feature subsets")
    for alpha in ALPHAS:
        print(
            f"  α={alpha:.2f}: "
            f"{len(subsets[alpha])}/{len(feature_names)} features"
        )

    unique = {}

    for alpha, features in subsets.items():
        signature = subset_signature(features)

        unique.setdefault(
            signature,
            {
                "features": features,
                "alphas": [],
            },
        )

        unique[signature]["alphas"].append(alpha)

    print(
        f"\n[3/3] Downstream XGBoost "
        f"({len(unique)} unique subsets)"
    )

    feature_to_idx = {
        name: i
        for i, name in enumerate(feature_names)
    }

    subset_results = {}

    for signature, subset_info in unique.items():
        features = subset_info["features"]
        alphas = subset_info["alphas"]

        if len(features) == 0:
            subset_results[signature] = {
                "status": "zero_features",
                "validation_score": np.nan,
                "metrics": {},
            }
            continue

        indices = [
            feature_to_idx[f]
            for f in features
        ]

        best_params, validation_score = tune_subset(
            X_train[:, indices],
            y_train,
            X_val[:, indices],
            y_val,
            task,
            device,
            n_classes,
            config.trials,
            label=(
                f"{len(features)} features | "
                f"alpha={','.join(f'{a:.2f}' for a in alphas)}"
            ),
        )

        metrics = refit_and_test(
            X_train[:, indices],
            y_train,
            X_val[:, indices],
            y_val,
            X_test[:, indices],
            y_test,
            task,
            device,
            n_classes,
            best_params,
        )

        subset_results[signature] = {
            "status": "completed",
            "validation_score": validation_score,
            "metrics": metrics,
        }

        with open(
            dataset_dir / f"subset_{signature}_best_params.json",
            "w",
            encoding="utf-8",
        ) as f:
            json.dump(
                {
                    "dataset": name,
                    "alphas": alphas,
                    "features": list(features),
                    "validation_score": validation_score,
                    "test_metrics": metrics,
                    "best_params": best_params,
                },
                f,
                indent=2,
            )

    rows = []

    for alpha in ALPHAS:
        features = subsets[alpha]
        signature = subset_signature(features)
        result = subset_results[signature]

        row = {
            "dataset": name,
            "task": task,
            "openml_id": info["openml_id"],
            "alpha": alpha,
            "n_total_features": len(feature_names),
            "n_selected_features": len(features),
            "feature_reduction_percent": (
                100.0
                * (
                    1.0
                    - len(features)
                    / len(feature_names)
                )
            ),
            "selected_features": "|".join(features),
            "subset_signature": signature,
            "subset_status": result["status"],
            "validation_score": result["validation_score"],
        }

        metrics = result["metrics"]

        if task == "regression":
            row.update(
                {
                    "test_r2": metrics.get("r2", np.nan),
                    "test_rmse": metrics.get("rmse", np.nan),
                    "test_mae": metrics.get("mae", np.nan),
                }
            )
        else:
            row.update(
                {
                    "test_roc_auc": metrics.get("roc_auc", np.nan),
                    "test_pr_auc": metrics.get("pr_auc", np.nan),
                    "test_accuracy": metrics.get("accuracy", np.nan),
                    "test_f1": metrics.get("f1", np.nan),
                }
            )

        rows.append(row)

    results = pd.DataFrame(rows)

    baseline = results.loc[
        results["alpha"] == 1.0
    ].iloc[0]

    if task == "regression":
        results["test_r2_change_vs_all"] = (
            results["test_r2"]
            - baseline["test_r2"]
        )

        results["r2_retention_percent"] = (
            100.0
            * results["test_r2"]
            / baseline["test_r2"]
        )
    else:
        results["test_roc_auc_change_vs_all"] = (
            results["test_roc_auc"]
            - baseline["test_roc_auc"]
        )

        results["roc_auc_retention_percent"] = (
            100.0
            * results["test_roc_auc"]
            / baseline["test_roc_auc"]
        )

    results.to_csv(
        dataset_dir / "alpha_results.csv",
        index=False,
    )

    selected_rows = []

    for alpha in ALPHAS:
        for i, feature in enumerate(feature_names):
            selected = (
                alpha == 1.0
                or p_values[i] <= alpha
            )

            if selected:
                selected_rows.append(
                    {
                        "dataset": name,
                        "task": task,
                        "alpha": alpha,
                        "feature": feature,
                        "p_value": p_values[i],
                        "observed_total_gain": observed[i],
                    }
                )

    pd.DataFrame(selected_rows).to_csv(
        dataset_dir / "selected_features_by_alpha.csv",
        index=False,
    )

    with open(
        dataset_dir / "experiment_settings.json",
        "w",
        encoding="utf-8",
    ) as f:
        json.dump(
            {
                "dataset": name,
                "task": task,
                "openml_id": info["openml_id"],
                "seed": SEED,
                "smoke": config.smoke,
                "permutations": config.permutations,
                "optuna_trials_per_unique_subset": config.trials,
                "alphas": list(ALPHAS),
                "significance_statistic": "total_gain",
                "p_value_rule": "count(null > observed) / B",
                "strict_greater_than": True,
                "p_zero_allowed": True,
                "significance_xgb_params": SIGNIFICANCE_XGB_PARAMS,
                "class_names": class_names,
                "device": device,
                "software_versions": software_versions(),
            },
            f,
            indent=2,
        )

    save_dataset_figures(
        dataset_dir,
        name,
        task,
        results,
    )

    print("\nFINAL DATASET RESULTS")

    if task == "regression":
        print(
            results[
                [
                    "alpha",
                    "n_selected_features",
                    "feature_reduction_percent",
                    "test_r2",
                    "test_rmse",
                    "test_mae",
                    "test_r2_change_vs_all",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )
    else:
        print(
            results[
                [
                    "alpha",
                    "n_selected_features",
                    "feature_reduction_percent",
                    "test_roc_auc",
                    "test_pr_auc",
                    "test_accuracy",
                    "test_f1",
                    "test_roc_auc_change_vs_all",
                ]
            ].to_string(
                index=False,
                float_format=lambda x: f"{x:.6f}",
            )
        )


# =============================================================================
# COMBINED PAPER OUTPUTS
# =============================================================================

def rebuild_combined_outputs():
    alpha_files = sorted(
        RESULT_ROOT.glob(
            "*/alpha_results.csv"
        )
    )

    pvalue_files = sorted(
        RESULT_ROOT.glob(
            "*/feature_pvalues.csv"
        )
    )

    selected_files = sorted(
        RESULT_ROOT.glob(
            "*/selected_features_by_alpha.csv"
        )
    )

    if not alpha_files:
        return

    all_alpha = pd.concat(
        [pd.read_csv(f) for f in alpha_files],
        ignore_index=True,
    )

    all_alpha.to_csv(
        RESULT_ROOT / "all_alpha_results.csv",
        index=False,
    )

    if pvalue_files:
        pd.concat(
            [pd.read_csv(f) for f in pvalue_files],
            ignore_index=True,
        ).to_csv(
            RESULT_ROOT / "all_feature_pvalues.csv",
            index=False,
        )

    if selected_files:
        pd.concat(
            [pd.read_csv(f) for f in selected_files],
            ignore_index=True,
        ).to_csv(
            RESULT_ROOT / "all_selected_features_by_alpha.csv",
            index=False,
        )

    all_alpha[
        [
            "dataset",
            "task",
            "alpha",
            "n_total_features",
            "n_selected_features",
            "feature_reduction_percent",
        ]
    ].to_csv(
        RESULT_ROOT / "paper_table_feature_counts.csv",
        index=False,
    )

    paper_rows = []

    for _, row in all_alpha.iterrows():
        if row["task"] == "regression":
            paper_rows.append(
                {
                    "dataset": row["dataset"],
                    "task": row["task"],
                    "alpha": row["alpha"],
                    "n_selected_features": row["n_selected_features"],
                    "primary_metric": "R2",
                    "primary_value": row.get("test_r2", np.nan),
                    "secondary_metric_1": "RMSE",
                    "secondary_value_1": row.get("test_rmse", np.nan),
                    "secondary_metric_2": "MAE",
                    "secondary_value_2": row.get("test_mae", np.nan),
                }
            )
        else:
            paper_rows.append(
                {
                    "dataset": row["dataset"],
                    "task": row["task"],
                    "alpha": row["alpha"],
                    "n_selected_features": row["n_selected_features"],
                    "primary_metric": "ROC-AUC",
                    "primary_value": row.get("test_roc_auc", np.nan),
                    "secondary_metric_1": "PR-AUC",
                    "secondary_value_1": row.get("test_pr_auc", np.nan),
                    "secondary_metric_2": "F1",
                    "secondary_value_2": row.get("test_f1", np.nan),
                }
            )

    pd.DataFrame(paper_rows).to_csv(
        RESULT_ROOT / "paper_table_primary_performance.csv",
        index=False,
    )


# =============================================================================
# MAIN
# =============================================================================

def main():
    args = parse_args()

    if args.list:
        print("\nConfigured datasets")
        print("-" * 72)

        for name, info in DATASETS.items():
            print(
                f"{name:20s} "
                f"| {info['task']:14s} "
                f"| OpenML {info['openml_id']}"
            )

        return

    config = resolve_run_config(args)

    optuna.logging.set_verbosity(
        optuna.logging.INFO
    )

    RESULT_ROOT.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("=" * 100)
    print("REAL-DATA EXPERIMENT")
    print("=" * 100)
    print(f"Mode: {config.label}")
    print(f"Datasets: {len(config.names)}")
    print(f"Permutations: {config.permutations}")
    print(f"Optuna trials: {config.trials}")
    print(f"Seed: {SEED}")
    print("Alphas:", ", ".join(f"{a:.2f}" for a in ALPHAS))

    if config.smoke:
        print(
            "\nSMOKE MODE ACTIVE: results are for pipeline validation only, "
            "not for manuscript reporting."
        )

    failures = []

    for i, name in enumerate(
        config.names,
        start=1,
    ):
        print(
            f"\n[{i}/{len(config.names)}] {name}"
        )

        try:
            run_one_dataset(
                name,
                config,
            )
        except KeyboardInterrupt:
            rebuild_combined_outputs()
            raise
        except Exception as exc:
            print(
                f"ERROR: {name}: {exc}"
            )
            failures.append(
                (name, repr(exc))
            )

    rebuild_combined_outputs()

    print("\n" + "=" * 100)
    print("EXPERIMENT FINISHED")
    print("=" * 100)
    print(f"Results: {RESULT_ROOT.resolve()}")

    if failures:
        print("\nDatasets with errors:")
        for name, error in failures:
            print(f"  {name}: {error}")

        sys.exit(1)


if __name__ == "__main__":
    main()
