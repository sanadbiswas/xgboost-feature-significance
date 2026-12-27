import os
import time
import numpy as np
import optuna
import lightgbm as lgb
from catboost import CatBoostClassifier, CatBoostRegressor
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

from metrics import classification_metrics, regression_metrics, validation_score


def _suggest(trial, model_name):
    if model_name == "LightGBM":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "max_depth": trial.suggest_int("max_depth", 1, 8),
            "num_leaves": trial.suggest_int("num_leaves", 7, 63),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "subsample_freq": 1,
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_samples": trial.suggest_int("min_child_samples", 10, 60),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-6, 5.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-6, 10.0, log=True),
        }
    if model_name == "CatBoost":
        return {
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
            "iterations": trial.suggest_int("iterations", 100, 600),
            "depth": trial.suggest_int("depth", 3, 8),
            "l2_leaf_reg": trial.suggest_float("l2_leaf_reg", 1.0, 10.0),
            "random_strength": trial.suggest_float("random_strength", 0.0, 2.0),
            "border_count": trial.suggest_categorical("border_count", [64, 128, 254]),
        }
    if model_name == "Random Forest":
        return {
            "n_estimators": trial.suggest_int("n_estimators", 200, 700),
            "max_depth": trial.suggest_int("max_depth", 4, 30),
            "min_samples_split": trial.suggest_int("min_samples_split", 2, 12),
            "min_samples_leaf": trial.suggest_int("min_samples_leaf", 1, 6),
            "max_features": trial.suggest_float("max_features", 0.3, 1.0),
        }
    raise ValueError(f"Unknown tree model: {model_name}")


def _effective_params(model_name, params):
    effective = dict(params)
    if model_name == "LightGBM":
        effective.setdefault("subsample_freq", 1)
    return effective


def _build(model_name, params, task, n_classes, seed, cpu_threads):
    params = _effective_params(model_name, params)
    if model_name == "LightGBM":
        common = dict(
            random_state=seed,
            verbosity=-1,
            n_jobs=cpu_threads,
            **params,
        )
        if task == "classification":
            return lgb.LGBMClassifier(
                objective="multiclass" if n_classes > 2 else "binary",
                num_class=n_classes if n_classes > 2 else None,
                **common,
            )
        return lgb.LGBMRegressor(objective="regression", **common)

    if model_name == "CatBoost":
        common = dict(
            random_seed=seed,
            verbose=False,
            allow_writing_files=False,
            thread_count=cpu_threads,
            task_type="CPU",
            **params,
        )
        if task == "classification":
            return CatBoostClassifier(
                loss_function="MultiClass" if n_classes > 2 else "Logloss",
                **common,
            )
        return CatBoostRegressor(loss_function="RMSE", **common)

    if model_name == "Random Forest":
        common = dict(random_state=seed, n_jobs=cpu_threads, **params)
        if task == "classification":
            return RandomForestClassifier(
                class_weight="balanced_subsample", **common
            )
        return RandomForestRegressor(**common)

    raise ValueError(model_name)


def _predict(model, X, task):
    return model.predict_proba(X) if task == "classification" else model.predict(X)


def tune_and_evaluate_tree_model(
    model_name,
    X_train, y_train,
    X_val, y_val,
    X_test, y_test,
    task, n_classes,
    n_trials=50,
    seed=42,
    cpu_threads=None,
    progress_prefix="",
):
    cpu_threads = int(cpu_threads or max(1, (os.cpu_count() or 4) - 2))
    start = time.perf_counter()

    def objective(trial):
        params = _suggest(trial, model_name)
        model = _build(model_name, params, task, n_classes, seed, cpu_threads)
        model.fit(X_train, y_train)
        return validation_score(task, y_val, _predict(model, X_val, task))

    def callback(study, trial):
        done = trial.number + 1
        if done == 1 or done % 10 == 0 or done == n_trials:
            print(
                f"{progress_prefix}trial {done:>2}/{n_trials} | "
                f"best validation={study.best_value:.6f}",
                flush=True,
            )

    study = optuna.create_study(
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=seed),
    )
    study.optimize(
        objective,
        n_trials=n_trials,
        callbacks=[callback],
        show_progress_bar=False,
    )

    X_fit = np.concatenate([X_train, X_val], axis=0)
    y_fit = np.concatenate([y_train, y_val], axis=0)
    best_params = _effective_params(model_name, study.best_params)
    model = _build(model_name, best_params, task, n_classes, seed, cpu_threads)
    model.fit(X_fit, y_fit)
    pred = _predict(model, X_test, task)
    metrics = (
        classification_metrics(y_test, pred)
        if task == "classification"
        else regression_metrics(y_test, pred)
    )

    return {
        "validation_score": float(study.best_value),
        "best_params": best_params,
        "metrics": metrics,
        "runtime_seconds": float(time.perf_counter() - start),
    }
