from __future__ import annotations

import optuna
from xgboost import XGBClassifier, XGBRegressor
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.metrics import roc_auc_score, r2_score


def _xgb_model_from_params(params, task, n_classes=None, seed=42, device="cpu"):
    common = dict(**params, tree_method="hist", device=device, random_state=seed, n_jobs=-1, verbosity=0)
    if task == "classification":
        common["objective"] = "binary:logistic" if n_classes == 2 else "multi:softprob"
        if n_classes and n_classes > 2:
            common["num_class"] = int(n_classes)
        return XGBClassifier(**common)
    common["objective"] = "reg:squarederror"
    return XGBRegressor(**common)


def tune_xgboost_params(X_train, y_train, X_val, y_val, task, n_classes=None, n_trials=50, seed=42, device="cpu"):
    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "max_depth": trial.suggest_int("max_depth", 1, 5),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
            "gamma": trial.suggest_float("gamma", 0.0, 0.5),
        }
        model = _xgb_model_from_params(params, task, n_classes, seed, device)
        model.fit(X_train, y_train)
        if task == "classification":
            prob = model.predict_proba(X_val)
            if n_classes == 2:
                return roc_auc_score(y_val, prob[:, 1])
            return roc_auc_score(y_val, prob, multi_class="ovr", average="macro")
        return r2_score(y_val, model.predict(X_val))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    return study.best_params, study.best_value


def fit_xgboost_from_params(X_train, y_train, params, task, n_classes=None, seed=42, device="cpu"):
    model = _xgb_model_from_params(params, task, n_classes, seed, device)
    model.fit(X_train, y_train)
    return model


def tune_xgboost(X_train, y_train, X_val, y_val, task, n_classes=None, n_trials=50, seed=42, device="cpu"):
    params, best_value = tune_xgboost_params(X_train, y_train, X_val, y_val, task, n_classes, n_trials, seed, device)
    model = fit_xgboost_from_params(X_train, y_train, params, task, n_classes, seed, device)
    return model, params, best_value


def _lgbm_model_from_params(params, task, n_classes=None, seed=42):
    common = dict(**params, random_state=seed, n_jobs=-1, verbosity=-1, subsample_freq=1)
    if task == "classification":
        return LGBMClassifier(objective="binary" if n_classes == 2 else "multiclass", **common)
    return LGBMRegressor(**common)


def tune_lightgbm(X_train, y_train, X_val, y_val, task, n_classes=None, n_trials=50, seed=42):
    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
            "n_estimators": trial.suggest_int("n_estimators", 50, 500),
            "max_depth": trial.suggest_int("max_depth", 1, 5),
            "subsample": trial.suggest_float("subsample", 0.5, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.5, 1.0),
            "min_child_weight": trial.suggest_float("min_child_weight", 1.0, 10.0),
        }
        model = _lgbm_model_from_params(params, task, n_classes, seed)
        model.fit(X_train, y_train)
        if task == "classification":
            prob = model.predict_proba(X_val)
            if n_classes == 2:
                return roc_auc_score(y_val, prob[:, 1])
            return roc_auc_score(y_val, prob, multi_class="ovr", average="macro")
        return r2_score(y_val, model.predict(X_val))
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    model = _lgbm_model_from_params(study.best_params, task, n_classes, seed)
    model.fit(X_train, y_train)
    return model, study.best_params, study.best_value
