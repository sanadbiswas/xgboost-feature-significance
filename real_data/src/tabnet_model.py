from __future__ import annotations
import numpy as np
import optuna
import torch
from torch.optim.lr_scheduler import StepLR
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, r2_score
from pytorch_tabnet.tab_model import TabNetClassifier, TabNetRegressor
from config import MAX_EPOCHS

def tune_tabnet(X_train, y_train, X_val, y_val, task, n_classes=None, n_trials=50, seed=42):
    y_scaler = None
    if task == "regression":
        y_scaler = StandardScaler()
        yt = y_scaler.fit_transform(np.asarray(y_train).reshape(-1,1)).astype(np.float32)
        yv = y_scaler.transform(np.asarray(y_val).reshape(-1,1)).astype(np.float32)
    else:
        yt = np.asarray(y_train).astype(int)
        yv = np.asarray(y_val).astype(int)

    def make(params):
        common = dict(
            n_d=params["n_d"], n_a=params["n_a"], n_steps=params["n_steps"],
            gamma=params["gamma"], n_independent=params["n_independent"],
            n_shared=params["n_shared"], lambda_sparse=1e-4,
            optimizer_fn=torch.optim.Adam,
            optimizer_params={"lr": params["learning_rate"]},
            scheduler_fn=StepLR,
            scheduler_params={"step_size": 10, "gamma": params["scheduler_gamma"]},
            seed=seed, verbose=0,
        )
        return TabNetClassifier(**common) if task == "classification" else TabNetRegressor(**common)

    def objective(trial):
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.001, 0.1, log=True),
            "scheduler_gamma": trial.suggest_float("scheduler_gamma", 0.8, 0.99),
            "n_d": trial.suggest_int("n_d", 6, 64),
            "n_a": trial.suggest_int("n_a", 6, 64),
            "n_steps": trial.suggest_int("n_steps", 3, 10),
            "gamma": trial.suggest_float("gamma", 1.0, 2.0),
            "n_independent": trial.suggest_int("n_independent", 1, 5),
            "n_shared": trial.suggest_int("n_shared", 1, 5),
        }
        m = make(params)
        if task == "classification":
            m.fit(X_train, yt, eval_set=[(X_val, yv)], eval_metric=["auc"] if n_classes == 2 else ["logloss"],
                  max_epochs=MAX_EPOCHS, patience=10, batch_size=256, virtual_batch_size=64)
            prob = m.predict_proba(X_val)
            return roc_auc_score(y_val, prob[:,1]) if n_classes == 2 else roc_auc_score(y_val, prob, multi_class="ovr", average="macro")
        m.fit(X_train, yt, eval_set=[(X_val, yv)], max_epochs=MAX_EPOCHS, patience=10, batch_size=256, virtual_batch_size=64)
        pred = m.predict(X_val).reshape(-1)
        pred = y_scaler.inverse_transform(pred.reshape(-1,1)).reshape(-1)
        return r2_score(y_val, pred)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)

    model = make(study.best_params)
    if task == "classification":
        model.fit(X_train, yt, eval_set=[(X_val, yv)], eval_metric=["auc"] if n_classes == 2 else ["logloss"],
                  max_epochs=MAX_EPOCHS, patience=10, batch_size=256, virtual_batch_size=64)
    else:
        model.fit(X_train, yt, eval_set=[(X_val, yv)], max_epochs=MAX_EPOCHS, patience=10, batch_size=256, virtual_batch_size=64)

    return model, study.best_params, study.best_value, y_scaler

def predict_tabnet(model, X, task, n_classes=None, y_scaler=None):
    if task == "classification":
        return model.predict_proba(X)
    pred = model.predict(X).reshape(-1)
    return y_scaler.inverse_transform(pred.reshape(-1,1)).reshape(-1)
