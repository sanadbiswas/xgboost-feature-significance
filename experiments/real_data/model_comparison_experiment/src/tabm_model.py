import copy
import time

import numpy as np
import optuna
import torch
from sklearn.preprocessing import StandardScaler
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from tabm import TabM

from metrics import classification_metrics, regression_metrics, validation_score


K = 32
BATCH_SIZES = [256, 512, 1024]


def _loader(X, y, task, batch_size, shuffle):
    x_tensor = torch.as_tensor(X, dtype=torch.float32)
    y_tensor = torch.as_tensor(
        y,
        dtype=torch.long if task == "classification" else torch.float32,
    )
    return DataLoader(
        TensorDataset(x_tensor, y_tensor),
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )


def _new_model(n_features, out_dim, params, device):
    return TabM.make(
        n_num_features=n_features,
        cat_cardinalities=None,
        d_out=out_dim,
        k=K,
        n_blocks=params["n_blocks"],
        d_block=params["d_block"],
    ).to(device)


def _loss(logits, target, task, k):
    if task == "classification":
        logits = logits.flatten(0, 1)
        target = target.repeat_interleave(k)
        return nn.functional.cross_entropy(logits, target)

    prediction = logits.squeeze(-1).flatten(0, 1)
    target = target.repeat_interleave(k)
    return nn.functional.mse_loss(prediction, target)


@torch.no_grad()
def _predict(model, X, task, device, batch_size=4096):
    model.eval()
    loader = DataLoader(
        TensorDataset(torch.as_tensor(X, dtype=torch.float32)),
        batch_size=batch_size,
        shuffle=False,
        num_workers=0,
        pin_memory=torch.cuda.is_available(),
    )

    outputs = []
    for (xb,) in loader:
        logits = model(xb.to(device, non_blocking=True), None)
        if task == "classification":
            probabilities = torch.softmax(logits, dim=-1).mean(dim=1)
            outputs.append(probabilities.cpu().numpy())
        else:
            prediction = logits.squeeze(-1).mean(dim=1)
            outputs.append(prediction.cpu().numpy())
    return np.concatenate(outputs, axis=0)


def _train_with_validation(
    X_train,
    y_train,
    X_val,
    y_val,
    task,
    n_classes,
    params,
    seed,
    device,
    max_epochs,
    patience,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    out_dim = n_classes if task == "classification" else 1
    model = _new_model(X_train.shape[1], out_dim, params, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    train_loader = _loader(
        X_train, y_train, task, params["batch_size"], shuffle=True
    )

    best_score = -np.inf
    best_state = None
    best_epoch = 1
    wait = 0

    for epoch in range(1, max_epochs + 1):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, None)
            loss = _loss(logits, yb, task, model.k)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        val_pred = _predict(model, X_val, task, device)
        score = validation_score(task, y_val, val_pred)

        if score > best_score + 1e-6:
            best_score = score
            best_state = copy.deepcopy(model.state_dict())
            best_epoch = epoch
            wait = 0
        else:
            wait += 1
            if wait >= patience:
                break

    if best_state is not None:
        model.load_state_dict(best_state)
    return model, float(best_score), int(best_epoch)


def _train_fixed_epochs(
    X,
    y,
    task,
    n_classes,
    params,
    seed,
    device,
    epochs,
):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    out_dim = n_classes if task == "classification" else 1
    model = _new_model(X.shape[1], out_dim, params, device)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=params["lr"],
        weight_decay=params["weight_decay"],
    )
    train_loader = _loader(X, y, task, params["batch_size"], shuffle=True)

    for _ in range(max(1, int(epochs))):
        model.train()
        for xb, yb in train_loader:
            xb = xb.to(device, non_blocking=True)
            yb = yb.to(device, non_blocking=True)
            optimizer.zero_grad(set_to_none=True)
            logits = model(xb, None)
            loss = _loss(logits, yb, task, model.k)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

    return model


def tune_and_evaluate_tabm(
    X_train,
    y_train,
    X_val,
    y_val,
    X_test,
    y_test,
    task,
    n_classes,
    n_trials=50,
    seed=42,
    device="cuda:0",
    max_epochs=120,
    patience=15,
    progress_prefix="",
):
    start = time.perf_counter()

    x_scaler = StandardScaler()
    Xtr = x_scaler.fit_transform(X_train).astype(np.float32)
    Xv = x_scaler.transform(X_val).astype(np.float32)

    y_scaler = None
    if task == "regression":
        y_scaler = StandardScaler()
        yt = y_scaler.fit_transform(
            np.asarray(y_train).reshape(-1, 1)
        ).reshape(-1)
        yv = y_scaler.transform(
            np.asarray(y_val).reshape(-1, 1)
        ).reshape(-1)
    else:
        yt, yv = y_train, y_val

    def objective(trial):
        params = {
            "n_blocks": trial.suggest_int("n_blocks", 1, 5),
            "d_block": trial.suggest_int("d_block", 64, 1024, step=16),
            "lr": trial.suggest_float("lr", 1e-4, 5e-3, log=True),
            "weight_decay": trial.suggest_float(
                "weight_decay", 1e-6, 1e-1, log=True
            ),
            "batch_size": trial.suggest_categorical(
                "batch_size", BATCH_SIZES
            ),
        }

        _, score, best_epoch = _train_with_validation(
            Xtr,
            yt,
            Xv,
            yv,
            task,
            n_classes,
            params,
            seed,
            device,
            max_epochs,
            patience,
        )
        trial.set_user_attr("best_epoch", best_epoch)
        return score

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

    best_params = dict(study.best_params)
    final_epochs = int(
        study.best_trial.user_attrs.get("best_epoch", max_epochs)
    )

    X_fit_raw = np.concatenate([X_train, X_val], axis=0)
    final_x_scaler = StandardScaler()
    X_fit = final_x_scaler.fit_transform(X_fit_raw).astype(np.float32)
    Xte = final_x_scaler.transform(X_test).astype(np.float32)
    y_fit_raw = np.concatenate([y_train, y_val], axis=0)

    if task == "regression":
        final_y_scaler = StandardScaler()
        y_fit = final_y_scaler.fit_transform(
            y_fit_raw.reshape(-1, 1)
        ).reshape(-1)
    else:
        final_y_scaler = None
        y_fit = y_fit_raw

    model = _train_fixed_epochs(
        X_fit,
        y_fit,
        task,
        n_classes,
        best_params,
        seed,
        device,
        final_epochs,
    )
    pred = _predict(model, Xte, task, device)

    if task == "regression":
        pred = final_y_scaler.inverse_transform(
            pred.reshape(-1, 1)
        ).reshape(-1)

    metrics = (
        classification_metrics(y_test, pred)
        if task == "classification"
        else regression_metrics(y_test, pred)
    )

    return {
        "validation_score": float(study.best_value),
        "best_params": best_params,
        "final_epochs": final_epochs,
        "metrics": metrics,
        "runtime_seconds": float(time.perf_counter() - start),
    }
