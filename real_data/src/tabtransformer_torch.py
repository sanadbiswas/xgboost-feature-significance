from __future__ import annotations
import copy
import numpy as np
import optuna
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, r2_score
from config import MAX_EPOCHS, BATCH_SIZE, PATIENCE

class TabTransformer(nn.Module):
    def __init__(self, n_features, out_dim, embed_dim=64, n_heads=4, n_layers=2, dropout=0.1):
        super().__init__()
        self.feature_weight = nn.Parameter(torch.randn(n_features, embed_dim) * 0.02)
        self.feature_bias = nn.Parameter(torch.zeros(n_features, embed_dim))
        enc = nn.TransformerEncoderLayer(
            d_model=embed_dim, nhead=n_heads, dim_feedforward=4*embed_dim,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.encoder = nn.TransformerEncoder(enc, num_layers=n_layers)
        self.norm = nn.LayerNorm(embed_dim)
        self.head = nn.Linear(embed_dim, out_dim)

    def forward(self, x):
        tok = x.unsqueeze(-1) * self.feature_weight.unsqueeze(0) + self.feature_bias.unsqueeze(0)
        h = self.encoder(tok)
        return self.head(self.norm(h.mean(dim=1)))

def _fit(params, X_train, y_train, X_val, y_val, task, n_classes, seed=42):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dim = 1 if (task == "regression" or n_classes == 2) else int(n_classes)

    model = TabTransformer(
        X_train.shape[1], out_dim, params["embed_dim"], params["n_heads"], params["n_layers"]
    ).to(device)

    if task == "classification":
        loss_fn = nn.BCEWithLogitsLoss() if n_classes == 2 else nn.CrossEntropyLoss()
    else:
        loss_fn = nn.MSELoss()

    opt = torch.optim.Adam(model.parameters(), lr=params["learning_rate"])
    Xt = torch.tensor(X_train, dtype=torch.float32)
    Xv = torch.tensor(X_val, dtype=torch.float32).to(device)

    if task == "classification":
        yt = torch.tensor(y_train, dtype=torch.float32 if n_classes == 2 else torch.long)
        yv = torch.tensor(y_val, dtype=torch.float32 if n_classes == 2 else torch.long).to(device)
    else:
        yt = torch.tensor(y_train, dtype=torch.float32)
        yv = torch.tensor(y_val, dtype=torch.float32).to(device)

    loader = DataLoader(TensorDataset(Xt, yt), batch_size=BATCH_SIZE, shuffle=True)
    best_state = copy.deepcopy(model.state_dict())
    best_loss = float("inf")
    bad = 0

    for _ in range(MAX_EPOCHS):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            out = model(xb)
            if task == "classification" and n_classes == 2:
                loss = loss_fn(out.squeeze(1), yb)
            elif task == "regression":
                loss = loss_fn(out.squeeze(1), yb)
            else:
                loss = loss_fn(out, yb)
            loss.backward()
            opt.step()

        model.eval()
        with torch.no_grad():
            out = model(Xv)
            if task == "classification" and n_classes == 2:
                vloss = loss_fn(out.squeeze(1), yv).item()
            elif task == "regression":
                vloss = loss_fn(out.squeeze(1), yv).item()
            else:
                vloss = loss_fn(out, yv).item()

        if vloss < best_loss - 1e-6:
            best_loss = vloss
            best_state = copy.deepcopy(model.state_dict())
            bad = 0
        else:
            bad += 1
            if bad >= PATIENCE:
                break

    model.load_state_dict(best_state)
    return model, device

def _predict_raw(model, X, device):
    model.eval()
    with torch.no_grad():
        return model(torch.tensor(X, dtype=torch.float32).to(device)).cpu().numpy()

def _to_prob(raw, n_classes):
    if n_classes == 2:
        p1 = 1 / (1 + np.exp(-raw.reshape(-1)))
        return np.column_stack([1-p1, p1])
    e = np.exp(raw - raw.max(axis=1, keepdims=True))
    return e / e.sum(axis=1, keepdims=True)

def tune_tabtransformer(X_train, y_train, X_val, y_val, task, n_classes=None, n_trials=50, seed=42):
    y_scaler = None
    if task == "regression":
        y_scaler = StandardScaler()
        yt = y_scaler.fit_transform(np.asarray(y_train).reshape(-1,1)).reshape(-1)
        yv = y_scaler.transform(np.asarray(y_val).reshape(-1,1)).reshape(-1)
    else:
        yt, yv = np.asarray(y_train), np.asarray(y_val)

    def objective(trial):
        embed_dim = trial.suggest_categorical("embed_dim", [32, 64, 128, 256])
        valid_heads = [h for h in [2,4,8,16] if embed_dim % h == 0]
        params = {
            "learning_rate": trial.suggest_float("learning_rate", 0.0001, 0.01, log=True),
            "embed_dim": embed_dim,
            "n_heads": trial.suggest_categorical("n_heads", valid_heads),
            "n_layers": trial.suggest_int("n_layers", 1, 6),
        }
        m, dev = _fit(params, X_train, yt, X_val, yv, task, n_classes, seed)
        raw = _predict_raw(m, X_val, dev)
        if task == "classification":
            prob = _to_prob(raw, n_classes)
            return roc_auc_score(y_val, prob[:,1]) if n_classes == 2 else roc_auc_score(y_val, prob, multi_class="ovr", average="macro")
        pred = y_scaler.inverse_transform(raw.reshape(-1,1)).reshape(-1)
        return r2_score(y_val, pred)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)
    model, device = _fit(study.best_params, X_train, yt, X_val, yv, task, n_classes, seed)
    return model, device, study.best_params, study.best_value, y_scaler

def predict_tabtransformer(model, device, X, task, n_classes=None, y_scaler=None):
    raw = _predict_raw(model, X, device)
    if task == "classification":
        return _to_prob(raw, n_classes)
    return y_scaler.inverse_transform(raw.reshape(-1,1)).reshape(-1)
