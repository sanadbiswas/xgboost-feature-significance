import numpy as np
from sklearn.metrics import (
    roc_auc_score,
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    log_loss,
    brier_score_loss,
    r2_score,
    mean_squared_error,
    mean_absolute_error,
)

def classification_auc(y_true, prob):
    prob = np.asarray(prob)
    if prob.ndim == 1:
        return roc_auc_score(y_true, prob)
    if prob.shape[1] == 2:
        return roc_auc_score(y_true, prob[:, 1])
    return roc_auc_score(y_true, prob, multi_class="ovr", average="macro")

def classification_metrics(y_true, prob, threshold=0.5):
    prob = np.asarray(prob)
    if prob.ndim == 2 and prob.shape[1] == 2:
        p1 = prob[:, 1]
    elif prob.ndim == 1:
        p1 = prob
    else:
        pred = np.argmax(prob, axis=1)
        return {
            "auc_roc": float(classification_auc(y_true, prob)),
            "accuracy": float(accuracy_score(y_true, pred)),
            "precision": float(precision_score(y_true, pred, average="macro", zero_division=0)),
            "recall": float(recall_score(y_true, pred, average="macro", zero_division=0)),
            "f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
            "log_loss": float(log_loss(y_true, prob)),
            "brier": np.nan,
        }
    pred = (p1 >= threshold).astype(int)
    return {
        "auc_roc": float(roc_auc_score(y_true, p1)),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "log_loss": float(log_loss(y_true, np.column_stack([1-p1, p1]))),
        "brier": float(brier_score_loss(y_true, p1)),
    }

def regression_metrics(y_true, pred):
    pred = np.asarray(pred).reshape(-1)
    return {
        "r2": float(r2_score(y_true, pred)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, pred))),
        "mae": float(mean_absolute_error(y_true, pred)),
    }
