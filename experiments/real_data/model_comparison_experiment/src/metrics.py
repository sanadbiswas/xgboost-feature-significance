import math
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    mean_absolute_error,
    mean_squared_error,
    r2_score,
    roc_auc_score,
)
from sklearn.preprocessing import LabelBinarizer


def classification_metrics(y_true, proba):
    proba = np.asarray(proba)
    classes = np.unique(y_true)
    n_classes = len(classes)

    if n_classes == 2:
        p1 = proba if proba.ndim == 1 else proba[:, 1]
        pred = (p1 >= 0.5).astype(int)
        return {
            "roc_auc": float(roc_auc_score(y_true, p1)),
            "pr_auc": float(average_precision_score(y_true, p1)),
            "accuracy": float(accuracy_score(y_true, pred)),
            "f1": float(f1_score(y_true, pred, zero_division=0)),
        }

    pred = np.argmax(proba, axis=1)
    lb = LabelBinarizer()
    lb.fit(np.arange(n_classes))
    y_bin = lb.transform(y_true)
    if y_bin.ndim == 1:
        y_bin = np.column_stack([1 - y_bin, y_bin])

    return {
        "roc_auc": float(roc_auc_score(
            y_true, proba, multi_class="ovr", average="macro"
        )),
        "pr_auc": float(average_precision_score(y_bin, proba, average="macro")),
        "accuracy": float(accuracy_score(y_true, pred)),
        "f1": float(f1_score(y_true, pred, average="macro", zero_division=0)),
    }


def regression_metrics(y_true, pred):
    pred = np.asarray(pred).reshape(-1)
    return {
        "r2": float(r2_score(y_true, pred)),
        "rmse": float(math.sqrt(mean_squared_error(y_true, pred))),
        "mae": float(mean_absolute_error(y_true, pred)),
    }


def validation_score(task, y_true, prediction):
    if task == "classification":
        return classification_metrics(y_true, prediction)["roc_auc"]
    return regression_metrics(y_true, prediction)["r2"]
