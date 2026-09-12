from __future__ import annotations
import numpy as np
import optuna
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import roc_auc_score, r2_score
from config import MAX_EPOCHS, BATCH_SIZE, PATIENCE

def build_dnn(trial, n_features, task, n_classes):
    lr = trial.suggest_float("learning_rate", 0.001, 0.1, log=True)
    n_layers = trial.suggest_int("n_layers", 1, 5)
    dropout = trial.suggest_float("dropout", 0.1, 0.6)

    inp = keras.Input(shape=(n_features,))
    x = inp
    for i in range(n_layers):
        units = trial.suggest_int(f"units_{i}", 50, 500)
        x = layers.Dense(units, activation="relu")(x)
        x = layers.Dropout(dropout)(x)

    if task == "classification":
        if n_classes == 2:
            out = layers.Dense(1, activation="sigmoid")(x)
            loss = "binary_crossentropy"
        else:
            out = layers.Dense(n_classes, activation="softmax")(x)
            loss = "sparse_categorical_crossentropy"
    else:
        out = layers.Dense(1)(x)
        loss = "mse"

    model = keras.Model(inp, out)
    model.compile(optimizer=keras.optimizers.Adam(lr), loss=loss)
    return model

class FixedTrial:
    def __init__(self, params):
        self.params = params
    def suggest_float(self, name, low, high, log=False):
        return self.params[name]
    def suggest_int(self, name, low, high):
        return self.params[name]

def _score(task, n_classes, y_true, pred, y_scaler=None):
    if task == "classification":
        if n_classes == 2:
            p1 = pred.reshape(-1)
            return roc_auc_score(y_true, p1)
        return roc_auc_score(y_true, pred, multi_class="ovr", average="macro")
    pred_orig = y_scaler.inverse_transform(pred.reshape(-1,1)).reshape(-1)
    return r2_score(y_true, pred_orig)

def _predict_for_metrics(task, n_classes, pred, y_scaler=None):
    if task == "classification":
        if n_classes == 2:
            p1 = pred.reshape(-1)
            return np.column_stack([1-p1, p1])
        return pred
    return y_scaler.inverse_transform(pred.reshape(-1,1)).reshape(-1)

def tune_dnn(X_train, y_train, X_val, y_val, task, n_classes=None, n_trials=50, seed=42):
    y_scaler = None
    if task == "regression":
        y_scaler = StandardScaler()
        yt = y_scaler.fit_transform(np.asarray(y_train).reshape(-1,1)).reshape(-1)
        yv = y_scaler.transform(np.asarray(y_val).reshape(-1,1)).reshape(-1)
    else:
        yt, yv = np.asarray(y_train), np.asarray(y_val)

    def objective(trial):
        tf.keras.backend.clear_session()
        tf.keras.utils.set_random_seed(seed)
        model = build_dnn(trial, X_train.shape[1], task, n_classes)
        es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
        model.fit(X_train, yt, validation_data=(X_val, yv), epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, verbose=0, callbacks=[es])
        pred = model.predict(X_val, verbose=0)
        return _score(task, n_classes, y_val, pred, y_scaler)

    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=n_trials)

    tf.keras.backend.clear_session()
    tf.keras.utils.set_random_seed(seed)
    model = build_dnn(FixedTrial(study.best_params), X_train.shape[1], task, n_classes)
    es = keras.callbacks.EarlyStopping(monitor="val_loss", patience=PATIENCE, restore_best_weights=True)
    model.fit(X_train, yt, validation_data=(X_val, yv), epochs=MAX_EPOCHS, batch_size=BATCH_SIZE, verbose=0, callbacks=[es])

    return model, study.best_params, study.best_value, y_scaler

def predict_dnn(model, X, task, n_classes=None, y_scaler=None):
    pred = model.predict(X, verbose=0)
    return _predict_for_metrics(task, n_classes, pred, y_scaler)
