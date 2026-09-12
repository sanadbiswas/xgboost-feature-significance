from __future__ import annotations
import numpy as np
import pandas as pd
import openml

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, OrdinalEncoder, StandardScaler
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

def safe_name(name: str) -> str:
    return name.lower().replace(" ", "_").replace("/", "_")

def load_openml_dataset(data_id: int):
    ds = openml.datasets.get_dataset(data_id, download_data=True)
    target = ds.default_target_attribute
    if target is None:
        raise ValueError(f"OpenML dataset {data_id} has no default target.")

    X, y, _, _ = ds.get_data(target=target, dataset_format="dataframe")
    y = pd.Series(y)

    keep = y.notna()
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)

    X.columns = [str(c) for c in X.columns]
    return ds, X, y

def prepare_target(X, y, task):
    if task == "classification":
        enc = LabelEncoder()
        yy = pd.Series(enc.fit_transform(y.astype(str)))
        return X.reset_index(drop=True), yy.reset_index(drop=True), enc, len(enc.classes_)

    yy = pd.to_numeric(y, errors="coerce")
    keep = yy.notna()
    X = X.loc[keep].reset_index(drop=True)
    yy = yy.loc[keep].reset_index(drop=True)
    return X, yy, None, None

def sample_rows(X, y, task, sample_size=None, seed=42):
    if sample_size is None or len(X) <= sample_size:
        return X.reset_index(drop=True), y.reset_index(drop=True)

    if task == "classification":
        Xs, _, ys, _ = train_test_split(
            X, y, train_size=sample_size, stratify=y, random_state=seed
        )
        return Xs.reset_index(drop=True), ys.reset_index(drop=True)

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(X), size=sample_size, replace=False)
    return X.iloc[idx].reset_index(drop=True), y.iloc[idx].reset_index(drop=True)

def split_60_20_20(X, y, task, seed=42):
    strat = y if task == "classification" else None

    X_train, X_tmp, y_train, y_tmp = train_test_split(
        X, y, test_size=0.40, stratify=strat, random_state=seed
    )

    strat_tmp = y_tmp if task == "classification" else None
    X_val, X_test, y_val, y_test = train_test_split(
        X_tmp, y_tmp, test_size=0.50, stratify=strat_tmp, random_state=seed
    )

    return (
        X_train.reset_index(drop=True),
        X_val.reset_index(drop=True),
        X_test.reset_index(drop=True),
        y_train.reset_index(drop=True),
        y_val.reset_index(drop=True),
        y_test.reset_index(drop=True),
    )

class TabularPreprocessor:
    def __init__(self):
        self.prep = None
        self.columns = None
        self.transformed_order = None

    def fit(self, X):
        self.columns = list(X.columns)

        cat_cols = [
            c for c in X.columns
            if str(X[c].dtype) == "category"
            or X[c].dtype == "object"
            or X[c].dtype == "bool"
        ]
        num_cols = [c for c in X.columns if c not in cat_cols]
        self.transformed_order = num_cols + cat_cols

        transformers = []

        if num_cols:
            transformers.append((
                "num",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="median")),
                    ("scaler", StandardScaler()),
                ]),
                num_cols,
            ))

        if cat_cols:
            transformers.append((
                "cat",
                Pipeline([
                    ("imputer", SimpleImputer(strategy="most_frequent")),
                    ("encoder", OrdinalEncoder(
                        handle_unknown="use_encoded_value",
                        unknown_value=-1
                    )),
                    ("scaler", StandardScaler()),
                ]),
                cat_cols,
            ))

        self.prep = ColumnTransformer(
            transformers,
            remainder="drop",
            verbose_feature_names_out=False,
        )
        self.prep.fit(X)
        return self

    def transform(self, X):
        X = X[self.columns].copy()
        A = self.prep.transform(X)

        A = pd.DataFrame(
            A,
            columns=self.transformed_order,
        )

        A = A[self.columns].astype(np.float32)
        return A
