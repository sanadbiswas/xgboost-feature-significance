from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import openml
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OrdinalEncoder

from config import SEED

@dataclass
class PreparedData:
    X_train: np.ndarray
    X_val: np.ndarray
    X_test: np.ndarray
    y_train: np.ndarray
    y_val: np.ndarray
    y_test: np.ndarray
    feature_names: list[str]
    n_classes: Optional[int]


def safe_slug(name: str) -> str:
    return name.lower().replace(" ", "_").replace("-", "_").replace("/", "_")


def normalize_name(name: str) -> str:
    return name.strip().lower().replace("_", " ").replace("-", " ")


def encode_classification_target(y: pd.Series):
    categorical = pd.Categorical(y)
    codes = categorical.codes.astype(np.int32)
    if np.any(codes < 0):
        raise ValueError("Classification target contains unresolved missing values.")
    return codes, [str(v) for v in categorical.categories]


def _subsample(X: pd.DataFrame, y: np.ndarray, cap: Optional[int], task: str):
    if cap is None or len(X) <= cap:
        return X.reset_index(drop=True), np.asarray(y)

    y_arr = np.asarray(y)
    stratify = y_arr if task == "classification" else None
    try:
        X_sub, _, y_sub, _ = train_test_split(
            X, y_arr, train_size=cap, random_state=SEED, stratify=stratify
        )
        return X_sub.reset_index(drop=True), np.asarray(y_sub)
    except ValueError:
        rng = np.random.default_rng(SEED)
        idx = rng.choice(len(X), size=cap, replace=False)
        return X.iloc[idx].reset_index(drop=True), y_arr[idx]


def load_dataset(spec, sample_cap=None):
    ds = openml.datasets.get_dataset(
        spec.openml_id,
        download_data=True,
        download_qualities=False,
        download_features_meta_data=True,
    )
    X, y, _, _ = ds.get_data(
        target=ds.default_target_attribute,
        dataset_format="dataframe",
    )

    X = X.copy().dropna(axis=1, how="all")
    y = pd.Series(y).copy()
    keep = ~y.isna()
    X = X.loc[keep].reset_index(drop=True)
    y = y.loc[keep].reset_index(drop=True)

    if spec.task == "classification":
        y_arr, _ = encode_classification_target(y)
        n_classes = len(np.unique(y_arr))
    else:
        y_num = pd.to_numeric(y, errors="coerce")
        good = ~y_num.isna()
        X = X.loc[good].reset_index(drop=True)
        y_arr = y_num.loc[good].reset_index(drop=True).astype(np.float32).to_numpy()
        n_classes = None

    X, y_arr = _subsample(X, y_arr, sample_cap, spec.task)
    return X, y_arr, n_classes


def split_data(X, y, task):
    stratify = y if task == "classification" else None
    X_trainval, X_test, y_trainval, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=stratify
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


def build_preprocessor(X_train):
    numeric_cols = [
        c for c in X_train.columns if pd.api.types.is_numeric_dtype(X_train[c])
    ]
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]
    transformers = []

    if numeric_cols:
        transformers.append((
            "num",
            Pipeline([("imputer", SimpleImputer(strategy="median"))]),
            numeric_cols,
        ))
    if categorical_cols:
        transformers.append((
            "cat",
            Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OrdinalEncoder(
                    handle_unknown="use_encoded_value", unknown_value=-1
                )),
            ]),
            categorical_cols,
        ))

    transformer = ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return transformer, numeric_cols, categorical_cols


def prepare_dataset(spec, sample_cap=None):
    X, y, n_classes = load_dataset(spec, sample_cap=sample_cap)
    X_train_df, X_val_df, X_test_df, y_train, y_val, y_test = split_data(
        X, y, spec.task
    )
    transformer, numeric_cols, categorical_cols = build_preprocessor(X_train_df)

    X_train = np.asarray(transformer.fit_transform(X_train_df), dtype=np.float32)
    X_val = np.asarray(transformer.transform(X_val_df), dtype=np.float32)
    X_test = np.asarray(transformer.transform(X_test_df), dtype=np.float32)
    feature_names = list(numeric_cols) + list(categorical_cols)

    return PreparedData(
        X_train=X_train,
        X_val=X_val,
        X_test=X_test,
        y_train=np.asarray(y_train),
        y_val=np.asarray(y_val),
        y_test=np.asarray(y_test),
        feature_names=feature_names,
        n_classes=n_classes,
    )


def find_feature_results_root(user_path: Optional[str]) -> Path:
    candidates = []
    if user_path:
        candidates.append(Path(user_path))
    candidates.extend([
        Path("real_data_results"),
        Path("../real_data_results"),
        Path("../xgb_experiment/real_data_results"),
        Path("../../real_data_results"),
    ])
    for p in candidates:
        if p.exists() and p.is_dir():
            return p.resolve()
    raise FileNotFoundError(
        "Could not find real_data_results. Pass --feature-results PATH."
    )


def load_selected_subsets(feature_results_root: Path, dataset_name: str, feature_names):
    path = feature_results_root / safe_slug(dataset_name) / "selected_features_by_alpha.csv"
    if not path.exists():
        raise FileNotFoundError(f"Missing selected-feature file: {path}")

    df = pd.read_csv(path)
    if not {"alpha", "feature"}.issubset(df.columns):
        raise ValueError(f"Unexpected selected-feature schema in {path}")

    feature_set = set(feature_names)
    subsets = {}
    for alpha in (1.00, 0.75, 0.50, 0.25, 0.10):
        names = df.loc[np.isclose(df["alpha"].astype(float), alpha), "feature"].astype(str).tolist()
        if alpha == 1.00 and not names:
            names = list(feature_names)
        missing = [f for f in names if f not in feature_set]
        if missing:
            raise ValueError(
                f"{dataset_name}: {len(missing)} selected features are absent after preprocessing. "
                f"Examples: {missing[:5]}"
            )
        # Preserve the exact preprocessed feature order.
        wanted = set(names)
        ordered = [f for f in feature_names if f in wanted]
        subsets[alpha] = ordered
    return subsets
