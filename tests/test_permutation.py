"""Tests for the target-permutation test and its p-values."""

import numpy as np
import pandas as pd
import pytest
from helpers import FAST_PARAMS, make_data

from xgb_feature_significance import (
    DEFAULT_LGBM_PARAMS,
    DEFAULT_XGB_PARAMS,
    default_params,
    empirical_p_values,
    infer_task,
    target_permutation_test,
)


def test_p_value_rules():
    observed = np.array([5.0, 1.0])
    null = np.array([[1.0, 2.0], [2.0, 0.5], [3.0, 1.0], [6.0, 3.0]])
    # '>=' : ties count, so the null value equal to 1.0 is included for the second feature
    assert np.allclose(empirical_p_values(observed, null), [0.25, 0.75])
    assert np.allclose(empirical_p_values(observed, null, "plus_one"), [2 / 5, 4 / 5])
    with pytest.raises(ValueError, match="correction must be"):
        empirical_p_values(observed, null, "other")


def test_zero_gain_feature_has_p_value_one():
    # column 0: never used in any fit; column 1: unused in the observed fit, used in one shuffle
    observed = np.array([0.0, 0.0, 5.0])
    null = np.array([[0.0, 0.0, 1.0], [0.0, 2.0, 1.0], [0.0, 0.0, 1.0]])
    assert np.allclose(empirical_p_values(observed, null), [1.0, 1.0, 0.0])
    assert np.allclose(empirical_p_values(observed, null, "plus_one"), [1.0, 1.0, 0.25])


@pytest.mark.parametrize("backend", ["xgboost", "lightgbm"])
def test_constant_column_is_not_selected(backend):
    pytest.importorskip(backend)
    X, y = make_data()
    X["constant"] = 1.0  # no tree can split on it, so its gain is 0 in every fit
    params = FAST_PARAMS if backend == "xgboost" else {**FAST_PARAMS, "verbosity": -1}
    res = target_permutation_test(X, y, backend=backend, params=params, n_permutations=20)
    assert res.observed_importance["constant"] == 0
    assert res.p_values["constant"] == 1.0
    assert "constant" not in res.selected_features(0.10)
    assert {"x1", "x2", "x3"} <= set(res.selected_features(0.10))


def test_infer_task():
    assert infer_task(["a", "b", "a"]) == "classification"
    assert infer_task([0, 1, 1, 0]) == "classification"
    assert infer_task(np.linspace(0, 1, 50)) == "regression"
    assert infer_task(pd.Series([True, False])) == "classification"
    assert infer_task([0.5, 1.5, 0.5]) == "classification"  # two distinct values


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_detects_signal_and_not_noise(task):
    X, y = make_data(task=task)
    res = target_permutation_test(X, y, task=task, params=FAST_PARAMS, n_permutations=30)
    assert res.null_importance.shape == (30, 5)
    assert res.p_values[["x1", "x2", "x3"]].max() <= 0.05
    assert res.p_values[["noise1", "noise2"]].mean() > res.p_values[["x1", "x2", "x3"]].max()
    assert {"x1", "x2", "x3"} <= set(res.selected_features(0.05))
    frame = res.to_frame()
    assert list(frame.columns) == [
        "feature",
        "observed_total_gain",
        "null_mean_total_gain",
        "null_q95_total_gain",
        "p_value",
    ]
    assert frame["p_value"].between(0, 1).all()


def test_reproducible_and_plus_one_never_zero():
    X, y = make_data()
    a = target_permutation_test(X, y, params=FAST_PARAMS, n_permutations=20, random_state=7)
    b = target_permutation_test(X, y, params=FAST_PARAMS, n_permutations=20, random_state=7)
    assert np.allclose(a.null_importance, b.null_importance)
    plus = a.recompute_p_values("plus_one")
    assert plus.min() >= 1 / 21
    assert (plus >= a.p_values).all()


def test_multiclass_and_string_labels():
    X, _ = make_data()
    y = pd.cut(X["x1"], [-np.inf, -0.5, 0.5, np.inf], labels=["low", "mid", "high"]).astype(str)
    res = target_permutation_test(X, y, params=FAST_PARAMS, n_permutations=15)
    assert res.task == "classification"
    assert res.p_values["x1"] <= 0.1


def test_lightgbm_backend():
    pytest.importorskip("lightgbm")
    X, y = make_data()
    params = dict(n_estimators=40, max_depth=3, num_leaves=7, learning_rate=0.1, n_jobs=1, verbosity=-1)
    res = target_permutation_test(X, y, backend="lightgbm", params=params, n_permutations=20)
    assert res.p_values[["x1", "x2"]].max() <= 0.05


@pytest.mark.parametrize(
    ("change", "message"),
    [
        (dict(n_permutations=0), "n_permutations must be >= 1"),
        (dict(task="ranking"), "task must be"),
        (dict(backend="catboost"), "backend must be"),
        (dict(correction="bonferroni"), "correction must be"),
    ],
)
def test_wrong_options_give_a_clear_error(change, message):
    X, y = make_data(n=50)
    options = {"params": FAST_PARAMS, "n_permutations": 2, **change}
    with pytest.raises(ValueError, match=message):
        target_permutation_test(X, y, **options)


def test_wrong_data_gives_a_clear_error():
    X, y = make_data(n=50)
    with pytest.raises(ValueError, match="different numbers of rows"):
        target_permutation_test(X, y[:-1], params=FAST_PARAMS, n_permutations=2)
    with pytest.raises(ValueError, match="y contains missing values"):
        target_permutation_test(X, np.where(y == 1, np.nan, 0.0), params=FAST_PARAMS, n_permutations=2)
    with pytest.raises(ValueError, match="duplicate column names"):
        target_permutation_test(X.set_axis(list("aabcd"), axis=1), y, params=FAST_PARAMS, n_permutations=2)
    with pytest.raises(ValueError, match="null must have shape"):
        empirical_p_values(np.zeros(3), np.zeros((5, 2)))


def test_default_params_are_copies():
    assert default_params("xgboost") == DEFAULT_XGB_PARAMS
    assert default_params("lightgbm") == DEFAULT_LGBM_PARAMS
    default_params("xgboost")["max_depth"] = 99
    assert DEFAULT_XGB_PARAMS["max_depth"] == 3
    with pytest.raises(ValueError, match="backend must be"):
        default_params("catboost")


def test_array_input_and_progress_messages(capsys):
    X, y = make_data()
    res = target_permutation_test(X.to_numpy(), y, params=FAST_PARAMS, n_permutations=4, verbose=True)
    assert res.feature_names == ["f0", "f1", "f2", "f3", "f4"]
    assert "permutation 4/4" in capsys.readouterr().out


def test_categorical_column():
    X, y = make_data()
    X["group"] = pd.Categorical(np.where(X["x1"] > 0, "high", "low"))
    res = target_permutation_test(X, y, params=FAST_PARAMS, n_permutations=5)
    assert res.p_values.between(0, 1).all()
