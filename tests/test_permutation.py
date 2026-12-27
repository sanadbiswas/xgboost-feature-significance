import numpy as np
import pandas as pd
import pytest

from xgb_feature_significance import (
    TargetPermutationSelector,
    empirical_p_values,
    infer_task,
    target_permutation_test,
)

FAST = dict(n_estimators=40, max_depth=3, learning_rate=0.1, n_jobs=1, verbosity=0)


def make_data(n=600, seed=0, task="classification"):
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=["x1", "x2", "x3", "noise1", "noise2"])
    signal = 2.0 * X["x1"] - 1.5 * X["x2"] + 1.0 * X["x3"]
    if task == "classification":
        y = (signal + rng.normal(size=n) > 0).astype(int)
    else:
        y = signal + rng.normal(size=n)
    return X, np.asarray(y)


def test_p_value_rules():
    observed = np.array([5.0, 1.0])
    null = np.array([[1.0, 2.0], [2.0, 0.5], [3.0, 1.0], [6.0, 3.0]])
    # strict '>' : ties do not count as exceedances
    assert np.allclose(empirical_p_values(observed, null), [0.25, 0.5])
    assert np.allclose(empirical_p_values(observed, null, "plus_one"), [2 / 5, 3 / 5])
    with pytest.raises(ValueError):
        empirical_p_values(observed, null, "other")


def test_infer_task():
    assert infer_task(["a", "b", "a"]) == "classification"
    assert infer_task([0, 1, 1, 0]) == "classification"
    assert infer_task(np.linspace(0, 1, 50)) == "regression"


@pytest.mark.parametrize("task", ["classification", "regression"])
def test_detects_signal_and_not_noise(task):
    X, y = make_data(task=task)
    res = target_permutation_test(X, y, task=task, params=FAST, n_permutations=30)
    assert res.null_importance.shape == (30, 5)
    assert res.p_values[["x1", "x2", "x3"]].max() <= 0.05
    assert res.p_values[["noise1", "noise2"]].mean() > res.p_values[["x1", "x2", "x3"]].max()
    assert {"x1", "x2", "x3"} <= set(res.selected_features(0.05))
    frame = res.to_frame()
    assert list(frame.columns) == [
        "feature", "observed_total_gain", "null_mean_total_gain", "null_q95_total_gain", "p_value",
    ]
    assert frame["p_value"].between(0, 1).all()


def test_reproducible_and_plus_one_never_zero():
    X, y = make_data()
    a = target_permutation_test(X, y, params=FAST, n_permutations=20, random_state=7)
    b = target_permutation_test(X, y, params=FAST, n_permutations=20, random_state=7)
    assert np.allclose(a.null_importance, b.null_importance)
    plus = a.recompute_p_values("plus_one")
    assert plus.min() >= 1 / 21
    assert (plus >= a.p_values).all()


def test_multiclass_and_string_labels():
    X, _ = make_data()
    y = pd.cut(X["x1"], [-np.inf, -0.5, 0.5, np.inf], labels=["low", "mid", "high"]).astype(str)
    res = target_permutation_test(X, y, params=FAST, n_permutations=15)
    assert res.task == "classification"
    assert res.p_values["x1"] <= 0.1


def test_lightgbm_backend():
    pytest.importorskip("lightgbm")
    X, y = make_data()
    params = dict(n_estimators=40, max_depth=3, num_leaves=7, learning_rate=0.1, n_jobs=1, verbosity=-1)
    res = target_permutation_test(X, y, backend="lightgbm", params=params, n_permutations=20)
    assert res.p_values[["x1", "x2"]].max() <= 0.05


def test_selector_in_pipeline():
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline

    X, y = make_data()
    sel = TargetPermutationSelector(alpha=0.05, params=FAST, n_permutations=20)
    Xt = sel.fit_transform(X, y)
    assert 3 <= Xt.shape[1] <= 5
    assert {"x1", "x2", "x3"} <= set(sel.get_feature_names_out())
    pipe = make_pipeline(TargetPermutationSelector(alpha=0.05, params=FAST, n_permutations=20),
                         LogisticRegression())
    assert pipe.fit(X, y).score(X, y) > 0.8


def test_selector_min_features():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    y = rng.integers(0, 2, size=300)
    sel = TargetPermutationSelector(alpha=-1.0, params=FAST, n_permutations=10, min_features=2).fit(X, y)
    assert sel.get_support().sum() == 2


def test_input_validation():
    X, y = make_data(n=50)
    with pytest.raises(ValueError):
        target_permutation_test(X, y[:-1], params=FAST, n_permutations=5)
    with pytest.raises(ValueError):
        target_permutation_test(X, y, params=FAST, n_permutations=0)
