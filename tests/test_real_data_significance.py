"""Unit tests for real-data significance estimation and feature selection."""
import numpy as np
import pandas as pd
import pytest
import xgb_significance as real


def test_real_data_permutation_preserves_X_and_seed(monkeypatch):
    X = pd.DataFrame({"x1": [1., 2., 3., 4.], "x2": [0., 1., 0., 1.]}, index=[4, 6, 8, 10])
    original = X.copy(deep=True)
    y = np.array([0, 1, 0, 1])
    trained_y = []
    seeds = []

    class FakeModel:
        def fit(self, fitted_X, fitted_y):
            assert list(fitted_X.index) == [0, 1, 2, 3]
            assert list(fitted_X.columns) == ["x1", "x2"]
            trained_y.append(np.asarray(fitted_y).copy())
            return self

    def fake_make_xgb(**kwargs):
        seeds.append(kwargs["seed"])
        assert kwargs["n_estimators"] == 20
        return FakeModel()

    importance = iter([[2., 5.], [2., 6.], [3., 5.], [1., 7.]])
    monkeypatch.setattr(real, "make_xgb", fake_make_xgb)
    monkeypatch.setattr(real, "total_gain", lambda model, names: np.asarray(next(importance)))

    result, null = real.run_xgb_target_permutation(
        X, y, task="classification", tuned_params={"n_estimators": 20},
        n_classes=2, n_permutations=3, seed=17
    )
    pd.testing.assert_frame_equal(X, original)
    assert seeds == [17] * 4
    assert null.shape == (3, 2)
    np.testing.assert_array_equal(trained_y[0], y)
    for permuted in trained_y[1:]:
        np.testing.assert_array_equal(np.sort(permuted), np.sort(y))
    p = result.set_index("feature")["p_value"]
    assert p["x1"] == pytest.approx(1 / 3)
    assert p["x2"] == pytest.approx(2 / 3)


def test_missing_tuned_params_rejected():
    with pytest.raises(ValueError, match="tuned_params"):
        real.run_xgb_target_permutation(
            pd.DataFrame({"x": [0, 1]}), [0, 1],
            task="classification", tuned_params=None
        )


def test_select_features_cutoffs_and_fallback():
    pvalues = pd.DataFrame({"feature": ["a", "b", "c"], "p_value": [0.02, 0.2, 0.9]})
    names = ["a", "b", "c"]
    assert real.select_features(pvalues, names, alpha=1.0) == names
    assert real.select_features(pvalues, names, alpha=0.25) == ["a", "b"]
    assert real.select_features(pvalues, names, alpha=0.01) == ["a"]


def test_total_gain_uses_feature_names_and_zero_for_absent():
    class Booster:
        def get_score(self, importance_type):
            assert importance_type == "total_gain"
            return {"f_a": 3.5}

    class Model:
        def get_booster(self):
            return Booster()

    np.testing.assert_array_equal(real.total_gain(Model(), ["f_a", "f_b"]), [3.5, 0.0])
