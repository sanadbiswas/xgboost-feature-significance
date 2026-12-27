"""Unit tests for simulation-based target-permutation significance estimation."""
import numpy as np
import pandas as pd
import pytest

import target_permutation_xgb as tpt


def test_strict_greater_than_pvalues_and_fixed_model_seed(monkeypatch):
    X = pd.DataFrame({"signal": [0.1, 0.2, 0.3, 0.4], "noise": [2., 1., 0., -1.]})
    y = np.array([0, 1, 0, 1])
    fit_targets = []
    seeds = []
    gains = iter([
        [2.0, 5.0],  # Observed feature importance.
        [2.0, 6.0],  # Equal importance for the first feature.
        [3.0, 5.0],  # Equal importance for the second feature.
        [1.0, 4.0],
        [4.0, 7.0],
    ])

    class FakeModel:
        def fit(self, fitted_X, fitted_y):
            pd.testing.assert_frame_equal(fitted_X, X)
            fit_targets.append(np.asarray(fitted_y).copy())
            return self

    def fake_make_model(task, params, seed):
        assert task == "classification"
        seeds.append(seed)
        return FakeModel()

    def fake_extract_importance(model, feature_names, importance_type="total_gain"):
        return pd.Series(dict(zip(feature_names, next(gains))), dtype=float)

    monkeypatch.setattr(tpt, "_make_model", fake_make_model)
    monkeypatch.setattr(tpt, "_extract_importance", fake_extract_importance)
    result = tpt.target_permutation_test(X, y, num_permutations=4, seed=19)

    assert seeds == [19] * 5
    np.testing.assert_array_equal(fit_targets[0], y)
    for permuted in fit_targets[1:]:
        np.testing.assert_array_equal(np.sort(permuted), np.sort(y))
    assert result.p_values["signal"] == pytest.approx(0.5)
    assert result.p_values["noise"] == pytest.approx(0.5)
    assert result.significant_features(alpha=0.5) == ["signal", "noise"]
    assert result.significant_features(alpha=0.49) == []
    assert list(result.to_frame().columns) == ["feature", "observed_total_gain", "p_value"]


def test_no_permutation_exceeds_observed_returns_zero(monkeypatch):
    X = pd.DataFrame({"x": [1., 2., 3.]})
    y = np.array([1., 2., 3.])

    class FakeModel:
        def fit(self, *_):
            return self

    monkeypatch.setattr(tpt, "_make_model", lambda *args: FakeModel())
    scores = iter([10., 10., 4., 9.])
    monkeypatch.setattr(
        tpt, "_extract_importance",
        lambda model, names: pd.Series({"x": next(scores)}, dtype=float)
    )
    result = tpt.target_permutation_test(
        X, y, task="regression", num_permutations=3
    )
    assert result.p_values["x"] == 0.0


def test_importance_name_fallback_and_missing_features():
    class Booster:
        def get_score(self, importance_type):
            assert importance_type == "total_gain"
            return {"A": 4.0, "f1": 2.5}

    class Model:
        def get_booster(self):
            return Booster()

    importance = tpt._extract_importance(Model(), ["A", "B", "C"])
    assert importance.to_dict() == {"A": 4.0, "B": 2.5, "C": 0.0}


def test_invalid_task_rejected():
    with pytest.raises(ValueError, match="task must"):
        tpt._make_model("unknown", {}, seed=42)
