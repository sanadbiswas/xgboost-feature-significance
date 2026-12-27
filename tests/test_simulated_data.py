"""Check generated data shapes and deterministic seeds without model fitting."""
import numpy as np
import pandas as pd
import pytest

import simulate_data as sd


@pytest.mark.parametrize("generator", [
    sd.binary_linear,
    sd.binary_nonlinear,
    sd.continuous_linear_independent,
    sd.continuous_nonlinear_independent,
    sd.linear_correlated_true_predictors,
])
def test_data_generator_reproducibility(generator):
    x1, y1, label1 = generator(100, seed=12)
    x2, y2, label2 = generator(100, seed=12)
    pd.testing.assert_frame_equal(x1, x2)
    np.testing.assert_array_equal(y1, y2)
    assert x1.shape == (100, 5)
    assert list(x1.columns) == sd.FEATURES
    assert label1 == label2
    assert np.isfinite(x1.to_numpy()).all()
    assert np.isfinite(y1).all()


def test_correlated_proxy_reproducible():
    X, y, label = sd.irrelevant_correlated_predictor(
        120, seed=9, rho=0.9, nonlinear=True
    )
    X2, y2, _ = sd.irrelevant_correlated_predictor(
        120, seed=9, rho=0.9, nonlinear=True
    )
    pd.testing.assert_frame_equal(X, X2)
    np.testing.assert_array_equal(y, y2)
    assert "0.90" in label


def test_cardinality_levels():
    for categories in (2, 5, 10):
        X, y, _ = sd.cardinality_bias(100, seed=2, n_categories=categories)
        assert len(X) == len(y) == 100
        assert X["X_cat"].nunique() <= categories
        assert X["X_cat"].min() >= 0
        assert X["X_cat"].max() < categories
