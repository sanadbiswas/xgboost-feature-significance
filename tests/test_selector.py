"""Tests for the scikit-learn selector."""

import numpy as np
import pandas as pd
import pytest
from helpers import FAST_PARAMS, make_data
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.utils.estimator_checks import parametrize_with_checks
from xgboost import XGBClassifier

from xgb_feature_significance import TargetPermutationSelector


def test_selector_in_pipeline():
    X, y = make_data()
    sel = TargetPermutationSelector(alpha=0.05, params=FAST_PARAMS, n_permutations=20)
    Xt = sel.fit_transform(X, y)
    assert 3 <= Xt.shape[1] <= 5
    assert {"x1", "x2", "x3"} <= set(sel.get_feature_names_out())
    pipe = make_pipeline(
        TargetPermutationSelector(alpha=0.05, params=FAST_PARAMS, n_permutations=20), LogisticRegression()
    )
    assert pipe.fit(X, y).score(X, y) > 0.8


@pytest.mark.parametrize("as_frame", [True, False])
def test_selector_accepts_missing_values_in_pipeline(as_frame):
    X, y = make_data()
    X.loc[::7, "x1"] = np.nan
    X.loc[::5, "noise1"] = np.nan
    X = X if as_frame else X.to_numpy()
    sel = TargetPermutationSelector(alpha=0.05, params=FAST_PARAMS, n_permutations=20)
    pipe = make_pipeline(sel, XGBClassifier(**FAST_PARAMS)).fit(X, y)
    assert pipe[0].get_support()[:3].all()
    assert np.isnan(np.asarray(pipe[0].transform(X))).any()  # passed through, not filled
    assert pipe.score(X, y) > 0.8


@parametrize_with_checks(
    [TargetPermutationSelector(n_permutations=3, params=dict(n_estimators=5, n_jobs=1, verbosity=0))]
)
def test_selector_follows_scikit_learn_rules(estimator, check):
    check(estimator)


def test_selector_min_features():
    rng = np.random.default_rng(1)
    X = pd.DataFrame(rng.normal(size=(300, 4)), columns=list("abcd"))
    y = rng.integers(0, 2, size=300)
    sel = TargetPermutationSelector(alpha=-1.0, params=FAST_PARAMS, n_permutations=10, min_features=2).fit(
        X, y
    )
    assert sel.get_support().sum() == 2


def test_selector_names_follow_the_input():
    X, y = make_data()
    sel = TargetPermutationSelector(params=FAST_PARAMS, n_permutations=5).fit(X, y)
    assert list(sel.feature_names_in_) == list(X.columns)
    sel.fit(X.to_numpy(), y)
    assert not hasattr(sel, "feature_names_in_")
    with pytest.raises(ValueError, match="at least one row"):
        sel.fit(X.iloc[:0], y[:0])
