"""scikit-learn compatible feature selector built on the target-permutation test."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from sklearn.base import BaseEstimator
from sklearn.feature_selection import SelectorMixin
from sklearn.utils import Tags
from sklearn.utils.validation import check_array, check_is_fitted

from .permutation import Backend, Correction, Task, target_permutation_test


class TargetPermutationSelector(SelectorMixin, BaseEstimator):
    """Keep the features whose target-permutation p-value is at most ``alpha``.

    Works inside a :class:`sklearn.pipeline.Pipeline`, so the test is refitted on
    the training part of every cross-validation fold and never sees held-out rows.
    Missing values are accepted and passed through, because XGBoost and LightGBM
    handle them; the next step of the pipeline must accept them too.

    Parameters
    ----------
    alpha : float, default=0.10
        Features with p <= alpha are kept. In the paper, alpha is used as a
        pruning threshold (1.00, 0.75, 0.50, 0.25, 0.10), not only as a
        conventional significance level.
    task, backend, params, n_permutations, correction, random_state
        Passed to :func:`xgb_feature_significance.target_permutation_test`.
    min_features : int, default=1
        If fewer features pass, the ``min_features`` with the smallest p-values
        (ties broken by larger observed gain) are kept, so the downstream model
        always receives input.

    Attributes
    ----------
    result_ : TargetPermutationResult
    p_values_ : ndarray of shape (n_features,)
    n_features_in_ : int
    feature_names_in_ : ndarray of str
        Only set when ``X`` is a DataFrame with text column names.

    """

    def __init__(
        self,
        alpha: float = 0.10,
        *,
        task: Task = "auto",
        backend: Backend = "xgboost",
        params: dict | None = None,
        n_permutations: int = 200,
        correction: Correction = "none",
        random_state: int = 42,
        min_features: int = 1,
    ) -> None:
        self.alpha = alpha
        self.task = task
        self.backend = backend
        self.params = params
        self.n_permutations = n_permutations
        self.correction = correction
        self.random_state = random_state
        self.min_features = min_features

    def fit(self, X: pd.DataFrame | ArrayLike, y: ArrayLike) -> TargetPermutationSelector:
        """Run the permutation test on ``X`` and ``y`` and store the p-values."""
        if y is None:
            raise ValueError("requires y to be passed, but the target y is None")
        names = None
        if isinstance(X, pd.DataFrame):
            if 0 in X.shape:
                raise ValueError(f"X must have at least one row and one column, got shape={X.shape}")
            if all(isinstance(c, str) for c in X.columns):
                names = np.asarray(X.columns, dtype=object)
        else:
            values: np.ndarray = check_array(X, ensure_all_finite="allow-nan", estimator=self)
            X = pd.DataFrame(values, columns=[f"f{j}" for j in range(values.shape[1])])
        self.result_ = target_permutation_test(
            X,
            y,
            task=self.task,
            backend=self.backend,
            params=self.params,
            n_permutations=self.n_permutations,
            correction=self.correction,
            random_state=self.random_state,
        )
        # scikit-learn's rule: this attribute exists only if X came with text column names.
        if names is not None:
            self.feature_names_in_ = names
        elif hasattr(self, "feature_names_in_"):
            del self.feature_names_in_
        self.n_features_in_ = X.shape[1]
        self.p_values_ = self.result_.p_values.to_numpy()
        return self

    def __sklearn_tags__(self) -> Tags:
        """Tell scikit-learn that missing values are allowed and that y is needed."""
        tags = super().__sklearn_tags__()
        tags.input_tags.allow_nan = True
        tags.target_tags.required = True
        return tags

    def _get_support_mask(self) -> np.ndarray:
        """Return True for every feature that is kept."""
        check_is_fitted(self, "p_values_")
        mask = self.p_values_ <= self.alpha
        k = min(int(self.min_features), len(mask))
        if mask.sum() < k:
            gain = self.result_.observed_importance.to_numpy()
            order = np.lexsort((-gain, self.p_values_))
            mask = np.zeros_like(mask, dtype=bool)
            mask[order[:k]] = True
        return mask
