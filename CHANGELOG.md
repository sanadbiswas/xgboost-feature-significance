# Changelog

## 1.1.0 (2027-01-01)

### Changed

- The p-value counts ties: `#{null >= observed} / B` instead of `#{null > observed} / B`, and
  likewise for `plus_one`. With the strict rule, a feature that no tree ever used (gain 0 in the
  observed fit and in every shuffle) got `p = 0` and was selected. It now gets `p = 1`. In the
  saved real-data results only features with zero observed gain change.
- scikit-learn 1.6 and XGBoost 2.1.4 or newer are required. Older XGBoost models do not work in a
  pipeline with scikit-learn 1.6.
- `TargetPermutationSelector` follows scikit-learn's input rules. Empty, one-dimensional, sparse or
  complex input gives a clear error. After fitting on an array there is no `feature_names_in_`, and
  `get_feature_names_out()` returns `x0`, `x1`, ... instead of `f0`, `f1`, ...; this removes the
  "X does not have valid feature names" warning.

### Fixed

- `TargetPermutationSelector` accepts missing values inside a pipeline. `transform` used to raise
  "Input X contains NaN".

## 1.0.0

- Version used for the paper (tag `v1.0.0`, commit `3816be7`).
