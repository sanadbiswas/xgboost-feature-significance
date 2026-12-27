# Experiment Design

## Objective

Evaluate whether XGBoost target-permutation significance can identify smaller
feature subsets while preserving held-out predictive performance.

## Primary significance procedure

1. Split each dataset into 60% train, 20% validation, and 20% test.
2. Fit a fixed XGBoost significance model on the training split.
3. Record feature-wise `total_gain`.
4. Permute the target B times.
5. Refit the identical significance model after each permutation.
6. Record the null `total_gain` distribution for each feature.
7. Compute:

```text
p_j = count(T_j(null) > T_j(observed)) / B
```

Final runs use B = 200.

## Alpha levels

```text
1.00, 0.75, 0.50, 0.25, 0.10
```

Alpha 1.00 is the all-feature baseline.

For alpha < 1.00:

```text
selected = {j : p_j <= alpha}
```

Duplicate feature subsets across alpha levels are evaluated once.

## Downstream validation

For each unique feature subset:

1. Run 50 Optuna trials.
2. Use validation R² for regression.
3. Use validation ROC-AUC for classification.
4. Refit the best XGBoost model on train + validation.
5. Evaluate once on the untouched test set.

## Primary outcomes

Regression:

- selected-feature count
- feature reduction percentage
- test R²
- RMSE
- MAE
- change in test R² relative to all features

Classification:

- selected-feature count
- feature reduction percentage
- test ROC-AUC
- PR-AUC
- Accuracy
- F1
- change in test ROC-AUC relative to all features

## Interpretation

The real-data experiment assesses practical compression and predictive
retention. Statistical validity of the target-permutation procedure should be
assessed primarily through the simulation study.
