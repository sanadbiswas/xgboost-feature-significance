# Real-data benchmark

Twelve OpenML datasets, six models, five thresholds: 360 results.

| Classification | OpenML ID | Regression | OpenML ID |
|---|---:|---|---:|
| HELOC | 45026 | CPU ACT | 44132 |
| Covertype | 150 | POL | 44133 |
| Higgs | 44129 | Superconduct | 44148 |
| Road Safety | 45038 | NASA PHM2008 | 42821 |
| Credit Default | 45036 | SAT11 HAND | 41980 |
| Jannis | 45021 | US Crime | 42730 |

## Protocol

1. Split each dataset 60/20/20 into train, validation and test (seed 42).
2. Run the XGBoost target-permutation test on the training split only (`B = 200`).
3. For each threshold `alpha` in 1.00, 0.75, 0.50, 0.25, 0.10 keep the features with `p <= alpha`.
   `alpha = 1.00` is the all-feature baseline.
4. For every model and every distinct feature subset, tune with Optuna (50 trials) on the
   validation split, refit on train + validation, and score once on the test split.

The thresholds are pruning levels, not claims of conventional statistical significance.

## Two stages

| Folder | What it does | Results |
|---|---|---|
| [`xgb_experiment`](xgb_experiment) | Significance test, feature subsets, XGBoost evaluation | `real_data_results/` |
| [`model_comparison_experiment`](model_comparison_experiment) | LightGBM, CatBoost, Random Forest, TabM, TabTransformer on the same subsets | `model_comparison_results/` |

Run `xgb_experiment` first; the second stage reads its `selected_features_by_alpha.csv` files.

Metrics: ROC-AUC (macro one-vs-rest for multiclass), PR-AUC, accuracy and F1 for classification;
R², RMSE and MAE for regression. Combined tables across all six models are built by
`scripts/build_report_tables.py` into [`reports/tables`](../../reports/tables).
