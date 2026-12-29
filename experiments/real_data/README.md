# Real-data benchmark

Twelve OpenML datasets, six models, five thresholds: 360 results.

| Task | Dataset | Rows | Features | OpenML ID |
|---|---|---:|---:|---:|
| Classification | HELOC | 10,000 | 22 | [45026](https://www.openml.org/d/45026) |
| Classification | Covertype (7 classes) | 581,012 | 54 | [150](https://www.openml.org/d/150) |
| Classification | Higgs | 940,160 | 24 | [44129](https://www.openml.org/d/44129) |
| Classification | Road Safety | 111,762 | 32 | [45038](https://www.openml.org/d/45038) |
| Classification | Credit Default | 13,272 | 21 | [45036](https://www.openml.org/d/45036) |
| Classification | Jannis | 57,580 | 54 | [45021](https://www.openml.org/d/45021) |
| Regression | CPU ACT | 8,192 | 21 | [44132](https://www.openml.org/d/44132) |
| Regression | POL | 15,000 | 26 | [44133](https://www.openml.org/d/44133) |
| Regression | Superconduct | 21,263 | 79 | [44148](https://www.openml.org/d/44148) |
| Regression | NASA PHM2008 | 45,918 | 21 | [42821](https://www.openml.org/d/42821) |
| Regression | SAT11 HAND | 4,440 | 116 | [41980](https://www.openml.org/d/41980) |
| Regression | US Crime | 1,994 | 126 | [42730](https://www.openml.org/d/42730) |

## Protocol

1. Split each dataset 60/20/20 into train, validation and test (seed 42).
2. Run the XGBoost target-permutation test on the training split only (`B = 200`).
   The XGBoost and LightGBM versions of the test agreed closely in simulation, so the
   real-data study uses the XGBoost version alone.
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
