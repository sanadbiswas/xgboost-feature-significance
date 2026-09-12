# XGBoost Feature Significance

Code repository for a paper on **target-permutation significance testing for XGBoost feature importance**.

## Method

For each dataset, XGBoost is tuned once on the training/validation split. The selected hyperparameters are then frozen for the significance test. The predictor matrix `X`, XGBoost configuration, and model random seed remain fixed, while only the target `y` is permuted. Feature-level `total_gain` is used as the test statistic and empirical p-values are obtained from the target-permutation null distribution.

Selected feature subsets are evaluated with XGBoost, LightGBM, DNN, TabNet, TabTransformer, and NODE.

## Repository structure

```text
xgboost-feature-significance/
├── README.md
├── LICENSE
├── requirements.txt
├── environment.yml
├── simulation/
├── real_data/
└── smoke_test/
```

## Real-data study

The real-data study uses a 60/20/20 train/validation/test split and evaluates feature subsets at `alpha = 1.00, 0.75, 0.50, 0.25, 0.10`. The final real-data target-permutation study uses 200 permutations. Primary metrics are ROC-AUC for classification and R² for regression.

## Simulation study

The simulation study evaluates calibration, power, correlated predictors, high-cardinality null features, runtime/scalability, small-sample behavior, and related robustness settings. The same final target-permutation rule is used: the XGBoost model seed is fixed across observed and permuted fits so only `y` changes.

## Smoke test

Before running the full real-data experiments, run:

```text
smoke_test/run_real_data_pipeline_smoke_test.ipynb
```

A successful run ends with:

```text
FINAL SMOKE-TEST STATUS: PASS
```

The smoke test verifies the pipeline only and is not used for scientific results.

## Citation

Citation information will be added when the manuscript is publicly available.
