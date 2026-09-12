# Real-Data Study

Final real-data pipeline for XGBoost target-permutation feature significance.

## Design

- OpenML datasets
- 60/20/20 train/validation/test split
- XGBoost tuned once before the significance test
- full training set used for target permutation
- fixed XGBoost hyperparameters and fixed model seed across observed and permuted fits
- only `y` is permuted
- 200 permutations
- feature statistic: `total_gain`
- feature subsets evaluated at alpha = 1.00, 0.75, 0.50, 0.25, 0.10
- predictive models: XGBoost, LightGBM, DNN, TabNet, TabTransformer, NODE
- primary metrics: ROC-AUC for classification and R² for regression

Source code is in `src/`.
