# Stage 2: model comparison on the selected feature subsets

Evaluates LightGBM, CatBoost, Random Forest, TabM and TabTransformer on the feature subsets
produced in stage 1. Feature significance is not recomputed here.

## Run

```bash
pip install -r requirements.txt

# quick check
python src/run_models.py --models lightgbm catboost random_forest --device cpu --both --smoke

# full runs
python src/run_models.py --models lightgbm catboost random_forest --device cpu --both
python src/run_models.py --models tabm --device cuda:0 --both
python src/run_models.py --models tabtransformer --device cuda:1 --both

# merge per-model results
python src/run_models.py --combine
```

Options: `--dataset NAME`, `--trials` (default 50), `--cpu-threads`, `--feature-results PATH`,
`--overwrite`. Finished dataset and threshold rows are skipped on restart.

## Settings

- seed 42, split 60/20/20, thresholds 1.00, 0.75, 0.50, 0.25, 0.10
- 50 Optuna trials per distinct feature subset; identical subsets are evaluated once and reused
- tree models are refit on train + validation before the single test evaluation
- neural models use early stopping while tuning and are refit on train + validation for the
  selected number of epochs; regression targets are standardized internally
- TabM uses `k = 32` ensemble members; batch sizes 256, 512 and 1024 are searched

## Outputs

```text
model_comparison_results/
  all_model_results.csv                  300 rows: 5 models x 12 datasets x 5 thresholds
  <model>/results.csv
  <model>/<dataset>/alpha_results.csv
  <model>/<dataset>/subset_<id>_best_params.json
```

Change columns compare each model with its own all-feature result on the same dataset.
