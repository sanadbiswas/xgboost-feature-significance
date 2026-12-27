# Stage 1: XGBoost significance and evaluation

Runs the target-permutation test on each dataset's training split, derives the feature subsets
for every threshold, and evaluates tuned XGBoost models on them.

## Run

```bash
pip install -r requirements.txt

python src/run_experiment.py --list                          # datasets
python src/run_experiment.py --dataset "CPU ACT" --smoke     # quick check
python src/run_experiment.py --dataset "CPU ACT"             # one dataset
python src/run_experiment.py --both                          # all twelve
```

Options: `--classification`, `--regression`, `--permutations` (default 200), `--trials`
(default 50), `--cpu`, `--overwrite`. Finished datasets are skipped on restart.

## Significance model

Fixed for the observed fit and every permuted fit:
`n_estimators=500, max_depth=2, learning_rate=0.03, subsample=1.0, colsample_bytree=1.0,
min_child_weight=5, gamma=0.05, reg_alpha=0.05, reg_lambda=1.0`.

p-value: `count(null > observed) / B`.

## Outputs

```text
real_data_results/
  all_alpha_results.csv                  test metrics, 12 datasets x 5 thresholds
  all_feature_pvalues.csv                p-value of every feature
  all_selected_features_by_alpha.csv
  paper_table_feature_counts.csv
  paper_table_primary_performance.csv
  <dataset>/
    experiment_settings.json             full configuration and software versions
    feature_pvalues.csv
    selected_features_by_alpha.csv
    observed_total_gain.npy, null_total_gain.npy
    feature_count_vs_alpha.png, performance_vs_alpha.png
```

Design details are in [`docs/experiment_design.md`](docs/experiment_design.md).
