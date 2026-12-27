# Simulation study (S1 to S13)

Controlled experiments where the truly informative features are known, run for both
XGBoost and LightGBM.

| ID | Scenario | Question |
|---|---|---|
| S1 | Binary outcome, linear | Agreement with logistic-regression p-values |
| S2 | Binary outcome, nonlinear | Detection where a linear model is misspecified |
| S3 | Continuous outcome, linear, independent features | Baseline detection |
| S4 | Continuous outcome, nonlinear, independent features | Nonlinear detection |
| S5 | Correlated informative features | Detection under multicollinearity |
| S6 | Noise feature correlated with informative ones, linear | False detection of a proxy |
| S7 | Same as S6, nonlinear | False detection of a proxy |
| S8 | Correlation sweep, 0.4 to 0.9 | Where proxy detection begins |
| S9 | Effect-size sweep, 0.10 to 0.20 | Power for weak effects |
| S10 | Noise categorical with 2 to 200 categories | Cardinality bias |
| S11 | All-null data | Calibration of the p-values |
| S12 | Runtime vs permutations and sample size | Cost |
| S13 | Sample sizes from 200 upward | Small-sample behavior |

## Settings

`n = 5,000`, 10 Monte Carlo runs, `B = 100` permutations, base seed 42, 30 calibration
replications, 3 runtime repeats. The exact configuration of the saved run is in
[`results/run_config.json`](results/run_config.json).

## Run

```bash
pip install -r requirements.txt

python src/run_simulation_study.py --smoke                 # quick check, minutes
python src/run_simulation_study.py --device cpu            # full study, both models
python src/run_simulation_study.py --model xgboost --device gpu --gpu-ids 0 1
```

Useful options: `--model {xgboost,lightgbm,both}`, `--permutations`, `--n-runs`, `--n-samples`.

## Outputs

```text
results/
  run_config.json
  all_models_run_level.csv
  xgboost/    *_summary.csv, *_run_level.csv, figures (S8 to S12)
  lightgbm/   same layout
```

Summary files report the mean p-value, its standard error and 95% interval, and the share of
runs in which the feature was significant at 0.05.

## Code

- `src/simulate_data.py`: data generators for every scenario
- `src/target_permutation.py`: the test for both backends
- `src/run_simulation_study.py`: experiment runner and figures
