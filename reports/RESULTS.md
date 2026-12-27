# Results

All numbers come from the saved outputs under `experiments/`. Tables in `reports/tables`
are rebuilt with `python scripts/build_report_tables.py`.

## 1. Simulation

Settings: `n = 5,000`, 10 Monte Carlo runs, `B = 100`, XGBoost and LightGBM.
In S1 to S7, X1 to X3 are informative and X4, X5 are noise.

### Detection (S1 to S7)

| Scenario | Informative features, mean p | Noise features, mean p |
|---|---|---|
| S1 binary, linear | 0.000 | 0.99 to 1.00 |
| S2 binary, nonlinear | 0.000 | 0.97 to 1.00 |
| S3 continuous, linear | 0.000 | 1.00 |
| S4 continuous, nonlinear | 0.000 | 1.00 |
| S5 correlated informative features | 0.000 | 1.00 |
| S6 correlated noise feature, linear | 0.000 | 1.00 |
| S7 correlated noise feature, nonlinear | 0.000 to 0.004 | 1.00 |

Both backends detect every informative feature in every run and never flag a noise feature.

### Correlation sweep (S8)

Mean p-value of a noise feature built to correlate with all three informative features.

| Correlation | 0.4 | 0.5 | 0.6 | 0.7 | 0.8 | 0.9 |
|---|---:|---:|---:|---:|---:|---:|
| XGBoost | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.196 |
| LightGBM | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 0.040 |

At 0.9 the noise feature is significant at 0.05 in 80% of XGBoost runs and 90% of LightGBM
runs. The test measures association with the target through the fitted model, so a close proxy
of real predictors can pass. It does not establish a unique or direct effect.

![S8](../experiments/simulation/results/xgboost/S8_rho_sweep.png)

### Effect-size sweep (S9)

Share of runs in which a weak feature is detected at 0.05 (XGBoost, features X2 / X3).

| Effect size | 0.10 | 0.12 | 0.14 | 0.16 | 0.18 | 0.20 |
|---|---:|---:|---:|---:|---:|---:|
| X2 | 0.1 | 0.1 | 0.6 | 0.9 | 1.0 | 1.0 |
| X3 | 0.0 | 0.2 | 0.6 | 1.0 | 1.0 | 1.0 |

LightGBM follows the same curve (0.7 at 0.14, 1.0 from 0.16).

![S9](../experiments/simulation/results/xgboost/S9_beta_sweep.png)

### Cardinality (S10)

A pure-noise categorical feature with a growing number of categories.

| Categories | 2 | 5 | 10 | 20 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Raw Total Gain (XGBoost) | 130 | 375 | 573 | 797 | 1,043 | 1,233 | 1,403 |
| Mean p-value | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 | 1.00 |

Raw gain rises with cardinality, which would mislead a plain importance ranking. The null
distribution rises with it, so the p-value does not move. LightGBM behaves the same way.

### Calibration under the null (S11)

Observed false-positive rate over 150 tests (30 replications, 5 null features, `n = 500`).

| Nominal level | 0.01 | 0.05 | 0.10 | 0.20 | 0.50 |
|---|---:|---:|---:|---:|---:|
| XGBoost | 0.033 | 0.067 | 0.107 | 0.180 | 0.447 |
| LightGBM | 0.033 | 0.073 | 0.140 | 0.187 | 0.480 |
| XGBoost, plus-one rule | 0.027 | 0.053 | 0.093 | 0.173 | 0.440 |
| LightGBM, plus-one rule | 0.020 | 0.067 | 0.107 | 0.173 | 0.473 |

Rates track the nominal level, slightly above it at the smallest levels. With `B = 100` the
rule `count / B` returns exactly zero with probability about 1/101 under the null, which
accounts for part of the excess at 0.01; the plus-one rule `(count + 1) / (B + 1)` is closer.

![S11](../experiments/simulation/results/xgboost/S11_calibration.png)

### Runtime (S12) and small samples (S13)

| `B` at `n = 2,000` | 25 | 50 | 100 | 200 |
|---|---:|---:|---:|---:|
| XGBoost, seconds | 2.4 | 4.7 | 9.4 | 18.6 |
| LightGBM, seconds | 1.6 | 3.1 | 6.2 | 12.1 |

Cost is linear in `B` and grows slowly with `n` (8.4 s at `n = 500` to 11.1 s at `n = 5,000`
for XGBoost, `B = 100`, CPU).

At `n = 200` the weakest informative feature is detected in 10% of XGBoost runs and 40% of
LightGBM runs; at `n = 500` in 90% and 100%; from `n = 1,000` always. Noise features are not
flagged at any sample size.

## 2. Real data

Twelve datasets, six models, thresholds 1.00, 0.75, 0.50, 0.25, 0.10. Change is test ROC-AUC
(classification) or R² (regression) minus the same model's all-feature score.

### Change at alpha = 0.10

| Dataset | Task | Features kept | Reduction | XGBoost | LightGBM | CatBoost | Random Forest | TabM | TabTransformer |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Covertype | classification | 45 / 54 | 17% | +0.0001 | -0.0020 | -0.0020 | -0.0001 | +0.0002 | -0.0001 |
| Credit Default | classification | 13 / 21 | 38% | +0.0018 | +0.0015 | -0.0005 | +0.0016 | +0.0069 | -0.0001 |
| HELOC | classification | 11 / 22 | 50% | -0.0040 | -0.0016 | -0.0003 | -0.0010 | -0.0016 | -0.0060 |
| Higgs | classification | 13 / 24 | 46% | -0.0020 | -0.0030 | -0.0039 | +0.0015 | -0.0156 | -0.0147 |
| Jannis | classification | 21 / 54 | 61% | +0.0064 | +0.0047 | +0.0059 | +0.0091 | +0.0021 | +0.0096 |
| Road Safety | classification | 20 / 32 | 38% | -0.0122 | -0.0066 | -0.0092 | -0.0075 | -0.0049 | +0.0054 |
| CPU ACT | regression | 6 / 21 | 71% | -0.0107 | -0.0102 | -0.0083 | -0.0076 | -0.0100 | -0.0090 |
| NASA PHM2008 | regression | 18 / 21 | 14% | -0.0035 | -0.0010 | -0.0043 | -0.0029 | -0.0059 | -0.0043 |
| POL | regression | 11 / 26 | 58% | -0.0312 | -0.0331 | -0.0354 | -0.0337 | -0.0431 | -0.0434 |
| SAT11 HAND | regression | 55 / 116 | 53% | +0.0120 | +0.0016 | +0.0069 | -0.0059 | +0.0007 | -0.0045 |
| Superconduct | regression | 40 / 79 | 49% | +0.0002 | -0.0019 | -0.0026 | -0.0018 | +0.0014 | -0.0008 |
| US Crime | regression | 16 / 126 | 87% | -0.0055 | +0.0067 | +0.0048 | -0.0063 | -0.0113 | +0.0046 |

### Summary at alpha = 0.10

| Model | Classification, mean ΔAUC | Regression, mean ΔR² | Within ±0.01 |
|---|---:|---:|---:|
| XGBoost | -0.0016 | -0.0064 | 8 / 12 |
| LightGBM | -0.0012 | -0.0063 | 10 / 12 |
| CatBoost | -0.0017 | -0.0065 | 11 / 12 |
| Random Forest | +0.0006 | -0.0097 | 11 / 12 |
| TabM | -0.0021 | -0.0114 | 9 / 12 |
| TabTransformer | -0.0010 | -0.0096 | 10 / 12 |

ROC-AUC and R² are different scales, so the two task types are summarized separately.

### Reading the results

- **Performance is largely preserved.** With 14% to 87% of features removed, most
  dataset and model pairs stay within 0.01 of the all-feature score.
- **Subsets transfer.** Features chosen with XGBoost work for other tree ensembles and for
  neural tabular models.
- **Jannis improves for every model** (+0.002 to +0.010) with 61% of features removed.
- **POL degrades for every model** (-0.031 to -0.043 R²) with 58% removed. Here the pruned
  features carried predictive information, so the loss is a property of the subset, not of
  one model.
- **Higgs is model-dependent.** TabM and TabTransformer lose about 0.015 AUC; the tree models
  change by -0.004 to +0.002.

## 3. Limitations

- One 60/20/20 split per dataset. There are no repeated splits or intervals on the real-data
  scores, so differences below about 0.005 should not be interpreted.
- The p-value is defined against a global null (target unrelated to predictors). It is not a
  conditional test, and strongly correlated proxies can be flagged (S8).
- The real-data thresholds are pruning levels. Only 0.10 approaches a conventional level.
- No multiple-testing adjustment is applied across features.
- Cost is `B + 1` fits of the significance model.
