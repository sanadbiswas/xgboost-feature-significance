# xgboost-feature-significance

[![CI](https://github.com/sanadbiswas/xgboost-feature-significance/actions/workflows/ci.yml/badge.svg)](https://github.com/sanadbiswas/xgboost-feature-significance/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**Separate real signal from noise in XGBoost and LightGBM feature importance.**

Code, results and library for the paper

> **A Target-Permutation Significance Test for Feature Importance in Gradient-Boosted Trees:
> Evidence from XGBoost and LightGBM**
> Sanad Biswas, Kasun Abeyratne, Ram Kishore Mukherjee, Gihara N. Wickramatunge, Riaj Mahmud

Gradient-boosting models rank features, but a ranking does not say which features carry real
signal and which are noise that happened to get split on. This library attaches an empirical
p-value to every feature's Total Gain using a target-permutation test, and ships a
scikit-learn selector that keeps the features that pass.

The repository also contains the complete experiments behind the paper:
13 simulation studies and a 12-dataset, 6-model benchmark, with code and results.

## How it works

1. Fit the model on `(X, y)` and record each feature's Total Gain.
2. Shuffle `y`, keep `X` fixed, refit the identical model, record Total Gain again. Repeat `B` times.
3. For each feature, the p-value is the share of shuffled fits whose gain is at least as large as the observed gain.
   A feature the model never uses gets a p-value of 1.

Only `y` changes between fits. Hyperparameters and the model seed are held fixed, and the
correlation structure of `X` is preserved. Total Gain is XGBoost's own statistic; the
contribution here is the calibrated reference distribution around it.

## Install

```bash
pip install xgb-feature-significance
pip install "xgb-feature-significance[lightgbm]"    # with LightGBM support
```

To get the exact version used for the paper:

```bash
pip install git+https://github.com/sanadbiswas/xgboost-feature-significance.git@v1.0.0
```

## Quickstart

```python
from xgb_feature_significance import target_permutation_test

result = target_permutation_test(X_train, y_train, n_permutations=200)

result.to_frame()                 # feature, observed gain, null mean, null 95th pct, p-value
result.selected_features(0.05)    # features with p <= 0.05
result.null_importance            # (B, n_features) null distribution, for plots or audits
```

The task (classification, including multiclass, or regression) is inferred from `y`.
Pass `backend="lightgbm"` to use LightGBM.

### In a scikit-learn pipeline

```python
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import cross_val_score
from xgboost import XGBClassifier
from xgb_feature_significance import TargetPermutationSelector

pipe = make_pipeline(
    TargetPermutationSelector(alpha=0.10, n_permutations=200),
    XGBClassifier(),
)
cross_val_score(pipe, X, y, cv=5, scoring="roc_auc")   # selection is refit inside every fold
```

### From the command line

```bash
xgb-significance --data train.csv --target churned --alpha 0.10 --out pvalues.csv
```

A runnable example is in [`examples/quickstart.py`](https://github.com/sanadbiswas/xgboost-feature-significance/blob/main/examples/quickstart.py).

## Practical guidance

| Question | Answer |
|---|---|
| How many permutations? | The smallest non-zero p-value is `1/B`. Use `B >= 100`; the paper uses 100 (simulation) and 200 (real data). |
| What does it cost? | `B + 1` model fits. Runtime is linear in `B`: about 9 s for `B = 100` at `n = 2,000` on CPU with XGBoost, 6 s with LightGBM. |
| Which data do I run it on? | Training data only. Keep validation and test rows out of feature selection. |
| What about missing values? | The test and the selector accept them, as XGBoost and LightGBM do. |
| Which p-value rule? | `correction="none"` (default) is `#{null >= observed} / B`. Version 1.0.0 used a strict `>`, which gave `p = 0` to features no tree ever used; the saved results in this repository were produced with that rule. `correction="plus_one"` gives `(count + 1) / (B + 1)`, never returns zero, and is the safer choice when p-values feed a multiple-testing procedure. |
| How small can `n` be? | Weak effects are missed at `n = 200`; power is restored by `n = 500` to `1,000` in the simulations. |

### What a p-value here does not mean

- It tests importance against "`y` is unrelated to `X`". It is not a test of a feature's unique
  contribution given the other features, and it is not causal evidence.
- A noise feature that is very strongly correlated with real predictors can be flagged. In the
  simulations this starts at correlation 0.9 (flagged in 80% of XGBoost runs and 90% of LightGBM
  runs); at 0.8 and below it is never flagged.
- Dropping non-significant features preserves accuracy on most datasets, not all. See POL below.

## Results

The results below are the paper's and were produced with version 1.0.0 (commit `3816be7`).
See [`CHANGELOG.md`](https://github.com/sanadbiswas/xgboost-feature-significance/blob/v1.1.0/CHANGELOG.md) for what the corrected rule in 1.1.0 changes.

Full tables are in [`reports/tables`](https://github.com/sanadbiswas/xgboost-feature-significance/tree/main/reports/tables) and the write-up is in
[`reports/RESULTS.md`](https://github.com/sanadbiswas/xgboost-feature-significance/blob/main/reports/RESULTS.md).

### Simulation (13 studies, XGBoost and LightGBM)

| Finding | Evidence |
|---|---|
| Real features are detected, noise is not | S1 to S7: informative features `p <= 0.004`, noise features `p >= 0.97`, in linear, nonlinear and correlated settings |
| Cardinality bias in raw gain does not reach the p-value | S10: raw gain of a pure-noise categorical grows 11x from 2 to 200 categories (130 to 1,403); its p-value stays at 1.0 |
| p-values are close to calibrated under the null | S11: false-positive rate 0.067 at 0.05 and 0.107 at 0.10 (XGBoost, 150 tests) |
| Sensitivity to weak effects | S9: detection turns on between effect sizes 0.14 and 0.16 and is complete by 0.18 |
| Limit under strong correlation | S8: a correlated noise feature is flagged only at correlation 0.9 |

<p>
<img src="https://raw.githubusercontent.com/sanadbiswas/xgboost-feature-significance/main/experiments/simulation/results/xgboost/S10_cardinality_bias_sweep.png" width="49%" alt="Cardinality sweep">
<img src="https://raw.githubusercontent.com/sanadbiswas/xgboost-feature-significance/main/experiments/simulation/results/xgboost/S11_calibration.png" width="49%" alt="Null calibration">
</p>

### Real data (12 OpenML datasets, 6 models)

Features are selected once with the XGBoost test on the training split, then the same subsets
are given to six tuned models. Change is test ROC-AUC (classification) or R² (regression)
relative to the same model trained on all features, at `alpha = 0.10`.

| Model | Mean change, classification | Mean change, regression | Datasets within ±0.01 |
|---|---:|---:|---:|
| XGBoost | -0.0016 | -0.0064 | 8 / 12 |
| LightGBM | -0.0012 | -0.0063 | 10 / 12 |
| CatBoost | -0.0017 | -0.0065 | 11 / 12 |
| Random Forest | +0.0006 | -0.0097 | 11 / 12 |
| TabM | -0.0021 | -0.0114 | 9 / 12 |
| TabTransformer | -0.0010 | -0.0096 | 10 / 12 |

Between 14% and 87% of features are removed (about half on average).

- **Transfers across architectures.** Subsets chosen with XGBoost hold up for other tree
  ensembles and for neural tabular models.
- **Jannis** improves for all six models (+0.002 to +0.010) with 61% fewer features.
- **POL** is the counterexample: every model loses 0.03 to 0.04 R² with 58% fewer features.
- **Higgs** is model-dependent: the two neural models lose about 0.015 AUC, the tree models at most 0.004.

Each dataset uses a single 60/20/20 split, so differences below roughly 0.005 should be read as noise.

## Repository layout

```text
src/xgb_feature_significance/   library: permutation test, sklearn selector, CLI
tests/                          unit tests
examples/                       quickstart
experiments/
  simulation/                   S1 to S13 for XGBoost and LightGBM: code and results
  real_data/
    xgb_experiment/             significance test and XGBoost evaluation on 12 datasets
    model_comparison_experiment/  LightGBM, CatBoost, Random Forest, TabM, TabTransformer
scripts/build_report_tables.py  rebuilds reports/tables from saved outputs
scripts/make_paper_figures.py   redraws the paper's figures into reports/figures
reports/                        summary tables, figures and results write-up
```

## Reproducing the paper

```bash
git clone https://github.com/sanadbiswas/xgboost-feature-significance.git
cd xgboost-feature-significance
pip install -e ".[dev]"
make test            # unit tests
make tables          # rebuild reports/tables from the saved results (seconds, no training)
make figures         # redraw the paper's figures from the saved results (needs matplotlib)
```

Re-running the experiments themselves is described in
[`experiments/simulation`](https://github.com/sanadbiswas/xgboost-feature-significance/blob/main/experiments/simulation/README.md) and
[`experiments/real_data`](https://github.com/sanadbiswas/xgboost-feature-significance/blob/main/experiments/real_data/README.md). The real-data runs use a GPU for the
neural models and take hours.

| | Simulation | Real data |
|---|---|---|
| Significance model | 300 trees, depth 3, learning rate 0.05, subsample 0.8 | 500 trees, depth 2, learning rate 0.03, subsample 1.0 |
| Permutations `B` | 100 | 200 |
| Replication | 10 Monte Carlo runs, `n = 5,000` | one 60/20/20 split, seed 42 |
| Downstream tuning | not applicable | Optuna, 50 trials per feature subset |

## Development

```bash
pip install -e ".[dev]"
make lint            # Ruff checks, formatting and type hints
make test            # unit tests with coverage
```

[CI](https://github.com/sanadbiswas/xgboost-feature-significance/blob/v1.1.0/.github/workflows/ci.yml) runs the same checks on Python 3.10, 3.12 and 3.14 and with the
oldest supported library versions, and builds the package. The code in `experiments/` is kept as it
was run for the paper, so these checks leave it out.

## Citation

If you use this code, please cite the paper:

> S. Biswas, K. Abeyratne, R. K. Mukherjee, G. N. Wickramatunge, and R. Mahmud.
> *A Target-Permutation Significance Test for Feature Importance in Gradient-Boosted Trees:
> Evidence from XGBoost and LightGBM.* Manuscript, 2026.

The test was introduced for neural networks in two earlier papers:

- S. Biswas, N. Grundlingh, J. Boardman, J. White, and L. Le. Target Permutation for Feature
  Significance and Applications in Neural Networks. *ICMLA 2024*, pp. 1115-1120.
  [doi:10.1109/ICMLA61862.2024.00170](https://doi.org/10.1109/ICMLA61862.2024.00170)
- S. Biswas, N. Grundlingh, J. Boardman, J. White, and L. Le. A Target Permutation Test for
  Statistical Significance of Feature Importance in Differentiable Models. *Electronics* 14(3), 571, 2025.
  [doi:10.3390/electronics14030571](https://doi.org/10.3390/electronics14030571)

## License

MIT. See [LICENSE](https://github.com/sanadbiswas/xgboost-feature-significance/blob/main/LICENSE).
