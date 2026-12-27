# Automated testing

The test suite validates core implementation behavior in the simulation and real-data target-permutation pipelines. It is designed to run quickly and does not execute the full benchmark experiments.

## Coverage

- Empirical p-values: strict greater-than comparison, ties, and zero-valued outputs.
- Permutations: unchanged predictor matrices, preserved target values, and fixed model seeds.
- Feature importance: named-feature extraction, fallback identifiers, and absent split features.
- Feature selection: alpha thresholds, all-feature baseline, and documented fallback behavior.
- Simulation generators: deterministic outputs, expected shapes, and valid values.
- Input validation: required tuned parameters and supported task types.

Tests use small deterministic fixtures and mocks for model refitting. Passing tests validate implementation invariants; they do not establish Type I error control, conditional feature-significance validity, or empirical study reproducibility.

## Run locally

From the repository root:

```bash
python -m pip install pytest ruff numpy pandas scipy scikit-learn "xgboost>=2.0"
python -m ruff check tests --select E4,E7,E9,F
python -m pytest -q tests
```

## Continuous integration

GitHub Actions runs lint checks and the unit test suite on pushes and pull requests using Python 3.11 and 3.12. Full simulation and real-data experiments are deliberately excluded from the CI workflow.

Any modification to the significance test statistic, null distribution construction, or feature-selection rules should be accompanied by corresponding test updates and statistical-methodology review.
