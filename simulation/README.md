# Simulation Study

Simulation code for the XGBoost target-permutation feature-significance paper.

The final-paper rule is used throughout: `X` is fixed, the XGBoost configuration is fixed within each scenario, the XGBoost model random seed is fixed for the observed and permuted fits, and only `y` is permuted.

The study includes S1-S9 plus cardinality-bias, calibration/false-positive-rate, runtime/scalability, and small-sample experiments.

Run `src/run_simulation_study.py` to regenerate the simulation outputs.
