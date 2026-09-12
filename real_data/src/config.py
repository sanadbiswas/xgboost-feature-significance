SEED = 42

CLASSIFICATION_DATASETS = {
    "HELOC": 45026,
    "Covertype": 150,
    "Higgs": 44129,
    "Road safety": 45038,
    "Credit default": 45036,
    "Jannis": 45021,
}

REGRESSION_DATASETS = {
    "CPU ACT": 44132,
    "POL": 44133,
    "Superconduct": 44148,
    "NASA PHM2008": 42821,
    "SAT11 HAND": 41980,
    "House_16H": 44139,
}

ALPHA_LEVELS = [1.00, 0.75, 0.50, 0.25, 0.10]

# Final-paper settings
N_PERMUTATIONS = 200
N_TRIALS = 50

# Full-data design:
# - no sampling cap for XGBoost permutation
# - no sampling cap for predictive models
PREDICTIVE_SAMPLE_CAP = None

TRAIN_FRAC = 0.60
VAL_FRAC = 0.20
TEST_FRAC = 0.20

MAX_EPOCHS = 100
BATCH_SIZE = 128
PATIENCE = 10
