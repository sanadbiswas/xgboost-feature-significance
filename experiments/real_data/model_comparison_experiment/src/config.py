from dataclasses import dataclass

SEED = 42
ALPHAS = (1.00, 0.75, 0.50, 0.25, 0.10)
N_TRIALS = 50
SMOKE_TRIALS = 3
MAX_EPOCHS = 120
PATIENCE = 15
SMOKE_MAX_EPOCHS = 15
SMOKE_PATIENCE = 4
SMOKE_SAMPLE_CAP = 5000

@dataclass(frozen=True)
class DatasetSpec:
    name: str
    openml_id: int
    task: str

DATASETS = (
    DatasetSpec("HELOC", 45026, "classification"),
    DatasetSpec("Covertype", 150, "classification"),
    DatasetSpec("Higgs", 44129, "classification"),
    DatasetSpec("Road Safety", 45038, "classification"),
    DatasetSpec("Credit Default", 45036, "classification"),
    DatasetSpec("Jannis", 45021, "classification"),
    DatasetSpec("CPU ACT", 44132, "regression"),
    DatasetSpec("POL", 44133, "regression"),
    DatasetSpec("Superconduct", 44148, "regression"),
    DatasetSpec("NASA PHM2008", 42821, "regression"),
    DatasetSpec("SAT11 HAND", 41980, "regression"),
    DatasetSpec("US Crime", 42730, "regression"),
)

MODEL_NAMES = {
    "lightgbm": "LightGBM",
    "catboost": "CatBoost",
    "random_forest": "Random Forest",
    "rf": "Random Forest",
    "tabm": "TabM",
    "tabtransformer": "TabTransformer",
}
