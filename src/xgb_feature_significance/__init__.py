"""Target-permutation significance testing for XGBoost and LightGBM feature importance."""

from .permutation import (
    DEFAULT_LGBM_PARAMS,
    DEFAULT_XGB_PARAMS,
    REAL_DATA_XGB_PARAMS,
    TargetPermutationResult,
    default_params,
    empirical_p_values,
    infer_task,
    target_permutation_test,
)
from .selector import TargetPermutationSelector

__version__ = "1.1.0"
__all__ = [
    "target_permutation_test",
    "TargetPermutationResult",
    "TargetPermutationSelector",
    "empirical_p_values",
    "infer_task",
    "default_params",
    "DEFAULT_XGB_PARAMS",
    "DEFAULT_LGBM_PARAMS",
    "REAL_DATA_XGB_PARAMS",
]
