"""Made-up data and fast model settings shared by the tests."""

import numpy as np
import pandas as pd

FAST_PARAMS = dict(n_estimators=40, max_depth=3, learning_rate=0.1, n_jobs=1, verbosity=0)


def make_data(n=600, seed=0, task="classification"):
    """Return three informative columns, two noise columns and the target."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.normal(size=(n, 5)), columns=["x1", "x2", "x3", "noise1", "noise2"])
    signal = 2.0 * X["x1"] - 1.5 * X["x2"] + 1.0 * X["x3"]
    if task == "classification":
        y = (signal + rng.normal(size=n) > 0).astype(int)
    else:
        y = signal + rng.normal(size=n)
    return X, np.asarray(y)
