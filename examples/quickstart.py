"""Quickstart: which features carry real signal?  Run:  python examples/quickstart.py"""
import pandas as pd
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split

from xgb_feature_significance import TargetPermutationSelector, target_permutation_test

# 5 informative features followed by 15 pure-noise features (shuffle=False keeps that order).
X, y = make_classification(n_samples=3000, n_features=20, n_informative=5, n_redundant=0,
                           shuffle=False, random_state=0)
X = pd.DataFrame(X, columns=[f"signal_{i}" for i in range(5)] + [f"noise_{i}" for i in range(15)])
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)

# 1) p-value for every feature, computed on the training split only
result = target_permutation_test(X_train, y_train, n_permutations=100, verbose=True)
print(result.to_frame())
print("selected at alpha=0.05:", result.selected_features(0.05))

# 2) the same test as a scikit-learn transformer
selector = TargetPermutationSelector(alpha=0.05, n_permutations=100).fit(X_train, y_train)
print("kept", selector.transform(X_test).shape[1], "of", X_test.shape[1], "features")
