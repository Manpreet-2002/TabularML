"""
Lesson 5 — Handling high‑cardinality categoricals with the hashing trick

When a categorical feature has thousands of unique values, one‑hot encoding
produces extremely wide matrices.  The hashing trick maps each category
into a fixed‑size vector of counts, keeping memory usage bounded.  This
example adds a synthetic high‑cardinality column to the Breast Cancer
dataset and uses a custom `HashingEncoder` to transform it before
training a logistic regression model.
"""

import numpy as np
import pandas as pd
from scipy import sparse
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.feature_extraction import FeatureHasher
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


class HashingEncoder(BaseEstimator, TransformerMixin):
    """Hash a single categorical column into a fixed‑size sparse matrix."""

    def __init__(self, n_features: int = 2**18) -> None:
        self.n_features = n_features
        self._hasher = FeatureHasher(n_features=n_features, input_type="string")

    def fit(self, X, y=None):
        # No fitting necessary for hashing
        return self

    def transform(self, X):
        # Convert the column to a list of strings and hash it
        if hasattr(X, "iloc"):
            vals = X.iloc[:, 0].astype(str).tolist()
        else:
            vals = pd.Series(X.ravel()).astype(str).tolist()
        return self._hasher.transform(vals)


def main() -> None:
    # Load dataset and copy features
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    y = bunch.target

    # Create a high‑cardinality categorical feature with 10k distinct values
    rng = np.random.default_rng(0)
    X["city"] = rng.integers(0, 10_000, size=len(X)).astype(str)

    num_cols = [c for c in X.columns if c != "city"]
    cat_col = ["city"]

    # Preprocess numeric features with imputation and scaling
    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_cols),
        ("city_hash", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("hash", HashingEncoder(n_features=2**16)),
        ]), cat_col),
    ])

    # Build pipeline with logistic regression
    pipe = Pipeline([
        ("preprocess", pre),
        ("model", LogisticRegression(max_iter=4000, solver="saga")),
    ])

    # Evaluate using stratified k‑fold cross‑validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(
        "HashingEncoder ROC‑AUC:",
        np.round(scores, 4),
        "mean=", scores.mean(),
    )


if __name__ == "__main__":
    main()