"""
Lesson 3 — Cross‑validation with a preprocessing pipeline

This script illustrates how to perform k‑fold cross‑validation while
maintaining a leak‑free preprocessing pipeline.  We bin a numeric column
to create a categorical feature and then build a column transformer to
handle numeric and categorical features separately.  The k‑fold
cross‑validation reports the mean and standard deviation of the ROC‑AUC.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def build_pipeline(X: pd.DataFrame) -> Pipeline:
    """Construct a preprocessing pipeline for the given DataFrame."""
    cat_cols = ["radius_bin"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    pre = ColumnTransformer([
        ("num", Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
        ]), num_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])

    model = LogisticRegression(max_iter=4000, solver="saga")
    return Pipeline([("preprocess", pre), ("model", model)])


def main() -> None:
    # Load the Breast Cancer dataset and prepare features
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    y = bunch.target

    # Create a categorical feature by binning 'mean radius'
    X["radius_bin"] = pd.qcut(X["mean radius"], q=10, duplicates="drop").astype(str)

    # Define stratified k‑fold cross‑validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    pipe = build_pipeline(X)

    # Perform cross‑validation; use ROC‑AUC for scoring
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print("CV ROC‑AUC scores:", np.round(scores, 4))
    print(f"Mean={scores.mean():.4f}  Std={scores.std():.4f}")


if __name__ == "__main__":
    main()