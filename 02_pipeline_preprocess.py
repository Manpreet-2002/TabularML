"""
Lesson 2 — Leak‑proof preprocessing with Pipeline

This script demonstrates how to build a preprocessing pipeline that
handles both numeric and categorical features while avoiding data leakage.
We add a synthetic categorical feature by binning an existing numeric
column and inject missing values to make the example more realistic.
The pipeline includes imputation, scaling, and one‑hot encoding, and the
entire preprocessing is fitted on the training split only via `Pipeline`.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def main() -> None:
    # Load the Breast Cancer dataset into a DataFrame and Series
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    y = bunch.target

    # Create a categorical feature by binning the 'mean radius' into deciles
    X["radius_bin"] = pd.qcut(X["mean radius"], q=10, duplicates="drop").astype(str)

    # Inject missing values: 5% missing in a numeric column and 10% missing in the categorical column
    rng = np.random.default_rng(0)
    miss_num = rng.random(X.shape[0]) < 0.05
    X.loc[miss_num, "mean texture"] = np.nan
    miss_cat = rng.random(X.shape[0]) < 0.10
    X.loc[miss_cat, "radius_bin"] = None

    # Identify categorical and numeric columns
    cat_cols = ["radius_bin"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    # Define preprocessing for numeric features: median imputation + standardisation
    numeric_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", StandardScaler()),
    ])

    # Define preprocessing for categorical features: most‑frequent imputation + one‑hot encoding
    categorical_pipe = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])

    # Combine preprocessing for numeric and categorical features
    pre = ColumnTransformer([
        ("num", numeric_pipe, num_cols),
        ("cat", categorical_pipe, cat_cols),
    ])

    # Logistic regression model; saga solver works with large/sparse matrices
    clf = LogisticRegression(max_iter=4000, solver="saga")

    # Build the full pipeline: preprocessing followed by the model
    pipe = Pipeline([
        ("preprocess", pre),
        ("model", clf),
    ])

    # Perform a train/test split; stratify to keep class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Fit the pipeline on training data and evaluate on the test set
    pipe.fit(X_train, y_train)
    proba = pipe.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"Pipeline Holdout ROC‑AUC: {auc:.4f}")


if __name__ == "__main__":
    main()