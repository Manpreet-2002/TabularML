"""
Lesson 4 — Comparing logistic regression with gradient‑boosted trees

Tree‑based models often outperform linear models on tabular data because
they naturally capture non‑linear interactions and handle messy input.
This script compares a logistic regression baseline with a histogram‑based
gradient boosting classifier on the Breast Cancer dataset.  Note that
numeric features are scaled for the logistic regression but not for the
tree model, since trees are invariant to monotonic scaling.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.datasets import load_breast_cancer
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


def make_preprocessor(X: pd.DataFrame, scale_numeric: bool) -> ColumnTransformer:
    """Return a ColumnTransformer for numeric and categorical features."""
    cat_cols = ["radius_bin"]
    num_cols = [c for c in X.columns if c not in cat_cols]

    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale_numeric:
        num_steps.append(("scale", StandardScaler()))

    pre = ColumnTransformer([
        ("num", Pipeline(num_steps), num_cols),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), cat_cols),
    ])
    return pre


def eval_model(name: str, pipe: Pipeline, X: pd.DataFrame, y: pd.Series) -> None:
    """Evaluate the given pipeline using stratified 5‑fold CV and print results."""
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    scores = cross_val_score(pipe, X, y, cv=cv, scoring="roc_auc", n_jobs=-1)
    print(f"{name:>18}  mean={scores.mean():.4f} std={scores.std():.4f}")


def main() -> None:
    # Load the data and create a categorical bin feature
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data.copy()
    y = bunch.target
    X["radius_bin"] = pd.qcut(X["mean radius"], q=10, duplicates="drop").astype(str)

    # Logistic Regression requires scaled numeric features
    pre_lr = make_preprocessor(X, scale_numeric=True)
    lr = Pipeline([
        ("preprocess", pre_lr),
        ("model", LogisticRegression(max_iter=4000, solver="saga")),
    ])

    # Histogram‑based gradient boosting classifier; scaling numeric features is not required
    pre_hgb = make_preprocessor(X, scale_numeric=False)
    hgb = Pipeline([
        ("preprocess", pre_hgb),
        ("model", HistGradientBoostingClassifier(
            max_iter=400,
            learning_rate=0.05,
            random_state=42,
        )),
    ])

    # Evaluate models using CV
    eval_model("LogisticRegression", lr, X, y)
    eval_model("HistGradBoosting", hgb, X, y)


if __name__ == "__main__":
    main()