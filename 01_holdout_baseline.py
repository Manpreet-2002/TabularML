"""
Lesson 1 — Holdout baseline

This script performs a simple train/test split on the Breast Cancer dataset and
fits a logistic regression model.  It reports the ROC‑AUC on the holdout set
as a quick baseline.  The purpose of this example is to show the
fastest—albeit leaky—way to get a number without any fancy preprocessing or
cross‑validation.
"""

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split


def main() -> None:
    # Load the Breast Cancer dataset as a pandas DataFrame and Series
    bunch = load_breast_cancer(as_frame=True)
    X = bunch.data
    y = bunch.target

    # Simple train/test split; stratify to preserve class balance
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Fit a logistic regression model; liblinear solver handles small datasets well
    model = LogisticRegression(max_iter=3000, solver="liblinear")
    model.fit(X_train, y_train)

    # Compute ROC‑AUC on the holdout set
    proba = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, proba)
    print(f"Holdout ROC‑AUC: {auc:.4f}")


if __name__ == "__main__":
    main()