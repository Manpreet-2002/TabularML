# TabularML

This repository contains a sequence of simple scripts that demonstrate how to build tabular machine‑learning models in Python.  Each lesson builds on the previous one, starting from a basic train/test split and moving towards more advanced topics such as safe preprocessing, cross‑validation, gradient‑boosting trees, and handling high‑cardinality categoricals.

## Setup with `uv`

The examples in this repository assume you have Python 3.12 available.  We recommend using [uv](https://github.com/astral-sh/uv) to manage the environment and dependencies.  To create a virtual environment pinned to Python 3.12 and install the required packages, run the following commands from the repository root:

```bash
# Initialise a new uv project (generates pyproject.toml)
uv init --name TabularML

# Pin the Python version to 3.12
uv python pin 3.12

# Create a virtual environment under `.venv`
uv venv

# Add the dependencies used in the scripts
uv add numpy pandas scikit-learn matplotlib
```

If you prefer to use `pip`, you can install the same packages manually:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install numpy pandas scikit‑learn matplotlib
```

## Lessons and scripts

| Script | Description |
|-------|------------|
| `scripts/01_holdout_baseline.py` | A minimal baseline that does a simple train/validation split and fits a logistic regression model on the Breast Cancer dataset. |
| `scripts/02_pipeline_preprocess.py` | Introduces a preprocessing pipeline with a mix of numeric and categorical features, including imputation and one‑hot encoding. |
| `scripts/03_cross_validation.py` | Demonstrates k‑fold cross‑validation using a leak‑free preprocessing pipeline. |
| `scripts/04_boosting_vs_linear.py` | Compares logistic regression with a histogram‑based gradient boosting classifier to illustrate why tree methods often perform better on tabular data. |
| `scripts/05_hashing_for_high_cardinality.py` | Shows how to handle a high‑cardinality categorical feature using the hashing trick. |

To run a script, activate your environment and execute it with Python.  For example:

```bash
uv run python scripts/01_holdout_baseline.py
```

The scripts are self‑contained and should run without modification once the dependencies are installed.