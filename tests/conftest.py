from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_classification, make_regression


def _add_mixed_columns(df: pd.DataFrame, rng: np.random.Generator) -> pd.DataFrame:
    n = len(df)
    df["color"] = rng.choice(["red", "green", "blue", None], size=n)
    df["date"] = pd.date_range("2024-01-01", periods=n, freq="D").astype(str)
    df["row_id"] = [f"id_{i}" for i in range(n)]
    df["flag"] = rng.random(n) > 0.5
    df.loc[rng.random(n) < 0.05, "f0"] = np.nan
    return df


@pytest.fixture
def binary_df() -> pd.DataFrame:
    X, y = make_classification(n_samples=400, n_features=6, n_informative=4, random_state=0)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df = _add_mixed_columns(df, np.random.default_rng(0))
    df["target"] = np.where(y == 1, "yes", "no")
    return df


@pytest.fixture
def multiclass_df() -> pd.DataFrame:
    X, y = make_classification(n_samples=450, n_features=6, n_informative=5, n_redundant=0, n_classes=3, random_state=1)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df = _add_mixed_columns(df, np.random.default_rng(1))
    df["target"] = y
    return df


@pytest.fixture
def regression_df() -> pd.DataFrame:
    X, y = make_regression(n_samples=400, n_features=6, noise=10.0, random_state=2)
    df = pd.DataFrame(X, columns=[f"f{i}" for i in range(6)])
    df = _add_mixed_columns(df, np.random.default_rng(2))
    df["target"] = y
    return df


FAST_PORTFOLIO_FAMILIES = ("lightgbm", "linear", "extra_trees")


@pytest.fixture
def fast_portfolio():
    from autotab.portfolio import ModelConfig

    return [
        ModelConfig("LightGBM", "lightgbm", {"n_estimators": 200}),
        ModelConfig("Linear", "linear"),
        ModelConfig("ExtraTrees", "extra_trees", {"n_estimators": 50}),
    ]
