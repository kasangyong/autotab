"""Ordered model portfolio.

DEFAULT_PORTFOLIO is hand-ordered (cheap and robust first) because public portfolio
artifacts (TabRepo/TabArena) cannot be mapped 1:1 onto these wrappers. Configs are
loosely based on common GBDT defaults and the diversity idea behind zero-shot
portfolios. `build_greedy_portfolio` rebuilds an order from your own run history.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class ModelConfig:
    name: str
    family: str
    params: dict[str, Any] = field(default_factory=dict)


DEFAULT_PORTFOLIO: list[ModelConfig] = [
    ModelConfig("LightGBM", "lightgbm"),
    ModelConfig("Linear", "linear"),
    ModelConfig("CatBoost", "catboost"),
    ModelConfig("XGBoost", "xgboost"),
    ModelConfig("ExtraTrees", "extra_trees"),
    ModelConfig(
        "LightGBM_large",
        "lightgbm",
        {"num_leaves": 128, "learning_rate": 0.03, "min_child_samples": 3, "colsample_bytree": 0.9},
    ),
    ModelConfig("RandomForest", "random_forest"),
    ModelConfig("CatBoost_d8", "catboost", {"depth": 8, "l2_leaf_reg": 5.0, "learning_rate": 0.04}),
    ModelConfig("LightGBM_xt", "lightgbm", {"extra_trees": True, "colsample_bytree": 0.6, "num_leaves": 64}),
    ModelConfig(
        "XGBoost_d8",
        "xgboost",
        {"max_depth": 8, "colsample_bytree": 0.6, "subsample": 0.8, "min_child_weight": 2.0, "learning_rate": 0.03},
    ),
    ModelConfig("KNN", "knn"),
    ModelConfig("MLP", "mlp"),
    ModelConfig(
        "LightGBM_small",
        "lightgbm",
        {"num_leaves": 16, "min_child_samples": 50, "colsample_bytree": 0.5, "reg_lambda": 1.0},
    ),
    ModelConfig("CatBoost_d4", "catboost", {"depth": 4, "learning_rate": 0.08}),
    ModelConfig("XGBoost_d3", "xgboost", {"max_depth": 3, "learning_rate": 0.1, "colsample_bytree": 0.8}),
]


def build_greedy_portfolio(scores: pd.DataFrame, size: int) -> list[str]:
    """Greedy portfolio from an offline evaluation matrix.

    scores: rows = datasets, columns = config names, values = validation score
    (higher is better). Scores are turned into per-dataset ranks so datasets with
    different metrics are comparable; the greedy step adds the config that most
    lowers the mean over datasets of the best rank among selected configs
    (the auto-sklearn 2.0 / TabRepo style objective).
    """
    if scores.empty:
        return []
    ranks = scores.rank(axis=1, ascending=False, method="average").fillna(scores.shape[1] + 1).to_numpy()
    names = list(scores.columns)
    selected: list[int] = []
    best_so_far = np.full(ranks.shape[0], np.inf)
    for _ in range(min(size, len(names))):
        candidates = [j for j in range(len(names)) if j not in selected]
        costs = [np.minimum(best_so_far, ranks[:, j]).mean() for j in candidates]
        j = candidates[int(np.argmin(costs))]
        selected.append(j)
        best_so_far = np.minimum(best_so_far, ranks[:, j])
    return [names[j] for j in selected]
