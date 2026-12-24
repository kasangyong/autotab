"""Metric registry. Every metric returns a score where higher is better.

Classification predictions are always probability matrices of shape (n, n_classes)
with columns ordered by the encoded class index. Regression predictions are 1-D.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
from sklearn import metrics as skm

BINARY = "binary"
MULTICLASS = "multiclass"
REGRESSION = "regression"
PROBLEM_TYPES = (BINARY, MULTICLASS, REGRESSION)


@dataclass(frozen=True)
class Metric:
    name: str
    problem_types: tuple[str, ...]
    score_fn: Callable[[np.ndarray, np.ndarray], float]
    error_name: str | None = None  # set when the natural metric is an error (score = -error)

    def score(self, y_true: np.ndarray, pred: np.ndarray) -> float:
        return float(self.score_fn(y_true, pred))

    def display(self, score: float) -> float:
        """Value in the metric's natural units (errors shown positive)."""
        return -score if self.error_name else score


def _labels(pred: np.ndarray) -> np.ndarray:
    return np.asarray(pred).argmax(axis=1)


def _log_loss(y: np.ndarray, p: np.ndarray) -> float:
    p = np.clip(p, 1e-15, 1.0)
    p = p / p.sum(axis=1, keepdims=True)
    return -float(skm.log_loss(y, p, labels=list(range(p.shape[1]))))


def _roc_auc(y: np.ndarray, p: np.ndarray) -> float:
    if len(np.unique(y)) < 2:
        return 0.5
    return float(skm.roc_auc_score(y, p[:, 1]))


_CLS = (BINARY, MULTICLASS)

METRICS: dict[str, Metric] = {
    "accuracy": Metric("accuracy", _CLS, lambda y, p: skm.accuracy_score(y, _labels(p))),
    "balanced_accuracy": Metric("balanced_accuracy", _CLS, lambda y, p: skm.balanced_accuracy_score(y, _labels(p))),
    "f1": Metric("f1", (BINARY,), lambda y, p: skm.f1_score(y, _labels(p), zero_division=0)),
    "roc_auc": Metric("roc_auc", (BINARY,), _roc_auc),
    "log_loss": Metric("log_loss", _CLS, _log_loss, error_name="log_loss"),
    "rmse": Metric(
        "rmse", (REGRESSION,), lambda y, p: -float(np.sqrt(skm.mean_squared_error(y, p))), error_name="rmse"
    ),
    "mae": Metric("mae", (REGRESSION,), lambda y, p: -skm.mean_absolute_error(y, p), error_name="mae"),
    "r2": Metric("r2", (REGRESSION,), lambda y, p: skm.r2_score(y, p)),
}

DEFAULT_METRIC = {BINARY: "roc_auc", MULTICLASS: "log_loss", REGRESSION: "rmse"}


def get_metric(name: str | None, problem_type: str) -> Metric:
    name = name or DEFAULT_METRIC[problem_type]
    if name not in METRICS:
        raise ValueError(f"Unknown metric '{name}'. Available: {sorted(METRICS)}")
    metric = METRICS[name]
    if problem_type not in metric.problem_types:
        raise ValueError(f"Metric '{name}' does not support problem type '{problem_type}'")
    return metric
