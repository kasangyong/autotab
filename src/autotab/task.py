"""Task: what is being predicted and how it is scored.

The engine only depends on `Task` for label encoding, metric and prediction shape,
so other task kinds (time series, detection) can later provide their own.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from autotab.metrics import BINARY, MULTICLASS, PROBLEM_TYPES, REGRESSION, Metric, get_metric

MAX_INT_CLASSES = 20


def infer_problem_type(y: pd.Series) -> str:
    y = y.dropna()
    n_unique = y.nunique()
    if n_unique < 2:
        raise ValueError("Label column has fewer than 2 distinct values")
    if n_unique == 2:
        return BINARY
    if pd.api.types.is_bool_dtype(y) or not pd.api.types.is_numeric_dtype(y):
        return MULTICLASS
    if pd.api.types.is_float_dtype(y) and not np.allclose(y, np.round(y)):
        return REGRESSION
    if n_unique <= MAX_INT_CLASSES and n_unique / len(y) < 0.05:
        return MULTICLASS
    return REGRESSION


@dataclass
class Task:
    problem_type: str
    metric: Metric
    classes: list = field(default_factory=list)

    @classmethod
    def infer(cls, y: pd.Series, problem_type: str | None = None, metric: str | None = None) -> Task:
        problem_type = problem_type or infer_problem_type(y)
        if problem_type not in PROBLEM_TYPES:
            raise ValueError(f"problem_type must be one of {PROBLEM_TYPES}")
        classes: list = []
        if problem_type != REGRESSION:
            classes = sorted(y.dropna().unique().tolist(), key=lambda v: (str(type(v)), v))
        return cls(problem_type, get_metric(metric, problem_type), classes)

    @property
    def is_classification(self) -> bool:
        return self.problem_type in (BINARY, MULTICLASS)

    @property
    def n_classes(self) -> int:
        return len(self.classes)

    def encode_y(self, y: pd.Series) -> np.ndarray:
        if not self.is_classification:
            return y.to_numpy(dtype=float)
        mapping = {c: i for i, c in enumerate(self.classes)}
        return y.map(mapping).fillna(-1).to_numpy(dtype=int)

    def decode_labels(self, pred: np.ndarray) -> np.ndarray:
        if not self.is_classification:
            return pred
        return np.asarray(self.classes)[pred.argmax(axis=1)]
