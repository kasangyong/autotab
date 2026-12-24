"""Model interface.

Public `fit` / `predict` handle time checks and class alignment; subclasses only
implement `_fit` / `_predict` on locally re-indexed labels (0..k-1 for the classes
present in the training fold).
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any, ClassVar

import numpy as np
import pandas as pd

from autotab.budget import TimeLimitExceeded, seconds_left
from autotab.metrics import BINARY, MULTICLASS, REGRESSION
from autotab.task import Task

ALL_PROBLEM_TYPES = (BINARY, MULTICLASS, REGRESSION)
MIN_SECONDS_TO_START = 0.5


@dataclass(frozen=True)
class Capabilities:
    problem_types: tuple[str, ...] = ALL_PROBLEM_TYPES
    max_rows: int | None = None
    max_features: int | None = None
    max_classes: int | None = None
    requires_gpu: bool = False
    license: str = "permissive"

    def supports(self, task: Task, n_rows: int, n_features: int) -> str | None:
        """Return a reason string if the model cannot run on this data, else None."""
        if task.problem_type not in self.problem_types:
            return f"problem type {task.problem_type} not supported"
        if self.max_rows is not None and n_rows > self.max_rows:
            return f"{n_rows} rows > max {self.max_rows}"
        if self.max_features is not None and n_features > self.max_features:
            return f"{n_features} features > max {self.max_features}"
        if self.max_classes is not None and task.n_classes > self.max_classes:
            return f"{task.n_classes} classes > max {self.max_classes}"
        return None


class BaseModel:
    family: ClassVar[str] = "base"
    capabilities: ClassVar[Capabilities] = Capabilities()
    default_params: ClassVar[dict[str, Any]] = {}

    def __init__(self, task: Task, params: dict[str, Any] | None = None, seed: int = 0, n_jobs: int = 1):
        self.task = task
        self.params = {**self.default_params, **(params or {})}
        self.seed = seed
        self.n_jobs = n_jobs
        self.model: Any = None
        self.fit_time = 0.0
        self._present: np.ndarray = np.array([])
        self._constant: np.ndarray | None = None

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None = None,
        y_val: np.ndarray | None = None,
        deadline: float | None = None,
    ) -> BaseModel:
        if seconds_left(deadline) < MIN_SECONDS_TO_START:
            raise TimeLimitExceeded(f"{self.family}: no time left to start")
        start = time.monotonic()
        if self.task.is_classification:
            self._present = np.unique(y)
            if len(self._present) == 1:
                self._constant = self._present
                self.fit_time = time.monotonic() - start
                return self
            y = np.searchsorted(self._present, y)
            if X_val is not None and y_val is not None:
                keep = np.isin(y_val, self._present)
                X_val, y_val = X_val[keep], np.searchsorted(self._present, y_val[keep])
                if len(y_val) == 0:
                    X_val, y_val = None, None
        self._fit(X, y, X_val, y_val, deadline)
        self.fit_time = time.monotonic() - start
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Probabilities (n, n_classes) for classification, values (n,) for regression."""
        if not self.task.is_classification:
            return np.asarray(self._predict(X), dtype=float).reshape(-1)
        full = np.zeros((len(X), self.task.n_classes))
        if self._constant is not None:
            full[:, self._constant[0]] = 1.0
            return full
        local = np.asarray(self._predict(X), dtype=float)
        if local.ndim == 1:
            local = np.column_stack([1 - local, local])
        full[:, self._present] = local
        return full

    @property
    def n_local_classes(self) -> int:
        return len(self._present)

    def refit_params(self) -> dict[str, Any]:
        """Params to use when refitting on all data without a validation set."""
        return {}

    def _fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        X_val: pd.DataFrame | None,
        y_val: np.ndarray | None,
        deadline: float | None,
    ) -> None:
        raise NotImplementedError

    def _predict(self, X: pd.DataFrame) -> np.ndarray:
        """Local-class probabilities (or positive-class column) / regression values."""
        raise NotImplementedError
