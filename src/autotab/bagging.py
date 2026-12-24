"""k-fold bagging: one model per fold, OOF predictions on the held-out rows.

The fold's validation rows double as the early-stopping set (as AutoGluon does),
so OOF scores are slightly optimistic for early-stopped models.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from autotab.budget import TimeBudget, TimeLimitExceeded, seconds_left
from autotab.hardware import cpu_count
from autotab.models.base import MIN_SECONDS_TO_START, BaseModel
from autotab.task import Task
from autotab.validation import Splits


def empty_prediction(task: Task, n: int) -> np.ndarray:
    return np.zeros((n, task.n_classes)) if task.is_classification else np.zeros(n)


class BaggedModel:
    def __init__(
        self,
        name: str,
        model_cls: type[BaseModel],
        params: dict[str, Any],
        task: Task,
        seed: int = 0,
        n_jobs: int = 1,
    ):
        self.name = name
        self.model_cls = model_cls
        self.params = params
        self.task = task
        self.seed = seed
        self.n_jobs = n_jobs
        self.fold_models: list[BaseModel] = []
        self.refit_model: BaseModel | None = None
        self.fit_time = 0.0
        self.pred_time_per_row = 0.0

    @property
    def family(self) -> str:
        return self.model_cls.family

    def _new(self, params: dict[str, Any] | None = None, fold: int = 0, n_jobs: int | None = None) -> BaseModel:
        return self.model_cls(
            self.task, params or self.params, seed=self.seed + fold, n_jobs=self.n_jobs if n_jobs is None else n_jobs
        )

    def fit(
        self,
        X: pd.DataFrame,
        y: np.ndarray,
        splits: Splits,
        budget: TimeBudget,
        model_time_limit: float | None = None,
    ) -> np.ndarray:
        """Train all folds and return OOF predictions (rows outside splits.mask stay zero).

        Folds are trained in waves of up to `cpus` at once on threads (GBDTs and sklearn trees
        release the GIL), each model getting cpus // wave_size threads. On small data this is
        much faster than one many-threaded model per fold. model_time_limit caps this model's
        total time and is shared evenly across the waves.
        """
        oof = empty_prediction(self.task, len(y))
        start = time.monotonic()
        model_deadline = budget.deadline
        if model_time_limit is not None:
            capped = start + model_time_limit
            model_deadline = capped if model_deadline is None else min(model_deadline, capped)
        cpus = self.n_jobs if self.n_jobs >= 1 else cpu_count()
        width = max(1, min(splits.n_folds, cpus))
        waves = [list(range(i, min(i + width, splits.n_folds))) for i in range(0, splits.n_folds, width)]
        fitted: dict[int, BaseModel] = {}
        pred_time = 0.0
        for w, wave in enumerate(waves):
            wave_start = time.monotonic()
            deadline = None
            if model_deadline is not None:
                # GBDTs stop early at their deadline instead of the whole model being dropped.
                deadline = wave_start + seconds_left(model_deadline) / (len(waves) - w)
                # Earlier waves may overshoot slightly; later folds still get enough time to start
                # (otherwise the whole model is lost), but never past the global budget.
                floor = wave_start + 2 * MIN_SECONDS_TO_START
                if budget.deadline is not None:
                    floor = min(floor, budget.deadline)
                deadline = max(deadline, floor)
            threads = max(1, cpus // len(wave))

            def run(i: int, deadline: float | None = deadline, threads: int = threads) -> tuple[int, BaseModel, float]:
                tr, va = splits.folds[i]
                model = self._new(fold=i, n_jobs=threads)
                model.fit(X.iloc[tr], y[tr], X.iloc[va], y[va], deadline=deadline)
                t0 = time.monotonic()
                oof[va] = model.predict(X.iloc[va])
                return i, model, time.monotonic() - t0

            # BLAS (MLP, linear models) would otherwise start cpus threads in every fold thread.
            with threadpool_limits(limits=threads, user_api="blas"):
                if len(wave) == 1:
                    results = [run(wave[0])]
                else:
                    with ThreadPoolExecutor(max_workers=len(wave)) as pool:
                        results = list(pool.map(run, wave))
            for i, model, pt in results:
                fitted[i] = model
                pred_time += pt
            if w == 0 and len(waves) > 1:
                projected = (time.monotonic() - wave_start) * (len(waves) - 1)
                if projected > budget.remaining():
                    raise TimeLimitExceeded(
                        f"{self.name}: projected {projected:.1f}s for remaining folds, {budget.remaining():.1f}s left"
                    )
        self.fold_models = [fitted[i] for i in range(splits.n_folds)]
        self.fit_time = time.monotonic() - start
        n_val = int(splits.mask.sum())
        self.pred_time_per_row = pred_time / max(n_val, 1) * splits.n_folds
        return oof

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        if self.refit_model is not None:
            return self.refit_model.predict(X)
        return np.mean([m.predict(X) for m in self.fold_models], axis=0)

    def refit_full(self, X: pd.DataFrame, y: np.ndarray, budget: TimeBudget) -> None:
        """Collapse the bag into one model trained on all rows (faster inference)."""
        fold_params = [m.refit_params() for m in self.fold_models]
        params = dict(self.params)
        for key in set().union(*fold_params):
            values = [p[key] for p in fold_params if key in p]
            params[key] = max(1, int(round(float(np.mean(values)))))
        model = self._new(params)
        model.fit(X, y, deadline=budget.deadline)
        self.refit_model = model
