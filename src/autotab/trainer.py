"""Orchestrator: dummy fallback → portfolio → HPO → optional L2 stacking → GES."""

from __future__ import annotations

import logging
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from autotab.bagging import BaggedModel
from autotab.budget import TimeBudget, TimeLimitExceeded
from autotab.ensemble import (
    EnsembleResult,
    apply_temperature,
    caruana_selection,
    fit_temperature,
    weighted_prediction,
)
from autotab.models.base import BaseModel
from autotab.models.registry import get_model_class
from autotab.portfolio import ModelConfig
from autotab.search import run_hpo
from autotab.store import RunHistory, TrialRecord
from autotab.task import Task
from autotab.validation import Splits

logger = logging.getLogger("autotab")

STACK_TOP_K = 4
STACK_FAMILIES = ("lightgbm", "linear")
DUMMY = "Dummy"
NO_LIMIT_HPO_TRIALS = 30
MODEL_TIME_FRACTION = 0.4  # one model may use at most this share of the remaining training time
MIN_SECONDS_PER_FOLD = 1.5  # ...but always gets at least this per fold while time remains


@dataclass
class TrainerConfig:
    hpo: bool = True
    stacking: bool = False
    ensemble_size: int = 50
    infer_limit: float | None = None
    reserve_fraction: float = 0.05
    seed: int = 0
    n_jobs: int = 1
    excluded_families: tuple[str, ...] = ()
    extra_models: list[type[BaseModel]] = field(default_factory=list)


class Trainer:
    temperature: float = 1.0  # class-level default so models saved before calibration still load

    def __init__(
        self,
        task: Task,
        splits: Splits,
        budget: TimeBudget,
        history: RunHistory,
        config: TrainerConfig,
        callback: Callable[[TrialRecord], None] | None = None,
    ):
        self.task = task
        self.splits = splits
        self.budget = budget
        self.history = history
        self.config = config
        self.callback = callback
        self.models: dict[str, BaggedModel] = {}
        self.oof: dict[str, np.ndarray] = {}
        self.scores: dict[str, float] = {}
        self.levels: dict[str, int] = {}
        self.stack_inputs: list[str] = []
        self.ensemble: EnsembleResult | None = None
        self._n_rows = 0
        self._n_features = 0

    @property
    def reserve(self) -> float:
        limit = self.budget.limit
        return 0.0 if limit is None else max(1.0, self.config.reserve_fraction * limit)

    def _training_budget(self) -> TimeBudget:
        """Same start as the main budget but ends `reserve` earlier, keeping time for ensembling/refit."""
        if self.budget.limit is None:
            return self.budget
        budget = TimeBudget(self.budget.limit - self.reserve)
        budget.start = self.budget.start
        return budget

    # ------------------------------------------------------------------ training
    def fit(self, X: pd.DataFrame, y: np.ndarray, portfolio: list[ModelConfig]) -> EnsembleResult:
        self._n_rows, self._n_features = X.shape
        self._train(ModelConfig(DUMMY, "dummy"), X, y, level=1, source="fallback", enforce_budget=False)

        configs = list(portfolio) + [ModelConfig(cls.family, cls.family) for cls in self.config.extra_models]
        for cfg in configs:
            if self.budget.remaining() <= self.reserve:
                logger.info("Time budget reached; stopping portfolio")
                break
            self._train(cfg, X, y, level=1, source="portfolio")

        if self.config.hpo:
            families = sorted({self.models[n].family for n in self.models if self.levels[n] == 1})
            counter = iter(range(1, 1_000_000))

            def evaluate(family: str, params: dict[str, Any]) -> float:
                cfg = ModelConfig(f"{family}_hpo{next(counter)}", family, params)
                score = self._train(cfg, X, y, level=1, source="hpo", raise_errors=True)
                assert score is not None
                return score

            max_trials = 1000 if self.budget.limit is not None else NO_LIMIT_HPO_TRIALS
            run_hpo(evaluate, families, self.budget, self.reserve, seed=self.config.seed, max_trials=max_trials)

        if self.config.stacking and not self.splits.mask.all():
            logger.info("Skipping stacking: %s leaves training rows without OOF predictions", self.splits.strategy)
        elif self.config.stacking:
            self._fit_stack_level(X, y)

        return self._build_ensemble(y)

    def _train(
        self,
        cfg: ModelConfig,
        X: pd.DataFrame,
        y: np.ndarray,
        level: int,
        source: str,
        enforce_budget: bool = True,
        raise_errors: bool = False,
    ) -> float | None:
        if cfg.family in self.config.excluded_families:
            return None
        model_cls = get_model_class(cfg.family)
        reason = model_cls.capabilities.supports(self.task, self._n_rows, self._n_features)
        if reason:
            self._record(TrialRecord(cfg.name, cfg.family, cfg.params, level, "skipped", source=source, error=reason))
            return None
        name = cfg.name if cfg.name not in self.models else f"{cfg.name}_{len(self.models)}"
        bag = BaggedModel(name, model_cls, cfg.params, self.task, seed=self.config.seed, n_jobs=self.config.n_jobs)
        budget = self._training_budget() if enforce_budget else TimeBudget(None)
        model_time_limit = None
        if enforce_budget and budget.limit is not None:
            remaining = budget.remaining()
            floor = min(remaining, MIN_SECONDS_PER_FOLD * self.splits.n_folds)
            model_time_limit = max(remaining * MODEL_TIME_FRACTION, floor)
        start = time.monotonic()
        try:
            oof = bag.fit(X, y, self.splits, budget, model_time_limit)
        except TimeLimitExceeded as e:
            self._record(
                TrialRecord(
                    name,
                    cfg.family,
                    cfg.params,
                    level,
                    "timeout",
                    source=source,
                    error=str(e),
                    fit_time=time.monotonic() - start,
                )
            )
            if raise_errors:
                raise
            return None
        except Exception as e:  # a failing model must never stop the run
            logger.debug(traceback.format_exc())
            self._record(
                TrialRecord(
                    name,
                    cfg.family,
                    cfg.params,
                    level,
                    "failed",
                    source=source,
                    error=f"{type(e).__name__}: {e}",
                    fit_time=time.monotonic() - start,
                )
            )
            if raise_errors:
                raise
            return None
        score = self.task.metric.score(y[self.splits.mask], oof[self.splits.mask])
        self.models[name], self.oof[name], self.scores[name], self.levels[name] = bag, oof, score, level
        self._record(
            TrialRecord(
                name,
                cfg.family,
                cfg.params,
                level,
                "ok",
                score=score,
                fit_time=bag.fit_time,
                pred_time_per_row=bag.pred_time_per_row,
                source=source,
            ),
            oof=oof,
        )
        return score

    def _record(self, record: TrialRecord, oof: np.ndarray | None = None) -> None:
        self.history.add(record, oof)
        msg = f"{record.name:<24} {record.status:<8}"
        if record.score is not None:
            msg += f" val={self.task.metric.display(record.score):.5f} ({record.fit_time:.1f}s)"
        elif record.error:
            msg += f" {record.error}"
        logger.info(msg)
        if self.callback is not None:
            self.callback(record)

    # ------------------------------------------------------------------ stacking
    def _fit_stack_level(self, X: pd.DataFrame, y: np.ndarray) -> None:
        l1 = [n for n in self.models if self.levels[n] == 1 and n != DUMMY]
        self.stack_inputs = sorted(l1, key=lambda n: self.scores[n], reverse=True)[:STACK_TOP_K]
        if not self.stack_inputs:
            return
        X2 = self.stack_features(X, {n: self.oof[n] for n in self.stack_inputs})
        self._n_features = X2.shape[1]
        for family in STACK_FAMILIES:
            if self.budget.remaining() <= self.reserve:
                break
            self._train(ModelConfig(f"L2_{family}", family), X2, y, level=2, source="stack")

    def stack_features(self, X: pd.DataFrame, preds: dict[str, np.ndarray]) -> pd.DataFrame:
        cols: dict[str, np.ndarray] = {}
        for name in self.stack_inputs:
            p = preds[name]
            if p.ndim == 1:
                cols[f"__pred_{name}"] = p
            elif p.shape[1] == 2:
                cols[f"__pred_{name}"] = p[:, 1]
            else:
                for c in range(p.shape[1]):
                    cols[f"__pred_{name}_{c}"] = p[:, c]
        return pd.concat([X, pd.DataFrame(cols, index=X.index)], axis=1)

    # ------------------------------------------------------------------ ensemble
    def _build_ensemble(self, y: np.ndarray) -> EnsembleResult:
        candidates = {
            n: self.oof[n]
            for n in self.models
            if self.config.infer_limit is None
            or n == DUMMY
            or self.models[n].pred_time_per_row <= self.config.infer_limit
        }
        if len(candidates) > 1:
            # The constant fallback is only for "nothing else trained". For rank metrics (AUC) adding
            # it never changes the score, so GES would pick it on ties and squash the probabilities
            # toward the prior, which makes predict() return only the majority class.
            candidates.pop(DUMMY, None)
        self.ensemble = caruana_selection(
            candidates,
            y,
            self.task.metric,
            mask=self.splits.mask,
            n_iter=self.config.ensemble_size,
            deadline=self.budget.deadline,
        )
        if self.task.metric.name == "log_loss" and self.budget.remaining() > 0:
            mask = self.splits.mask
            blended = weighted_prediction({n: self.oof[n][mask] for n in self.ensemble.weights}, self.ensemble.weights)
            self.temperature = fit_temperature(blended, y[mask], self.task.metric)
            self.ensemble.score = self.task.metric.score(y[mask], apply_temperature(blended, self.temperature))
        logger.info(
            "Ensemble %s val=%.5f weights=%s",
            self.task.metric.name,
            self.task.metric.display(self.ensemble.score),
            {k: round(v, 3) for k, v in self.ensemble.weights.items()},
        )
        return self.ensemble

    def ensemble_members(self) -> list[str]:
        """Models needed at inference time: weighted members plus stack inputs if any L2 is weighted."""
        assert self.ensemble is not None
        members = set(self.ensemble.weights)
        if any(self.levels[n] == 2 for n in members):
            members |= set(self.stack_inputs)
        return [n for n in self.models if n in members]

    # ------------------------------------------------------------------ refit / predict
    def refit_full(self, X: pd.DataFrame, y: np.ndarray) -> list[str]:
        """Refit ensemble members on all rows while budget allows. Returns refitted names."""
        done: list[str] = []
        members = self.ensemble_members()
        X2 = None
        for name in sorted(members, key=lambda n: self.levels[n]):
            bag = self.models[name]
            if name == DUMMY:
                continue
            if bag.fit_time / max(1, len(bag.fold_models)) * 1.5 > self.budget.remaining():
                logger.info("Skipping refit of %s: not enough time", name)
                continue
            Xin = X
            if self.levels[name] == 2:
                X2 = X2 if X2 is not None else self.stack_features(X, {n: self.oof[n] for n in self.stack_inputs})
                Xin = X2
            try:
                bag.refit_full(Xin, y, self.budget)
                done.append(name)
            except Exception as e:  # keep the bagged version on failure
                logger.info("Refit of %s failed (%s); keeping bagged models", name, e)
        return done

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        assert self.ensemble is not None
        weights = self.ensemble.weights
        needed = self.ensemble_members()
        preds: dict[str, np.ndarray] = {}
        for name in needed:
            if self.levels[name] == 1:
                preds[name] = self.models[name].predict(X)
        level2 = [n for n in needed if self.levels[n] == 2]
        if level2:
            X2 = self.stack_features(X, preds)
            for name in level2:
                preds[name] = self.models[name].predict(X2)
        blended = weighted_prediction({n: preds[n] for n in weights}, weights)
        return blended if self.temperature == 1.0 else apply_temperature(blended, self.temperature)
