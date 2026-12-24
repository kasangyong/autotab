"""Gradient boosted tree models with early stopping and a per-iteration deadline check."""

from __future__ import annotations

from typing import Any

import catboost as cb
import lightgbm as lgb
import pandas as pd
import xgboost as xgb

from autotab.budget import seconds_left
from autotab.models.base import BaseModel

MAX_ROUNDS = 10_000
EARLY_STOPPING_ROUNDS = 50


def _threads(n_jobs: int) -> int:
    return -1 if n_jobs < 1 else n_jobs


class LightGBMModel(BaseModel):
    family = "lightgbm"
    default_params = {
        "n_estimators": MAX_ROUNDS,
        "learning_rate": 0.05,
        "num_leaves": 31,
        "min_child_samples": 20,
        "colsample_bytree": 1.0,
        "reg_lambda": 0.0,
    }

    def _fit(self, X, y, X_val, y_val, deadline):
        params = {**self.params, "random_state": self.seed, "n_jobs": _threads(self.n_jobs), "verbosity": -1}
        est_cls = lgb.LGBMClassifier if self.task.is_classification else lgb.LGBMRegressor
        self.model = est_cls(**params)
        callbacks = [_lgb_deadline(deadline)]
        fit_kw: dict[str, Any] = {}
        if X_val is not None:
            callbacks.append(lgb.early_stopping(EARLY_STOPPING_ROUNDS, verbose=False))
            fit_kw["eval_X"], fit_kw["eval_y"] = X_val, y_val
        self.model.fit(X, y, callbacks=callbacks, **fit_kw)

    def _predict(self, X):
        if self.task.is_classification:
            return self.model.predict_proba(X)
        return self.model.predict(X)

    def refit_params(self):
        best = self.model.best_iteration_ if self.model is not None else 0
        return {"n_estimators": int(best)} if best else {}


def _lgb_deadline(deadline: float | None):
    def callback(env: Any) -> None:
        if seconds_left(deadline) <= 0:
            raise lgb.callback.EarlyStopException(env.iteration, env.evaluation_result_list or [])

    callback.order = 30  # type: ignore[attr-defined]
    return callback


class _XGBDeadline(xgb.callback.TrainingCallback):
    def __init__(self, deadline: float | None):
        super().__init__()
        self.deadline = deadline

    def after_iteration(self, model, epoch, evals_log) -> bool:
        return seconds_left(self.deadline) <= 0


class XGBoostModel(BaseModel):
    family = "xgboost"
    default_params = {
        "n_estimators": MAX_ROUNDS,
        "learning_rate": 0.05,
        "max_depth": 6,
        "min_child_weight": 1.0,
        "subsample": 1.0,
        "colsample_bytree": 1.0,
        "reg_lambda": 1.0,
    }

    def _fit(self, X, y, X_val, y_val, deadline):
        params = {
            **self.params,
            "tree_method": "hist",
            "enable_categorical": True,
            "random_state": self.seed,
            "n_jobs": _threads(self.n_jobs),
            "callbacks": [_XGBDeadline(deadline)],
            "early_stopping_rounds": EARLY_STOPPING_ROUNDS if X_val is not None else None,
        }
        est_cls = xgb.XGBClassifier if self.task.is_classification else xgb.XGBRegressor
        self.model = est_cls(**params)
        eval_set = [(X_val, y_val)] if X_val is not None else None
        self.model.fit(X, y, eval_set=eval_set, verbose=False)
        self.model.set_params(callbacks=None)

    def _predict(self, X):
        if self.task.is_classification:
            return self.model.predict_proba(X)
        return self.model.predict(X)

    def refit_params(self):
        best = getattr(self.model, "best_iteration", None)
        return {"n_estimators": int(best) + 1} if best is not None else {}


class _CatBoostDeadline:
    def __init__(self, deadline: float | None):
        self.deadline = deadline

    def after_iteration(self, info: Any) -> bool:
        return seconds_left(self.deadline) > 0


class CatBoostModel(BaseModel):
    family = "catboost"
    default_params = {
        "iterations": MAX_ROUNDS,
        "learning_rate": 0.05,
        "depth": 6,
        "l2_leaf_reg": 3.0,
        # Ordered boosting (CatBoost's small-data default) measured ~5x slower here for ~0.001 AUC.
        "boosting_type": "Plain",
        # One-hot low-cardinality categoricals instead of CTR combinations: ~50x faster on
        # all-categorical data (car: 300 iterations 81s -> 1.6s on one thread).
        "one_hot_max_size": 10,
    }

    def _prep(self, X: pd.DataFrame) -> pd.DataFrame:
        X = X.copy()
        for col in self._cat_cols:
            X[col] = X[col].astype(object).where(X[col].notna(), "__nan__").astype(str)
        return X

    def _fit(self, X, y, X_val, y_val, deadline):
        self._cat_cols = [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]
        params = {
            **self.params,
            "random_seed": self.seed,
            "thread_count": _threads(self.n_jobs),
            "verbose": False,
            "allow_writing_files": False,
        }
        if self.task.is_classification:
            params["loss_function"] = "Logloss" if self.n_local_classes == 2 else "MultiClass"
            self.model = cb.CatBoostClassifier(**params)
        else:
            self.model = cb.CatBoostRegressor(**params)
        fit_kw: dict[str, Any] = {"cat_features": self._cat_cols, "callbacks": [_CatBoostDeadline(deadline)]}
        if X_val is not None:
            fit_kw["eval_set"] = (self._prep(X_val), y_val)
            fit_kw["early_stopping_rounds"] = EARLY_STOPPING_ROUNDS
        self.model.fit(self._prep(X), y, **fit_kw)

    def _predict(self, X):
        Xp = self._prep(X)
        if self.task.is_classification:
            return self.model.predict_proba(Xp)
        return self.model.predict(Xp)

    def refit_params(self):
        best = self.model.get_best_iteration() if self.model is not None else None
        return {"iterations": int(best) + 1} if best is not None else {}
