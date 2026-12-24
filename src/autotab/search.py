"""Post-portfolio hyperparameter search with Optuna TPE over a conditional space.

`family` is the top-level categorical; each family's parameters only exist when it
is chosen (define-by-run). multivariate + group TPE handles that conditional space.
"""

from __future__ import annotations

import warnings
from collections.abc import Callable
from typing import Any

import optuna

from autotab.budget import TimeBudget, TimeLimitExceeded


def _lightgbm(t: optuna.Trial) -> dict[str, Any]:
    return {
        "learning_rate": t.suggest_float("lightgbm.learning_rate", 0.01, 0.2, log=True),
        "num_leaves": t.suggest_int("lightgbm.num_leaves", 8, 256, log=True),
        "min_child_samples": t.suggest_int("lightgbm.min_child_samples", 2, 100, log=True),
        "colsample_bytree": t.suggest_float("lightgbm.colsample_bytree", 0.4, 1.0),
        "reg_lambda": t.suggest_float("lightgbm.reg_lambda", 1e-3, 10.0, log=True),
    }


def _xgboost(t: optuna.Trial) -> dict[str, Any]:
    return {
        "learning_rate": t.suggest_float("xgboost.learning_rate", 0.01, 0.2, log=True),
        "max_depth": t.suggest_int("xgboost.max_depth", 3, 10),
        "min_child_weight": t.suggest_float("xgboost.min_child_weight", 0.01, 10.0, log=True),
        "subsample": t.suggest_float("xgboost.subsample", 0.5, 1.0),
        "colsample_bytree": t.suggest_float("xgboost.colsample_bytree", 0.4, 1.0),
        "reg_lambda": t.suggest_float("xgboost.reg_lambda", 1e-3, 10.0, log=True),
    }


def _catboost(t: optuna.Trial) -> dict[str, Any]:
    return {
        "learning_rate": t.suggest_float("catboost.learning_rate", 0.02, 0.2, log=True),
        "depth": t.suggest_int("catboost.depth", 4, 9),
        "l2_leaf_reg": t.suggest_float("catboost.l2_leaf_reg", 1.0, 10.0, log=True),
    }


SEARCH_SPACES: dict[str, Callable[[optuna.Trial], dict[str, Any]]] = {
    "lightgbm": _lightgbm,
    "xgboost": _xgboost,
    "catboost": _catboost,
}


def run_hpo(
    evaluate: Callable[[str, dict[str, Any]], float],
    families: list[str],
    budget: TimeBudget,
    reserve: float,
    seed: int = 0,
    max_trials: int = 1000,
) -> int:
    """Call `evaluate(family, params)` until the budget minus `reserve` runs out.

    Returns the number of completed trials.
    """
    families = [f for f in families if f in SEARCH_SPACES]
    if not families or budget.remaining() <= reserve:
        return 0
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", optuna.exceptions.ExperimentalWarning)
        sampler = optuna.samplers.TPESampler(multivariate=True, group=True, seed=seed)
    study = optuna.create_study(direction="maximize", sampler=sampler)

    def objective(trial: optuna.Trial) -> float:
        family = trial.suggest_categorical("family", families)
        params = SEARCH_SPACES[str(family)](trial)
        if budget.remaining() <= reserve:
            trial.study.stop()
            raise optuna.TrialPruned()
        try:
            return evaluate(str(family), params)
        except TimeLimitExceeded:
            trial.study.stop()
            raise optuna.TrialPruned() from None

    study.optimize(objective, n_trials=max_trials, timeout=max(1.0, budget.remaining() - reserve), catch=(Exception,))
    return sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)
