"""Public API.

predictor = Predictor(label="target").fit(train_df, time_limit=300)
predictor.predict(test_df); predictor.leaderboard(); predictor.save("model_dir")
"""

from __future__ import annotations

import logging
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from autotab import __version__
from autotab.budget import TimeBudget
from autotab.data import FeaturePreprocessor
from autotab.models.fm import available_fm_models
from autotab.portfolio import DEFAULT_PORTFOLIO, ModelConfig
from autotab.store import RunHistory, TrialRecord
from autotab.task import Task
from autotab.trainer import Trainer, TrainerConfig
from autotab.validation import make_splits

FORMAT_VERSION = 1
MODEL_FILE = "predictor.joblib"
logger = logging.getLogger("autotab")


class Predictor:
    def __init__(
        self,
        label: str,
        problem_type: str | None = None,
        eval_metric: str | None = None,
        path: str | Path | None = None,
        verbosity: int = 1,
    ):
        self.label = label
        self.problem_type = problem_type
        self.eval_metric = eval_metric
        self.path = Path(path) if path is not None else None
        self.verbosity = verbosity
        self.task: Task | None = None
        self.preprocessor: FeaturePreprocessor | None = None
        self.trainer: Trainer | None = None
        self.history = RunHistory()
        self.fit_summary: dict[str, Any] = {}
        self.format_version = FORMAT_VERSION
        self.library_version = __version__

    # ------------------------------------------------------------------ fit
    def fit(
        self,
        train_data: pd.DataFrame,
        time_limit: float | None = 300,
        num_folds: int | None = None,
        holdout_frac: float | None = None,
        groups: str | None = None,
        hpo: bool = True,
        stacking: bool = False,
        refit_full: bool = False,
        infer_limit: float | None = None,
        ensemble_size: int = 50,
        portfolio: list[ModelConfig] | None = None,
        excluded_families: list[str] | None = None,
        use_gpu_models: bool | str = "auto",
        allow_noncommercial: bool = False,
        n_jobs: int = -1,
        seed: int = 0,
        callback: Callable[[TrialRecord], None] | None = None,
    ) -> Predictor:
        """Train. time_limit is in seconds (None = no limit). infer_limit is seconds per row."""
        self._configure_logging()
        budget = TimeBudget(time_limit)
        if self.label not in train_data.columns:
            raise ValueError(f"Label column '{self.label}' not in data")
        data = train_data[train_data[self.label].notna()].reset_index(drop=True)
        dropped_rows = len(train_data) - len(data)
        if dropped_rows:
            logger.info("Dropped %d rows with missing label", dropped_rows)

        y_raw = data[self.label]
        self.task = Task.infer(y_raw, self.problem_type, self.eval_metric)
        y = self.task.encode_y(y_raw)

        X_raw = data.drop(columns=[self.label])
        group_values = None
        if groups is not None:
            group_values = X_raw.pop(groups).to_numpy()
        self.preprocessor = FeaturePreprocessor().fit(X_raw)
        X = self.preprocessor.transform(X_raw)

        splits = make_splits(y, self.task.is_classification, num_folds, group_values, holdout_frac, seed)
        logger.info(
            "Task=%s metric=%s rows=%d features=%d validation=%s time_limit=%s",
            self.task.problem_type,
            self.task.metric.name,
            len(X),
            X.shape[1],
            splits.strategy,
            time_limit,
        )

        self.history = RunHistory(self.path / "run" if self.path else None)
        config = TrainerConfig(
            hpo=hpo,
            stacking=stacking,
            ensemble_size=ensemble_size,
            infer_limit=infer_limit,
            seed=seed,
            n_jobs=n_jobs,
            excluded_families=tuple(excluded_families or ()),
            extra_models=available_fm_models(use_gpu_models, allow_noncommercial),
        )
        self.trainer = Trainer(self.task, splits, budget, self.history, config, callback)
        ensemble = self.trainer.fit(X, y, portfolio if portfolio is not None else DEFAULT_PORTFOLIO)
        self.trainer.callback = None  # UI callbacks are often not picklable

        refitted: list[str] = []
        if refit_full:
            refitted = self.trainer.refit_full(X, y)

        self.fit_summary = {
            "problem_type": self.task.problem_type,
            "metric": self.task.metric.name,
            "validation": splits.strategy,
            "n_rows": len(X),
            "n_features": X.shape[1],
            "ensemble_val_score": self.task.metric.display(ensemble.score),
            "ensemble_weights": ensemble.weights,
            "refitted": refitted,
            "fit_seconds": round(budget.elapsed(), 2),
            "models_trained": len(self.trainer.models),
        }
        logger.info("Fit finished in %.1fs", budget.elapsed())
        if self.path is not None:
            self.save(self.path)
        return self

    def _configure_logging(self) -> None:
        logger.setLevel(logging.INFO if self.verbosity > 0 else logging.WARNING)
        if not logger.handlers:
            handler = logging.StreamHandler(sys.stdout)
            handler.setFormatter(logging.Formatter("[autotab] %(message)s"))
            logger.addHandler(handler)

    # ------------------------------------------------------------------ predict
    def _check_fitted(self) -> tuple[Task, FeaturePreprocessor, Trainer]:
        if self.task is None or self.preprocessor is None or self.trainer is None:
            raise RuntimeError("Predictor is not fitted")
        return self.task, self.preprocessor, self.trainer

    def _raw_predict(self, data: pd.DataFrame) -> np.ndarray:
        _, prep, trainer = self._check_fitted()
        X = data.drop(columns=[self.label], errors="ignore").reset_index(drop=True)
        return trainer.predict(prep.transform(X))

    def predict(self, data: pd.DataFrame) -> pd.Series:
        task, _, _ = self._check_fitted()
        pred = self._raw_predict(data)
        return pd.Series(task.decode_labels(pred), index=data.index, name=self.label)

    def predict_proba(self, data: pd.DataFrame) -> pd.DataFrame:
        task, _, _ = self._check_fitted()
        if not task.is_classification:
            raise ValueError("predict_proba is only available for classification")
        return pd.DataFrame(self._raw_predict(data), index=data.index, columns=task.classes)

    def evaluate(self, data: pd.DataFrame) -> float:
        """Score on labelled data in the metric's natural units."""
        task, _, _ = self._check_fitted()
        labelled = data[data[self.label].notna()]
        y = task.encode_y(labelled[self.label])
        if task.is_classification and (y < 0).any():
            raise ValueError("Evaluation data contains classes unseen during fit")
        return task.metric.display(task.metric.score(y, self._raw_predict(labelled)))

    # ------------------------------------------------------------------ reporting
    def leaderboard(self) -> pd.DataFrame:
        task, _, trainer = self._check_fitted()
        weights = trainer.ensemble.weights if trainer.ensemble else {}
        rows = []
        for name, bag in trainer.models.items():
            rows.append(
                {
                    "model": name,
                    "family": bag.family,
                    "level": trainer.levels[name],
                    f"val_{task.metric.name}": task.metric.display(trainer.scores[name]),
                    "ensemble_weight": round(weights.get(name, 0.0), 4),
                    "fit_time_s": round(bag.fit_time, 2),
                    "pred_ms_per_1k_rows": round(bag.pred_time_per_row * 1e6, 3),
                    "refit": bag.refit_model is not None,
                }
            )
        if trainer.ensemble is not None:
            rows.append(
                {
                    "model": "WeightedEnsemble",
                    "family": "ensemble",
                    "level": max(trainer.levels.values()) + 1,
                    f"val_{task.metric.name}": task.metric.display(trainer.ensemble.score),
                    "ensemble_weight": 1.0,
                    "fit_time_s": None,
                    "pred_ms_per_1k_rows": None,
                    "refit": None,
                }
            )
        board = pd.DataFrame(rows)
        ascending = task.metric.error_name is not None
        return board.sort_values(f"val_{task.metric.name}", ascending=ascending).reset_index(drop=True)

    def trials(self) -> pd.DataFrame:
        """Every attempted model including skipped / failed / timed out ones."""
        return self.history.to_frame()

    def feature_summary(self) -> pd.DataFrame:
        _, prep, _ = self._check_fitted()
        return prep.summary()

    # ------------------------------------------------------------------ persistence
    def save(self, path: str | Path) -> Path:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        joblib.dump(self, path / MODEL_FILE)
        return path

    @classmethod
    def load(cls, path: str | Path) -> Predictor:
        obj = joblib.load(Path(path) / MODEL_FILE)
        if not isinstance(obj, Predictor):
            raise TypeError("File does not contain an autotab Predictor")
        if getattr(obj, "format_version", None) != FORMAT_VERSION:
            raise ValueError(
                f"Saved format version {getattr(obj, 'format_version', None)} != supported {FORMAT_VERSION}"
            )
        return obj
