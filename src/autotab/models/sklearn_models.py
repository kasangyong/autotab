"""scikit-learn based models: linear, random forest, extra trees, KNN, MLP, constant."""

from __future__ import annotations

import time
import warnings
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import (
    ExtraTreesClassifier,
    ExtraTreesRegressor,
    RandomForestClassifier,
    RandomForestRegressor,
)
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.neural_network import MLPClassifier, MLPRegressor
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from autotab.budget import TimeLimitExceeded, seconds_left
from autotab.data import category_codes
from autotab.models.base import BaseModel, Capabilities

TREE_CHUNK = 50
NAN_FILL = -999.0


def _cat_columns(X: pd.DataFrame) -> list[str]:
    return [c for c in X.columns if isinstance(X[c].dtype, pd.CategoricalDtype)]


def _scaled_onehot(X: pd.DataFrame) -> ColumnTransformer:
    cats = _cat_columns(X)
    nums = [c for c in X.columns if c not in cats]
    return ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler()), nums),
            (
                "cat",
                make_pipeline(
                    SimpleImputer(strategy="constant", fill_value="__nan__"),
                    OneHotEncoder(handle_unknown="infrequent_if_exist", max_categories=30, sparse_output=False),
                ),
                cats,
            ),
        ]
    )


def _as_object(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    for col in _cat_columns(X):
        X[col] = X[col].astype(object)
    return X


class _PipelineModel(BaseModel):
    """Models that see one-hot categoricals and standardized numerics."""

    def _estimator(self) -> Any:
        raise NotImplementedError

    def _fit(self, X, y, X_val, y_val, deadline):
        self.model = Pipeline([("prep", _scaled_onehot(X)), ("est", self._estimator())])
        self.model.fit(_as_object(X), y)

    def _predict(self, X):
        Xo = _as_object(X)
        if self.task.is_classification:
            return self.model.predict_proba(Xo)
        return self.model.predict(Xo)


class LinearModel(_PipelineModel):
    family = "linear"
    default_params = {"C": 1.0, "alpha": 1.0}

    def _estimator(self):
        if self.task.is_classification:
            return LogisticRegression(C=self.params["C"], max_iter=2000)
        return Ridge(alpha=self.params["alpha"])


class KNNModel(_PipelineModel):
    family = "knn"
    capabilities = Capabilities(max_rows=200_000)
    default_params = {"n_neighbors": 15, "weights": "distance"}

    def _estimator(self):
        cls = KNeighborsClassifier if self.task.is_classification else KNeighborsRegressor
        return cls(n_neighbors=self.params["n_neighbors"], weights=self.params["weights"], n_jobs=self.n_jobs)

    def _fit(self, X, y, X_val, y_val, deadline):
        self.params["n_neighbors"] = max(1, min(self.params["n_neighbors"], len(X) - 1))
        super()._fit(X, y, X_val, y_val, deadline)


class _DeadlineMLP:
    """Stops sklearn's epoch loop at `deadline` by reporting "no improvement".

    sklearn then ends training and, with early_stopping, restores the best weights so far.
    Relies on MLP's per-epoch `_update_no_improvement_count` hook (checked on sklearn 1.9).
    """

    deadline: float | None = None
    n_iter_no_change: int
    _no_improvement_count: int

    def _update_no_improvement_count(self, *args: Any, **kwargs: Any) -> None:
        super()._update_no_improvement_count(*args, **kwargs)  # type: ignore[misc]
        if seconds_left(self.deadline) <= 0:
            self._no_improvement_count = self.n_iter_no_change + 1


if not hasattr(MLPClassifier, "_update_no_improvement_count"):  # private sklearn hook moved
    warnings.warn(
        "autotab: this scikit-learn version has no MLP epoch hook; MLP training will ignore time limits",
        RuntimeWarning,
        stacklevel=1,
    )


class _MLPClassifier(_DeadlineMLP, MLPClassifier):
    pass


class _MLPRegressor(_DeadlineMLP, MLPRegressor):
    pass


class MLPModel(_PipelineModel):
    family = "mlp"
    default_params = {
        "hidden_layer_sizes": (128, 64),
        "alpha": 1e-4,
        "learning_rate_init": 1e-3,
        "max_iter": 200,
    }

    def _estimator(self):
        kw = {
            "hidden_layer_sizes": tuple(self.params["hidden_layer_sizes"]),
            "alpha": self.params["alpha"],
            "learning_rate_init": self.params["learning_rate_init"],
            "max_iter": self.params["max_iter"],
            "early_stopping": True,
            "random_state": self.seed,
        }
        return _MLPClassifier(**kw) if self.task.is_classification else _MLPRegressor(**kw)

    def _fit(self, X, y, X_val, y_val, deadline):
        est = self._estimator()
        est.deadline = deadline
        self._y_mean, self._y_std = 0.0, 1.0
        if not self.task.is_classification:  # standardize the target (MLP regression is scale sensitive)
            self._y_mean, self._y_std = float(np.mean(y)), float(np.std(y)) or 1.0
            y = (y - self._y_mean) / self._y_std
        self.model = Pipeline([("prep", _scaled_onehot(X)), ("est", est)])
        self.model.fit(_as_object(X), y)

    def _predict(self, X):
        Xo = _as_object(X)
        if self.task.is_classification:
            return self.model.predict_proba(Xo)
        return self.model.predict(Xo) * self._y_std + self._y_mean


class _ForestModel(BaseModel):
    """Bagged trees grown in chunks so the deadline is checked between chunks."""

    clf_cls: Any = None
    reg_cls: Any = None
    default_params = {"n_estimators": 300, "max_features": "sqrt", "min_samples_leaf": 1}

    def _fit(self, X, y, X_val, y_val, deadline):
        cls = self.clf_cls if self.task.is_classification else self.reg_cls
        max_features = self.params["max_features"]
        if not self.task.is_classification and max_features == "sqrt":
            max_features = 1.0
        self.model = cls(
            n_estimators=0,
            warm_start=True,
            max_features=max_features,
            min_samples_leaf=self.params["min_samples_leaf"],
            n_jobs=self.n_jobs,
            random_state=self.seed,
        )
        Xn = category_codes(X).fillna(NAN_FILL).to_numpy()
        target = int(self.params["n_estimators"])
        # Start with one tree per thread to measure the cost of a tree, then size each chunk to fit
        # in half the remaining time: on deep regression trees an 8-tree first chunk took ~20 s.
        chunk, per_tree = max(1, self.n_jobs), 0.0
        while self.model.n_estimators < target:
            left = seconds_left(deadline)
            if left <= 0 or (per_tree > 0 and per_tree > left):
                if self.model.n_estimators == 0:
                    raise TimeLimitExceeded(f"{self.family}: deadline before first trees")
                break
            if per_tree > 0:
                chunk = int(min(TREE_CHUNK, max(1, 0.5 * left / per_tree)))
            added = min(target, self.model.n_estimators + chunk) - self.model.n_estimators
            start = time.monotonic()
            self.model.set_params(n_estimators=self.model.n_estimators + added)
            self.model.fit(Xn, y)
            per_tree = (time.monotonic() - start) / added

    def _predict(self, X):
        Xn = category_codes(X).fillna(NAN_FILL).to_numpy()
        if self.task.is_classification:
            return self.model.predict_proba(Xn)
        return self.model.predict(Xn)


class RandomForestModel(_ForestModel):
    family = "random_forest"
    clf_cls = RandomForestClassifier
    reg_cls = RandomForestRegressor


class ExtraTreesModel(_ForestModel):
    family = "extra_trees"
    clf_cls = ExtraTreesClassifier
    reg_cls = ExtraTreesRegressor


class DummyModel(BaseModel):
    """Class priors / mean. Always trained first so a prediction is always available."""

    family = "dummy"

    def _fit(self, X, y, X_val, y_val, deadline):
        if self.task.is_classification:
            self.model = np.bincount(y, minlength=self.n_local_classes) / len(y)
        else:
            self.model = float(np.mean(y))

    def _predict(self, X):
        if self.task.is_classification:
            return np.tile(self.model, (len(X), 1))
        return np.full(len(X), self.model)
