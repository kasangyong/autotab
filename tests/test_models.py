from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autotab.data import FeaturePreprocessor
from autotab.models.registry import MODEL_REGISTRY
from autotab.task import Task

FAMILIES = ["dummy", "linear", "lightgbm", "xgboost", "catboost", "random_forest", "extra_trees", "knn", "mlp"]
SMALL = {
    "lightgbm": {"n_estimators": 100},
    "xgboost": {"n_estimators": 100},
    "catboost": {"iterations": 100},
    "random_forest": {"n_estimators": 50},
    "extra_trees": {"n_estimators": 50},
    "mlp": {"max_iter": 50},
}


def _prepare(df: pd.DataFrame):
    X_raw = df.drop(columns=["target"])
    X = FeaturePreprocessor().fit(X_raw).transform(X_raw)
    task = Task.infer(df["target"])
    return X, task.encode_y(df["target"]), task


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("dataset", ["binary_df", "multiclass_df", "regression_df"])
def test_model_fit_predict_shapes(family, dataset, request):
    X, y, task = _prepare(request.getfixturevalue(dataset))
    model = MODEL_REGISTRY[family](task, SMALL.get(family, {}), seed=0, n_jobs=2)
    model.fit(X.iloc[:300], y[:300], X.iloc[300:], y[300:])
    pred = model.predict(X.iloc[300:])
    if task.is_classification:
        assert pred.shape == (len(X) - 300, task.n_classes)
        np.testing.assert_allclose(pred.sum(axis=1), 1.0, atol=1e-6)
    else:
        assert pred.shape == (len(X) - 300,)
    assert np.isfinite(pred).all()


@pytest.mark.parametrize("family", ["lightgbm", "xgboost", "catboost", "linear"])
def test_missing_class_in_training_fold_is_aligned(family, multiclass_df):
    X, y, task = _prepare(multiclass_df)
    keep = y != 2
    model = MODEL_REGISTRY[family](task, SMALL.get(family, {}), n_jobs=2)
    model.fit(X[keep], y[keep], X, y)
    pred = model.predict(X.head(10))
    assert pred.shape == (10, 3)
    assert np.allclose(pred[:, 2], 0.0)


@pytest.mark.parametrize("family", ["lightgbm", "xgboost", "catboost"])
def test_gbdt_refit_params_from_early_stopping(family, binary_df):
    X, y, task = _prepare(binary_df)
    model = MODEL_REGISTRY[family](task, {}, n_jobs=2)
    model.fit(X.iloc[:300], y[:300], X.iloc[300:], y[300:])
    params = model.refit_params()
    assert params and 0 < next(iter(params.values())) < 10_000


@pytest.mark.parametrize("family", ["lightgbm", "xgboost", "catboost", "random_forest"])
def test_deadline_stops_training_quickly(family, binary_df):
    import time

    X, y, task = _prepare(binary_df)
    big = pd.concat([X] * 20, ignore_index=True)
    yy = np.tile(y, 20)
    params = {"random_forest": {"n_estimators": 100_000}}.get(family, {})
    model = MODEL_REGISTRY[family](task, params, n_jobs=2)
    start = time.monotonic()
    model.fit(big, yy, deadline=time.monotonic() + 2.0)
    assert time.monotonic() - start < 8.0
    assert model.predict(X.head(5)).shape == (5, 2)


def test_mlp_stops_at_deadline():
    import time

    from sklearn.datasets import make_classification

    from autotab.models.sklearn_models import MLPModel
    from autotab.task import Task

    X, y = make_classification(n_samples=20000, n_features=40, random_state=0)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(40)])
    task = Task.infer(pd.Series(y))
    model = MLPModel(task, {"hidden_layer_sizes": (512, 512), "max_iter": 500})
    start = time.monotonic()
    model.fit(X, y, deadline=start + 1.5)
    # The deadline is checked between epochs, so allow a few slow epochs; unbounded this runs 500.
    assert model.model.named_steps["est"].n_iter_ < 50
    assert time.monotonic() - start < 30.0
    assert model.predict(X).shape == (len(X), 2)


def test_forest_stops_near_deadline_on_slow_trees():
    """Deep regression trees: a fixed 50-tree chunk used to overshoot the deadline by tens of seconds."""
    import time

    from sklearn.datasets import make_regression

    from autotab.models.sklearn_models import ExtraTreesModel
    from autotab.task import Task

    X, y = make_regression(n_samples=20000, n_features=60, noise=50.0, random_state=0)
    X = pd.DataFrame(X, columns=[f"f{i}" for i in range(60)])
    model = ExtraTreesModel(Task.infer(pd.Series(y), "regression"), {"n_estimators": 300}, n_jobs=1)
    start = time.monotonic()
    model.fit(X, y, deadline=start + 3.0)
    assert time.monotonic() - start < 8.0
    assert 0 < model.model.n_estimators < 300
