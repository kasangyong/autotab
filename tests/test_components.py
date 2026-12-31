from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from autotab.budget import TimeBudget
from autotab.data import FeaturePreprocessor
from autotab.ensemble import apply_temperature, caruana_selection, fit_temperature
from autotab.metrics import BINARY, MULTICLASS, REGRESSION, get_metric
from autotab.models.fm import available_fm_models
from autotab.models.registry import MODEL_REGISTRY
from autotab.portfolio import build_greedy_portfolio
from autotab.task import Task, infer_problem_type
from autotab.validation import make_splits


def test_infer_problem_type():
    assert infer_problem_type(pd.Series(["a", "b", "a"])) == BINARY
    assert infer_problem_type(pd.Series(["a", "b", "c"])) == MULTICLASS
    assert infer_problem_type(pd.Series(np.random.default_rng(0).normal(size=100))) == REGRESSION
    assert infer_problem_type(pd.Series([0, 1, 2] * 100)) == MULTICLASS
    with pytest.raises(ValueError):
        infer_problem_type(pd.Series([1, 1, 1]))


def test_task_encoding_roundtrip():
    task = Task.infer(pd.Series(["no", "yes", "no"]))
    y = task.encode_y(pd.Series(["yes", "no", "maybe"]))
    assert y.tolist() == [1, 0, -1]
    proba = np.array([[0.2, 0.8], [0.9, 0.1]])
    assert task.decode_labels(proba).tolist() == ["yes", "no"]


def test_metric_errors_are_negated():
    rmse = get_metric("rmse", REGRESSION)
    assert rmse.score(np.array([0.0, 0.0]), np.array([3.0, 4.0])) == pytest.approx(-np.sqrt(12.5))
    assert rmse.display(-2.0) == 2.0
    with pytest.raises(ValueError):
        get_metric("roc_auc", MULTICLASS)


def test_preprocessor_types(binary_df):
    X = binary_df.drop(columns=["target"])
    prep = FeaturePreprocessor().fit(X)
    assert "row_id" in prep.dropped
    assert "color" in prep.categorical
    assert "date" in prep.datetime
    assert "flag" in prep.numeric
    out = prep.transform(X)
    assert "date.hour" not in out.columns  # constant part is dropped
    assert "date.month" in out.columns
    assert isinstance(out["color"].dtype, pd.CategoricalDtype)
    unseen = X.head(3).copy()
    unseen["color"] = "purple"
    assert prep.transform(unseen)["color"].isna().all()


def test_stratified_splits_cover_every_row_once():
    y = np.array([0] * 50 + [1] * 30 + [2] * 3)
    splits = make_splits(y, is_classification=True, num_folds=5)
    val = np.concatenate([va for _, va in splits.folds])
    assert sorted(val.tolist()) == list(range(len(y)))
    assert splits.mask.all()


def test_holdout_split_mask():
    y = np.arange(100, dtype=float)
    splits = make_splits(y, is_classification=False, holdout_frac=0.2)
    assert splits.n_folds == 1
    assert splits.mask.sum() == 20


def test_group_splits_keep_groups_together():
    y = np.zeros(60, dtype=int)
    y[::2] = 1
    groups = np.repeat(np.arange(12), 5)
    splits = make_splits(y, True, num_folds=4, groups=groups)
    for tr, va in splits.folds:
        assert not set(groups[tr]) & set(groups[va])


def test_caruana_picks_best_and_returns_best_iteration():
    y = np.array([0, 1, 0, 1, 1, 0])
    good = np.column_stack([1 - y * 0.9, y * 0.9 + 0.05])
    bad = np.full((6, 2), 0.5)
    result = caruana_selection({"good": good, "bad": bad}, y, get_metric("log_loss", BINARY), n_iter=10)
    assert result.weights == {"good": 1.0}
    assert result.score == max(result.trajectory)


def test_greedy_portfolio_prefers_complementary_configs():
    scores = pd.DataFrame(
        {"a": [1.0, 0.0, 0.5], "b": [0.9, 0.1, 0.5], "c": [0.0, 1.0, 0.4]},
        index=["d1", "d2", "d3"],
    )
    assert build_greedy_portfolio(scores, 2) == ["a", "c"]


def test_fm_plugin_disabled_without_gpu():
    assert available_fm_models(False, True) == []
    assert available_fm_models("auto", True) == []  # dev machine: no torch / CUDA


def test_capabilities_skip_reason():
    task = Task.infer(pd.Series([0, 1] * 10))
    caps = MODEL_REGISTRY["tabpfn"].capabilities
    assert caps.supports(task, n_rows=50_000, n_features=10) is not None
    assert caps.supports(task, n_rows=500, n_features=10) is None


def test_time_budget():
    b = TimeBudget(10)
    assert 9 < b.remaining() <= 10
    assert TimeBudget(None).remaining() == float("inf")


def _bag_inputs(binary_df):
    task = Task.infer(binary_df["target"])
    X_raw = binary_df.drop(columns=["target"])
    X = FeaturePreprocessor().fit(X_raw).transform(X_raw)
    y = task.encode_y(binary_df["target"])
    return task, X, y, make_splits(y, True, 5, None, None, 0)


@pytest.mark.parametrize("family", ["lightgbm", "catboost", "extra_trees"])
def test_parallel_bagging_matches_sequential(binary_df, family):
    from autotab.bagging import BaggedModel
    from autotab.models.registry import get_model_class

    task, X, y, splits = _bag_inputs(binary_df)
    params = {"n_estimators": 100} if family != "catboost" else {"iterations": 100}
    scores = []
    for n_jobs in (1, 4):  # 1 = one fold at a time, 4 = waves of 4 folds on threads
        bag = BaggedModel("m", get_model_class(family), params, task, n_jobs=n_jobs)
        oof = bag.fit(X, y, splits, TimeBudget(None))
        assert len(bag.fold_models) == splits.n_folds
        assert np.allclose(oof.sum(axis=1), 1.0)
        scores.append(task.metric.score(y, oof))
    assert abs(scores[0] - scores[1]) < 0.02


def test_late_folds_still_start_when_earlier_folds_overshoot(binary_df):
    """A tiny model budget must not leave the last folds with no time to start."""
    from autotab.bagging import BaggedModel
    from autotab.models.registry import get_model_class

    task, X, y, splits = _bag_inputs(binary_df)
    bag = BaggedModel("m", get_model_class("lightgbm"), {}, task, n_jobs=1)
    oof = bag.fit(X, y, splits, TimeBudget(60), model_time_limit=0.5)
    assert len(bag.fold_models) == splits.n_folds
    assert task.metric.score(y, oof) > 0.5


def test_caruana_stops_at_deadline():
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 200)
    preds = {f"m{i}": np.column_stack([1 - p, p]) for i, p in enumerate(rng.random((5, 200)))}
    res = caruana_selection(preds, y, get_metric("roc_auc", BINARY), n_iter=50, deadline=0.0)
    assert len(res.trajectory) == 1 and sum(res.weights.values()) == pytest.approx(1.0)


def test_temperature_sharpens_underconfident_probabilities():
    rng = np.random.default_rng(0)
    true = rng.dirichlet([0.3, 0.3, 0.3], size=4000)
    y = np.array([rng.choice(3, p=row) for row in true])
    metric = get_metric("log_loss", MULTICLASS)
    flat = apply_temperature(true, 2.0)
    t = fit_temperature(flat, y, metric)
    fixed = apply_temperature(flat, t)
    assert t == pytest.approx(0.5, abs=0.05)
    assert metric.score(y, fixed) > metric.score(y, flat)
    assert (fixed.argmax(axis=1) == flat.argmax(axis=1)).all()
    np.testing.assert_allclose(fixed.sum(axis=1), 1.0)


def test_temperature_handles_zero_probabilities():
    out = apply_temperature(np.array([[1.0, 0.0, 0.0], [0.0, 0.0, 1.0]]), 0.3)
    assert np.isfinite(out).all()
    np.testing.assert_allclose(out.sum(axis=1), 1.0)
