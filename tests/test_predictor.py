from __future__ import annotations

import time

import numpy as np
import pandas as pd
import pytest

from autotab import Predictor
from autotab.cli import main as cli_main
from autotab.models.base import BaseModel
from autotab.models.registry import MODEL_REGISTRY, register_model
from autotab.portfolio import ModelConfig


@pytest.mark.parametrize("dataset", ["binary_df", "multiclass_df", "regression_df"])
def test_end_to_end(dataset, request, fast_portfolio):
    df = request.getfixturevalue(dataset)
    train, test = df.iloc[:320], df.iloc[320:]
    p = Predictor("target", verbosity=0).fit(train, time_limit=60, portfolio=fast_portfolio, hpo=False, n_jobs=2)
    pred = p.predict(test)
    assert len(pred) == len(test)
    assert set(pred.unique()) <= set(df["target"].unique()) or p.task.problem_type == "regression"
    board = p.leaderboard()
    assert board.iloc[0]["model"] == "WeightedEnsemble" or board["ensemble_weight"].sum() > 0
    assert "Dummy" in set(board["model"])
    p.evaluate(test)
    if p.task.is_classification:
        proba = p.predict_proba(test)
        assert list(proba.columns) == p.task.classes


def test_ensemble_beats_dummy(binary_df, fast_portfolio):
    p = Predictor("target", verbosity=0).fit(binary_df, time_limit=60, portfolio=fast_portfolio, hpo=False, n_jobs=2)
    board = p.leaderboard().set_index("model")
    assert board.loc["WeightedEnsemble", "val_roc_auc"] > board.loc["Dummy", "val_roc_auc"] + 0.2


def test_time_limit_respected(binary_df):
    big = pd.concat([binary_df] * 5, ignore_index=True)
    start = time.monotonic()
    Predictor("target", verbosity=0).fit(big, time_limit=20, n_jobs=2)
    assert time.monotonic() - start < 20 * 1.1 + 10


@register_model
class _AlwaysFails(BaseModel):
    family = "always_fails"

    def _fit(self, X, y, X_val, y_val, deadline):
        raise RuntimeError("boom")


def test_all_models_fail_falls_back_to_dummy(binary_df):
    p = Predictor("target", verbosity=0).fit(
        binary_df, time_limit=30, portfolio=[ModelConfig("Bad", "always_fails")], hpo=False
    )
    assert p.fit_summary["ensemble_weights"] == {"Dummy": 1.0}
    assert len(p.predict(binary_df)) == len(binary_df)
    trials = p.trials()
    assert (trials.loc[trials["name"] == "Bad", "status"] == "failed").all()


def test_hpo_adds_trials(regression_df):
    p = Predictor("target", verbosity=0).fit(
        regression_df, time_limit=25, portfolio=[ModelConfig("LightGBM", "lightgbm")], n_jobs=2
    )
    trials = p.trials()
    assert (trials["source"] == "hpo").sum() >= 1


def test_stacking_and_refit_full(multiclass_df, fast_portfolio, tmp_path):
    train, test = multiclass_df.iloc[:350], multiclass_df.iloc[350:]
    p = Predictor("target", path=tmp_path / "m", verbosity=0).fit(
        train, time_limit=90, portfolio=fast_portfolio, hpo=False, stacking=True, refit_full=True, n_jobs=2
    )
    assert any(level == 2 for level in p.trainer.levels.values())
    assert p.fit_summary["refitted"]
    before = p.predict_proba(test)
    loaded = Predictor.load(tmp_path / "m")
    np.testing.assert_allclose(loaded.predict_proba(test).to_numpy(), before.to_numpy())
    assert (tmp_path / "m" / "run" / "trials.jsonl").exists()


def test_groups_column(binary_df, fast_portfolio):
    df = binary_df.copy()
    df["grp"] = np.arange(len(df)) // 20
    p = Predictor("target", verbosity=0).fit(df, time_limit=60, portfolio=fast_portfolio, hpo=False, groups="grp")
    assert p.fit_summary["validation"].startswith("group-kfold")
    assert len(p.predict(df)) == len(df)


def test_missing_labels_and_custom_metric(binary_df, fast_portfolio):
    df = binary_df.copy()
    df.loc[:9, "target"] = None
    p = Predictor("target", eval_metric="accuracy", verbosity=0).fit(
        df, time_limit=60, portfolio=fast_portfolio, hpo=False
    )
    assert p.fit_summary["n_rows"] == len(df) - 10
    assert 0.5 < p.fit_summary["ensemble_val_score"] <= 1.0


def test_cli_fit_predict(binary_df, tmp_path, monkeypatch):
    train_csv, test_csv = tmp_path / "train.csv", tmp_path / "test.csv"
    binary_df.to_csv(train_csv, index=False)
    binary_df.drop(columns=["target"]).head(20).to_csv(test_csv, index=False)
    out = tmp_path / "model"
    assert (
        cli_main(
            [
                "fit",
                str(train_csv),
                "--label",
                "target",
                "--out",
                str(out),
                "--time-limit",
                "30",
                "--no-hpo",
                "--folds",
                "3",
            ]
        )
        == 0
    )
    assert cli_main(["predict", str(out), str(test_csv), "--out", str(tmp_path / "p.csv"), "--proba"]) == 0
    preds = pd.read_csv(tmp_path / "p.csv")
    assert preds.shape == (20, 2)


def teardown_module(module):
    MODEL_REGISTRY.pop("always_fails", None)


def test_stacking_skipped_with_holdout(binary_df, fast_portfolio):
    p = Predictor("target", verbosity=0).fit(
        binary_df, time_limit=60, portfolio=fast_portfolio, hpo=False, stacking=True, holdout_frac=0.2
    )
    assert all(level == 1 for level in p.trainer.levels.values())
    assert len(p.predict(binary_df)) == len(binary_df)


def test_auc_ensemble_excludes_dummy_and_predicts_both_classes(binary_df, fast_portfolio):
    """Regression test: with AUC, GES used to pick the constant model on ties (weight ~0.9),
    squashing probabilities so predict() returned only the majority class."""
    p = Predictor("target", verbosity=0).fit(binary_df, time_limit=60, portfolio=fast_portfolio, hpo=False, n_jobs=2)
    assert "Dummy" not in p.fit_summary["ensemble_weights"]
    pred = p.predict(binary_df)
    assert pred.nunique() == 2
    assert (pred == binary_df["target"]).mean() > 0.8


@pytest.mark.parametrize("dataset, metric, calibrated", [("multiclass_df", None, True), ("binary_df", None, False)])
def test_calibration_only_for_log_loss(dataset, metric, calibrated, request, fast_portfolio, tmp_path):
    df = request.getfixturevalue(dataset)
    p = Predictor("target", eval_metric=metric, verbosity=0)
    p.fit(df, time_limit=60, portfolio=fast_portfolio, hpo=False, n_jobs=2)
    assert (p.trainer.temperature != 1.0) == calibrated
    loaded = Predictor.load(p.save(tmp_path))
    pd.testing.assert_frame_equal(loaded.predict_proba(df), p.predict_proba(df))
