"""Runner for autotab variants and the single-LightGBM baseline (project venv).

python benchmarks/run_autotab.py --system autotab --time-limit 60 --seeds 0,1,2
  systems: autotab          default settings (portfolio + HPO + GES)
           autotab_stack    + L2 stacking
           autotab_meta     portfolio read from results/portfolios/{dataset}.json (leave-one-dataset-out)
           lgbm_default     one LightGBM with library defaults, no CV (reference floor)
  A suffix names a separate result folder for a later engine version (e.g. autotab_v3,
  autotab_meta3); the prefix decides the variant.

For `autotab` the OOF and test predictions of every L1 model are saved to details.npz,
which ablation.py uses to replay the run without the ensemble / HPO / bagging.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
from common import LABEL, ROOT, Split, parse_list, run_all, run_dir

from autotab import Predictor
from autotab.data import FeaturePreprocessor
from autotab.portfolio import ModelConfig
from autotab.task import Task

PORTFOLIOS = ROOT / "results" / "portfolios"


def _task(split: Split) -> Task:
    return Task.infer(split.train[LABEL], split.problem_type, split.metric)


def _check_classes(task: Task, split: Split) -> None:
    if task.is_classification and [str(c) for c in task.classes] != split.classes:
        raise RuntimeError(f"class order mismatch: {task.classes} vs {split.classes}")


def load_portfolio(dataset: str) -> list[ModelConfig]:
    raw = json.loads((PORTFOLIOS / f"{dataset}.json").read_text(encoding="utf-8"))
    return [ModelConfig(c["name"], c["family"], c["params"]) for c in raw]


def save_details(p: Predictor, split: Split, out: Path) -> None:
    assert p.trainer is not None and p.preprocessor is not None and p.task is not None
    trainer = p.trainer
    X_test = p.preprocessor.transform(split.test.drop(columns=[LABEL]).reset_index(drop=True))
    names = [n for n in trainer.models if trainer.levels[n] == 1]
    sources = {r.name: r.source for r in p.history.records if r.status == "ok"}
    np.savez_compressed(
        out / "details.npz",
        names=np.array(names),
        sources=np.array([sources.get(n, "?") for n in names]),
        families=np.array([trainer.models[n].family for n in names]),
        val_scores=np.array([trainer.scores[n] for n in names]),
        fit_times=np.array([trainer.models[n].fit_time for n in names]),
        oof=np.stack([trainer.oof[n] for n in names]),
        test=np.stack([trainer.models[n].predict(X_test) for n in names]),
        y_train=p.task.encode_y(split.train[LABEL].reset_index(drop=True)),
        mask=trainer.splits.mask,
    )


def make_autotab(system: str):
    def fit_predict(split: Split, time_limit: float) -> tuple[np.ndarray, dict[str, Any]]:
        portfolio = load_portfolio(split.dataset) if system.startswith("autotab_meta") else None
        p = Predictor(LABEL, problem_type=split.problem_type, eval_metric=split.metric, verbosity=0)
        p.fit(
            split.train,
            time_limit=time_limit,
            seed=split.seed,
            stacking=system.startswith("autotab_stack"),
            portfolio=portfolio,
        )
        assert p.task is not None
        _check_classes(p.task, split)
        pred = p._raw_predict(split.test)
        trials = p.trials()
        info = {
            "fit_s": p.fit_summary["fit_seconds"],
            "val_score": p.fit_summary["ensemble_val_score"],
            "models_ok": int((trials["status"] == "ok").sum()),
            "timeouts": int((trials["status"] == "timeout").sum()),
            "failed": int((trials["status"] == "failed").sum()),
            "hpo_trials": int(((trials["source"] == "hpo") & (trials["status"] == "ok")).sum()),
            "weights": p.fit_summary["ensemble_weights"],
            "validation": p.fit_summary["validation"],
        }
        if system.startswith("autotab"):
            save_details(p, split, run_dir(system, split.dataset, split.seed))
        return pred, info

    return fit_predict


def lgbm_default(split: Split, time_limit: float) -> tuple[np.ndarray, dict[str, Any]]:
    task = _task(split)
    _check_classes(task, split)
    prep = FeaturePreprocessor().fit(split.train.drop(columns=[LABEL]))
    Xtr, Xte = prep.transform(split.train.drop(columns=[LABEL])), prep.transform(split.test.drop(columns=[LABEL]))
    y = task.encode_y(split.train[LABEL])
    if task.is_classification:
        return lgb.LGBMClassifier(verbosity=-1, random_state=split.seed).fit(Xtr, y).predict_proba(Xte), {}
    return lgb.LGBMRegressor(verbosity=-1, random_state=split.seed).fit(Xtr, y).predict(Xte), {}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--system", required=True, help="autotab* | autotab_stack* | autotab_meta* | lgbm_default")
    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    fn = lgbm_default if args.system == "lgbm_default" else make_autotab(args.system)
    run_all(args.system, fn, parse_list(args.datasets), parse_list(args.seeds, int) or [0], args.time_limit)


if __name__ == "__main__":
    main()
