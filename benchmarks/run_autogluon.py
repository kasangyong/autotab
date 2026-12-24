"""AutoGluon runner. Run with the AutoGluon venv (kept outside the project venv):

<autogluon-venv>/bin/python benchmarks/run_autogluon.py --preset best_quality --time-limit 60
"""

from __future__ import annotations

import argparse
import shutil
import tempfile
import time
from typing import Any

import numpy as np
from autogluon.tabular import TabularPredictor
from common import LABEL, Split, align_proba, parse_list, run_all

AG_METRIC = {"roc_auc": "roc_auc", "log_loss": "log_loss", "rmse": "root_mean_squared_error"}


def make_fit_predict(preset: str, extra_fit_args: dict[str, Any]):
    def fit_predict(split: Split, time_limit: float) -> tuple[np.ndarray, dict[str, Any]]:
        workdir = tempfile.mkdtemp(prefix="ag_bench_")
        try:
            start = time.monotonic()
            predictor = TabularPredictor(
                label=LABEL,
                problem_type=split.problem_type,
                eval_metric=AG_METRIC[split.metric],
                path=workdir,
                verbosity=0,
            ).fit(split.train, time_limit=time_limit, presets=preset, **extra_fit_args)
            fit_s = time.monotonic() - start
            test = split.test.drop(columns=[LABEL])
            if split.problem_type == "regression":
                pred = predictor.predict(test).to_numpy(dtype=float)
            else:
                pred = align_proba(predictor.predict_proba(test, as_multiclass=True), split.classes)
            board = predictor.leaderboard(silent=True)
            info = {"fit_s": round(fit_s, 2), "models_ok": int(len(board)), "best_model": predictor.model_best}
            return pred, info
        finally:
            shutil.rmtree(workdir, ignore_errors=True)

    return fit_predict


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--preset", default="best_quality")
    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--no-dystack", action="store_true", help="dynamic_stacking=False")
    parser.add_argument("--sequential", action="store_true", help="fit bag folds sequentially (no Ray)")
    parser.add_argument("--system", default=None, help="result folder name (default autogluon_<preset>)")
    args = parser.parse_args()
    system = args.system or f"autogluon_{args.preset.split('_')[0]}"
    extra: dict[str, Any] = {}
    if args.no_dystack:
        extra["dynamic_stacking"] = False
    if args.sequential:
        extra["ag_args_ensemble"] = {"fold_fitting_strategy": "sequential_local"}
    run_all(
        system,
        make_fit_predict(args.preset, extra),
        parse_list(args.datasets),
        parse_list(args.seeds, int) or [0],
        args.time_limit,
    )


if __name__ == "__main__":
    main()
