"""FLAML runner. Run with the FLAML venv:

<flaml-venv>/bin/python benchmarks/run_flaml.py --time-limit 60
"""

from __future__ import annotations

import argparse
import time
from typing import Any

import numpy as np
import pandas as pd
from common import LABEL, Split, align_proba, parse_list, run_all
from flaml import AutoML


def fit_predict(split: Split, time_limit: float) -> tuple[np.ndarray, dict[str, Any]]:
    X, y = split.train.drop(columns=[LABEL]), split.train[LABEL]
    automl = AutoML()
    start = time.monotonic()
    automl.fit(
        X_train=X,
        y_train=y,
        task="regression" if split.problem_type == "regression" else "classification",
        metric=split.metric,
        time_budget=time_limit,
        seed=split.seed,
        n_jobs=-1,
        verbose=0,
    )
    fit_s = time.monotonic() - start
    test = split.test.drop(columns=[LABEL])
    if split.problem_type == "regression":
        pred = np.asarray(automl.predict(test), dtype=float)
    else:
        proba = pd.DataFrame(automl.predict_proba(test), columns=list(automl.classes_))
        pred = align_proba(proba, split.classes)
    return pred, {"fit_s": round(fit_s, 2), "best_estimator": automl.best_estimator}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float, default=60)
    parser.add_argument("--datasets", default=None)
    parser.add_argument("--seeds", default="0,1,2")
    args = parser.parse_args()
    run_all("flaml", fit_predict, parse_list(args.datasets), parse_list(args.seeds, int) or [0], args.time_limit)


if __name__ == "__main__":
    main()
