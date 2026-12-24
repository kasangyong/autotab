"""Compare autotab with a single default LightGBM on held-out test splits.

Usage:
    python benchmarks/run_benchmark.py --time-limit 120 [--datasets adult,credit-g] [--seeds 0,1]

Datasets come from scikit-learn (built-in or OpenML download); ones that fail to
download are skipped. Scores are in the metric's natural units (errors lower = better).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn import datasets as skd
from sklearn.model_selection import train_test_split

from autotab import Predictor
from autotab.data import FeaturePreprocessor
from autotab.task import Task

OPENML = {  # name: (openml name, version)
    "adult": ("adult", 2),
    "credit-g": ("credit-g", 1),
    "bank-marketing": ("bank-marketing", 1),
    "phoneme": ("phoneme", 1),
    "vehicle": ("vehicle", 1),
}


def load(name: str) -> pd.DataFrame:
    if name == "breast_cancer":
        d = skd.load_breast_cancer(as_frame=True)
    elif name == "wine":
        d = skd.load_wine(as_frame=True)
    elif name == "diabetes":
        d = skd.load_diabetes(as_frame=True)
    elif name == "california":
        d = skd.fetch_california_housing(as_frame=True)
    else:
        oml_name, version = OPENML[name]
        try:
            d = skd.fetch_openml(oml_name, version=version, as_frame=True, parser="auto")
        except TypeError:  # sklearn's pandas ARFF parser fails on some datasets under pandas 3
            d = skd.fetch_openml(oml_name, version=version, as_frame=True, parser="liac-arff")
    df = d.frame.copy()
    if "target" not in df.columns:
        df = df.rename(columns={d.target.name: "target"})
    return df


def lightgbm_baseline(train: pd.DataFrame, test: pd.DataFrame, task: Task) -> np.ndarray:
    prep = FeaturePreprocessor().fit(train.drop(columns=["target"]))
    Xtr, Xte = prep.transform(train.drop(columns=["target"])), prep.transform(test.drop(columns=["target"]))
    y = task.encode_y(train["target"])
    if task.is_classification:
        model = lgb.LGBMClassifier(verbosity=-1, random_state=0).fit(Xtr, y)
        return model.predict_proba(Xte)
    return lgb.LGBMRegressor(verbosity=-1, random_state=0).fit(Xtr, y).predict(Xte)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--time-limit", type=float, default=120)
    parser.add_argument("--datasets", default="breast_cancer,wine,diabetes,california,credit-g,phoneme,vehicle,adult")
    parser.add_argument("--seeds", default="0")
    parser.add_argument("--max-rows", type=int, default=20_000, help="subsample larger datasets")
    args = parser.parse_args()

    rows = []
    for name in args.datasets.split(","):
        try:
            df = load(name)
        except Exception as e:
            print(f"skip {name}: {type(e).__name__}: {e}")
            continue
        if len(df) > args.max_rows:
            df = df.sample(args.max_rows, random_state=0)
        for seed in [int(s) for s in args.seeds.split(",")]:
            task = Task.infer(df["target"])
            stratify = df["target"] if task.is_classification else None
            train, test = train_test_split(df, test_size=0.25, random_state=seed, stratify=stratify)
            y_test = task.encode_y(test["target"])

            start = time.monotonic()
            p = Predictor("target", verbosity=0).fit(train, time_limit=args.time_limit, seed=seed)
            elapsed = time.monotonic() - start
            auto = p.evaluate(test)
            base = task.metric.display(task.metric.score(y_test, lightgbm_baseline(train, test, task)))
            better = auto < base if task.metric.error_name else auto > base
            rows.append(
                {
                    "dataset": name,
                    "seed": seed,
                    "rows": len(df),
                    "problem": task.problem_type,
                    "metric": task.metric.name,
                    "autotab": round(auto, 5),
                    "lgbm_default": round(base, 5),
                    "autotab_wins": bool(better),
                    "fit_s": round(elapsed, 1),
                    "models": p.fit_summary["models_trained"],
                }
            )
            print(rows[-1])

    result = pd.DataFrame(rows)
    out = Path(__file__).parent / "results"
    out.mkdir(exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    result.to_csv(out / f"benchmark-{stamp}.csv", index=False)
    print(result.to_string(index=False))
    if len(result):
        print(json.dumps({"win_rate_vs_lgbm_default": float(result["autotab_wins"].mean())}))


if __name__ == "__main__":
    main()
