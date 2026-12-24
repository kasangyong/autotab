"""Offline evaluation matrix for portfolio learning (project venv).

python benchmarks/zoo.py [--workers 4] [--cap 20]

Evaluates a pool of candidate configs on every benchmark dataset using only the seed-0
TRAIN split (k-fold OOF score, same splitting rule as the engine); test rows are never
touched. Each config gets at most --cap seconds, about what one model receives inside a
60-second autotab run, so the matrix reflects quality under that budget. Configs run in
parallel processes with one thread each. Results are appended to results/zoo/zoo.jsonl,
so an interrupted run resumes where it stopped.
"""

from __future__ import annotations

import argparse
import json
import time
import warnings
from typing import Any

import optuna
from common import LABEL, ROOT, datasets_available, load_split
from joblib import Parallel, delayed

from autotab.bagging import BaggedModel
from autotab.budget import TimeBudget, TimeLimitExceeded
from autotab.data import FeaturePreprocessor
from autotab.models.registry import get_model_class
from autotab.portfolio import DEFAULT_PORTFOLIO, ModelConfig
from autotab.search import SEARCH_SPACES
from autotab.task import Task
from autotab.validation import make_splits

ZOO = ROOT / "results" / "zoo"
EXTRA = [
    ModelConfig("ExtraTrees_mf05", "extra_trees", {"max_features": 0.5, "min_samples_leaf": 2}),
    ModelConfig("RandomForest_mf05", "random_forest", {"max_features": 0.5, "min_samples_leaf": 2}),
    ModelConfig("KNN_k5", "knn", {"n_neighbors": 5, "weights": "distance"}),
    ModelConfig("MLP_wide", "mlp", {"hidden_layer_sizes": [256, 128], "alpha": 1e-3}),
    ModelConfig("Linear_strong_reg", "linear", {"C": 0.1, "alpha": 10.0}),
]


def candidates(n_random: int, seed: int = 0) -> list[ModelConfig]:
    configs = list(DEFAULT_PORTFOLIO) + list(EXTRA)
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    for k, family in enumerate(sorted(SEARCH_SPACES)):
        study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=seed + k))
        for i in range(n_random):
            params = SEARCH_SPACES[family](study.ask())
            configs.append(ModelConfig(f"{family}_r{i}", family, params))
    return configs


def evaluate(dataset: str, cfg: ModelConfig, cap: float) -> dict[str, Any]:
    warnings.filterwarnings("ignore")
    split = load_split(dataset, 0)
    task = Task.infer(split.train[LABEL], split.problem_type, split.metric)
    X_raw = split.train.drop(columns=[LABEL])
    X = FeaturePreprocessor().fit(X_raw).transform(X_raw)
    y = task.encode_y(split.train[LABEL])
    splits = make_splits(y, task.is_classification, None, None, None, 0)
    row: dict[str, Any] = {"dataset": dataset, "config": cfg.name, "family": cfg.family, "params": cfg.params}
    model_cls = get_model_class(cfg.family)
    reason = model_cls.capabilities.supports(task, len(X), X.shape[1])
    if reason:
        return row | {"status": "skipped", "error": reason}
    bag = BaggedModel(cfg.name, model_cls, cfg.params, task, seed=0, n_jobs=1)
    start = time.monotonic()
    try:
        oof = bag.fit(X, y, splits, TimeBudget(cap * 1.5), model_time_limit=cap)
    except TimeLimitExceeded as e:
        return row | {"status": "timeout", "error": str(e), "fit_time": time.monotonic() - start}
    except Exception as e:
        return row | {"status": "failed", "error": f"{type(e).__name__}: {e}", "fit_time": time.monotonic() - start}
    score = task.metric.score(y[splits.mask], oof[splits.mask])
    return row | {"status": "ok", "score": score, "fit_time": bag.fit_time}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--cap", type=float, default=20.0)
    parser.add_argument("--n-random", type=int, default=10)
    args = parser.parse_args()

    ZOO.mkdir(parents=True, exist_ok=True)
    out = ZOO / "zoo.jsonl"
    done = set()
    if out.exists():
        for line in out.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done.add((r["dataset"], r["config"]))
    configs = candidates(args.n_random)
    (ZOO / "candidates.json").write_text(
        json.dumps([{"name": c.name, "family": c.family, "params": c.params} for c in configs], indent=1),
        encoding="utf-8",
    )
    jobs = [(d, c) for d in datasets_available() for c in configs if (d, c.name) not in done]
    print(f"{len(configs)} configs, {len(jobs)} evaluations to run", flush=True)
    results = Parallel(n_jobs=args.workers, return_as="generator_unordered")(
        delayed(evaluate)(d, c, args.cap) for d, c in jobs
    )
    with open(out, "a", encoding="utf-8") as f:
        for i, r in enumerate(results, 1):
            f.write(json.dumps(r, default=str) + "\n")
            f.flush()
            if i % 50 == 0:
                print(f"{i}/{len(jobs)}", flush=True)


if __name__ == "__main__":
    main()
