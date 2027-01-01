"""Replay saved autotab runs without individual components (project venv).

python benchmarks/ablation.py

Uses details.npz (OOF + test predictions of every L1 model) written by
run_autotab.py --system autotab. Each variant re-selects models from the same pool,
so the differences isolate the selection/ensembling step; training is not repeated.

  full            GES over every model except the constant fallback (current engine)
  shipped         GES including the constant fallback (engine at benchmark time; sanity check vs pred.npy)
  no_hpo          GES over fallback + portfolio models only
  best_single     the single model with the best validation score
  avg_top5        plain average of the 5 best models by validation score
  gbdt_only       GES restricted to LightGBM / XGBoost / CatBoost
  lgbm_bagged     only the bagged default LightGBM (8/5-fold average, early stopping)
  lgbm_default    one unbagged LightGBM with library defaults (from its own run)

Also reports the validation-vs-test optimism of the shipped ensemble and best single model.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
from common import RUNS
from score import SUMMARY, collect, summarize, to_error, y_test

from autotab.ensemble import caruana_selection, weighted_prediction
from autotab.metrics import get_metric

GBDT = {"lightgbm", "xgboost", "catboost"}


def _ges(names, oof, test, y, metric, mask, keep, with_dummy: bool = False) -> tuple[np.ndarray, float]:
    idx = [i for i, n in enumerate(names) if keep(i, n) and (with_dummy or n != "Dummy")]
    if not idx:
        return np.full(test.shape[1:], np.nan), np.nan
    res = caruana_selection({names[i]: oof[i] for i in idx}, y, metric, mask=mask, n_iter=50)
    pred = weighted_prediction({names[i]: test[i] for i in idx if names[i] in res.weights}, res.weights)
    return pred, res.score


def replay(path) -> tuple[list[dict], dict]:
    d = np.load(path / "details.npz", allow_pickle=False)
    info = json.loads((path / "info.json").read_text(encoding="utf-8"))
    dataset, seed = info["dataset"], int(info["seed"])
    yt, problem, metric_name = y_test(dataset, seed)
    metric = get_metric(metric_name, problem)
    names = [str(n) for n in d["names"]]
    sources, families = [str(s) for s in d["sources"]], [str(f) for f in d["families"]]
    oof, test, y, mask, val = d["oof"], d["test"], d["y_train"], d["mask"], d["val_scores"]

    def err(pred: np.ndarray) -> float:
        if np.isnan(pred).any():
            return np.nan
        return to_error(metric_name, metric.display(metric.score(yt, pred)))

    order = np.argsort(-val)
    real = [i for i in order if names[i] != "Dummy"]
    full, full_val = _ges(names, oof, test, y, metric, mask, lambda i, n: True)
    variants = {
        "full": full,
        "no_hpo": _ges(names, oof, test, y, metric, mask, lambda i, n: sources[i] != "hpo")[0],
        "best_single": test[order[0]],
        "avg_top5": test[real[:5]].mean(axis=0) if real else test[order[0]],
        "gbdt_only": _ges(names, oof, test, y, metric, mask, lambda i, n: families[i] in GBDT)[0],
        "lgbm_bagged": test[names.index("LightGBM")] if "LightGBM" in names else np.full(test.shape[1:], np.nan),
        "shipped": _ges(names, oof, test, y, metric, mask, lambda i, n: True, with_dummy=True)[0],
    }
    rows = [
        {"system": k, "dataset": dataset, "seed": seed, "problem": problem, "metric": metric_name, "error": err(v)}
        for k, v in variants.items()
    ]
    shipped_val = to_error(metric_name, metric.display(float(full_val)))
    best_val = to_error(metric_name, metric.display(float(val[order[0]])))
    gaps = {
        "dataset": dataset,
        "seed": seed,
        "metric": metric_name,
        "ensemble_val": shipped_val,
        "ensemble_test": rows[0]["error"],
        "best_single_val": best_val,
        "best_single_test": rows[2]["error"],
        "n_models": len(names),
        "n_hpo": int(sum(s == "hpo" for s in sources)),
    }
    return rows, gaps


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--name", default="ablation", help="output file name in results/summary")
    parser.add_argument("--system", default="autotab", help="autotab* result folder to replay")
    args = parser.parse_args()
    rows, gaps = [], []
    paths = [p for p in sorted((RUNS / args.system).glob("*/seed*")) if (p / "details.npz").exists()]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for r, g in pool.map(replay, paths):
            rows += r
            gaps.append(g)
    df = pd.DataFrame(rows)
    base = collect(["lgbm_default", args.system])
    shipped = base[base["system"] == args.system].set_index(["dataset", "seed"])["error"]
    replayed = df[df["system"] == "shipped"].set_index(["dataset", "seed"])["error"]
    mismatch = (replayed - shipped.reindex(replayed.index)).abs().max()

    lgbm = base[base["system"] == "lgbm_default"][["system", "dataset", "seed", "problem", "metric", "error"]]
    lgbm = lgbm.merge(df[["dataset", "seed"]].drop_duplicates(), on=["dataset", "seed"])
    df = pd.concat([df, lgbm], ignore_index=True)
    df["failed"] = df["error"].isna()
    df["error"] = df["error"].fillna(df.groupby(["dataset", "seed"])["error"].transform("max"))
    df["fit_s"] = 0.0

    g = pd.DataFrame(gaps)
    g["ensemble_optimism"] = g["ensemble_test"] - g["ensemble_val"]
    g["best_single_optimism"] = g["best_single_test"] - g["best_single_val"]
    g["ensemble_rel_optimism"] = g["ensemble_optimism"] / g["ensemble_test"].abs().clip(lower=1e-9)
    gap_table = g.groupby("metric")[
        ["ensemble_val", "ensemble_test", "ensemble_optimism", "best_single_optimism", "ensemble_rel_optimism"]
    ].mean()

    text = "# Ablation: autotab components\n\n"
    text += f"Sanity check, max |replayed shipped - pred.npy| error: {mismatch:.2e}\n\n"
    text += summarize(df, reference="full")
    text += "\n\n## Validation (OOF) vs test error, mean by metric\n\n"
    text += "optimism = test error - validation error (> 0 means validation was too optimistic)\n\n"
    text += gap_table.to_markdown(floatfmt=".4f")
    text += f"\n\nMean models per run: {g['n_models'].mean():.1f}, of which HPO: {g['n_hpo'].mean():.1f}\n"
    SUMMARY.mkdir(parents=True, exist_ok=True)
    (SUMMARY / f"{args.name}.md").write_text(text, encoding="utf-8")
    df.to_csv(SUMMARY / f"{args.name}.csv", index=False)
    g.to_csv(SUMMARY / f"{args.name}_gaps.csv", index=False)
    print(text)


if __name__ == "__main__":
    main()
