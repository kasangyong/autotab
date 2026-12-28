"""Score every saved run and write a comparison summary (project venv).

python benchmarks/score.py [--systems autotab,autogluon_best,flaml,lgbm_default] [--reference autotab]

Errors are lower-is-better everywhere: 1-AUC (binary), log_loss (multiclass), RMSE (regression).
A failed run gets the worst error any system reached on that task, and is counted separately.
Outputs results/summary/{name}.md and {name}.csv.
"""

from __future__ import annotations

import argparse
import json
from functools import cache

import numpy as np
import pandas as pd
from common import DATA, LABEL, ROOT, RUNS, load_split, parse_list
from scipy.stats import wilcoxon

from autotab.metrics import get_metric

SUMMARY = ROOT / "results" / "summary"


@cache
def y_test(dataset: str, seed: int) -> tuple[np.ndarray, str, str]:
    split = load_split(dataset, seed)
    y = split.test[LABEL]
    if split.problem_type == "regression":
        return y.to_numpy(dtype=float), split.problem_type, split.metric
    index = {c: i for i, c in enumerate(split.classes)}
    return y.astype(str).map(index).to_numpy(dtype=int), split.problem_type, split.metric


@cache
def dataset_group(dataset: str) -> str:
    """'dev' = the 20 datasets the engine was tuned on, 'holdout' = added later, never used for tuning."""
    meta = json.loads((DATA / dataset / "meta.json").read_text(encoding="utf-8"))
    return str(meta.get("group", "dev"))


def to_error(metric: str, value: float) -> float:
    return 1.0 - value if metric == "roc_auc" else value


def collect(systems: list[str] | None) -> pd.DataFrame:
    rows = []
    for sys_dir in sorted(RUNS.iterdir()) if RUNS.exists() else []:
        if systems and sys_dir.name not in systems:
            continue
        for info_path in sys_dir.glob("*/seed*/info.json"):
            info = json.loads(info_path.read_text(encoding="utf-8"))
            y, problem, metric = y_test(info["dataset"], int(info["seed"]))
            row = {
                "system": sys_dir.name,
                "dataset": info["dataset"],
                "seed": int(info["seed"]),
                "problem": problem,
                "metric": metric,
                "status": info["status"],
                "fit_s": info.get("fit_s"),
                "time_limit": info.get("time_limit"),
                "val_score": info.get("val_score"),
                "error": np.nan,
            }
            if info["status"] == "ok":
                pred = np.load(info_path.parent / "pred.npy")
                m = get_metric(metric, problem)
                row["error"] = to_error(metric, m.display(m.score(y, pred)))
            rows.append(row)
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    worst = df.groupby(["dataset", "seed"])["error"].transform("max")
    df["failed"] = df["error"].isna()
    df["error"] = df["error"].fillna(worst)
    return df


def complete_tasks(df: pd.DataFrame) -> pd.DataFrame:
    """Keep only (dataset, seed) tasks that every system has run, so comparisons are paired."""
    n_sys = df["system"].nunique()
    counts = df.groupby(["dataset", "seed"])["system"].nunique()
    keep = counts[counts == n_sys].index
    return df.set_index(["dataset", "seed"]).loc[keep].reset_index()


def summarize(df: pd.DataFrame, reference: str) -> str:
    lines: list[str] = []
    systems = sorted(df["system"].unique(), key=lambda s: (s != reference, s))
    per_ds = df.groupby(["dataset", "system"])["error"].mean().unstack("system")[systems]
    meta = df.groupby("dataset")[["problem", "metric"]].first()

    df = df.copy()
    df["rank"] = df.groupby(["dataset", "seed"])["error"].rank(method="average")
    overall = pd.DataFrame(
        {
            "mean_rank": df.groupby("system")["rank"].mean(),
            "failures": df.groupby("system")["failed"].sum(),
            "median_fit_s": df.groupby("system")["fit_s"].median(),
            "max_fit_s": df.groupby("system")["fit_s"].max(),
        }
    ).loc[systems]
    n_tasks = df.groupby(["dataset", "seed"]).ngroups
    lines.append(f"Tasks: {per_ds.shape[0]} datasets, {n_tasks} dataset×seed runs per system\n")
    lines.append("## Overall (rank 1 = best)\n")
    lines.append(overall.round(2).to_markdown())

    lines.append(f"\n## {reference} vs each system (per-dataset mean error over seeds)\n")
    rows = []
    for other in systems:
        if other == reference:
            continue
        a, b = per_ds[reference], per_ds[other]
        ratios = np.maximum(a, 1e-12) / np.maximum(b, 1e-12)
        ratio = np.exp(np.mean(np.log(ratios)))
        try:
            p = wilcoxon(a, b).pvalue if (a != b).any() else 1.0
            p_ratio = wilcoxon(np.log(ratios)).pvalue if (a != b).any() else 1.0  # unit-free across metrics
        except ValueError:
            p = p_ratio = float("nan")
        rows.append(
            {
                "vs": other,
                "wins": int((a < b).sum()),
                "ties": int((a == b).sum()),
                "losses": int((a > b).sum()),
                "error_ratio_geomean": round(float(ratio), 4),
                "error_ratio_median": round(float(np.median(ratios)), 4),
                "wilcoxon_p": round(float(p), 4),
                "wilcoxon_p_log_ratio": round(float(p_ratio), 4),
            }
        )
    lines.append(pd.DataFrame(rows).to_markdown(index=False))
    lines.append("\nerror_ratio_geomean < 1 means the reference has lower error on average.\n")

    lines.append("## Per dataset (mean error over seeds; 1-AUC / log_loss / RMSE)\n")
    table = pd.concat([meta, per_ds], axis=1).sort_values(["problem", "dataset"])
    best = per_ds.idxmin(axis=1)
    table["best"] = best
    lines.append(table.to_markdown(floatfmt=".4f"))
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--systems", default=None)
    parser.add_argument("--reference", default="autotab")
    parser.add_argument("--name", default="comparison")
    parser.add_argument("--group", default="all", choices=["all", "dev", "holdout"])
    parser.add_argument("--exclude", default=None, help="comma list of datasets to leave out")
    args = parser.parse_args()
    df = collect(parse_list(args.systems))
    if args.group != "all" and not df.empty:
        df = df[df["dataset"].map(dataset_group) == args.group]
    if args.exclude and not df.empty:
        df = df[~df["dataset"].isin(parse_list(args.exclude) or [])]
    if df.empty:
        raise SystemExit("no runs found")
    df = complete_tasks(df)
    SUMMARY.mkdir(parents=True, exist_ok=True)
    df.to_csv(SUMMARY / f"{args.name}.csv", index=False)
    text = f"# Benchmark summary: {args.name}\n\n" + summarize(df, args.reference)
    (SUMMARY / f"{args.name}.md").write_text(text, encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
