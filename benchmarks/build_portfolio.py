"""Build learned portfolios from the zoo matrix (project venv).

python benchmarks/build_portfolio.py [--size 15]

Writes results/portfolios/{dataset}.json, each built WITHOUT that dataset
(leave-one-dataset-out), for run_autotab.py --system autotab_meta, and
results/portfolios/_all.json built from every dataset (the shippable portfolio).
"""

from __future__ import annotations

import argparse
import json

import pandas as pd
from common import ROOT
from zoo import ZOO

from autotab.portfolio import build_greedy_portfolio

PORTFOLIOS = ROOT / "results" / "portfolios"


def load_matrix() -> tuple[pd.DataFrame, dict[str, dict]]:
    rows = [json.loads(line) for line in (ZOO / "zoo.jsonl").read_text(encoding="utf-8").splitlines()]
    df = pd.DataFrame(rows)
    ok = df[df["status"] == "ok"]
    matrix = ok.pivot_table(index="dataset", columns="config", values="score", aggfunc="first")
    matrix = matrix.reindex(columns=sorted(df["config"].unique()))  # never-ok configs stay as all-NaN
    candidates = json.loads((ZOO / "candidates.json").read_text(encoding="utf-8"))
    return matrix, {c["name"]: c for c in candidates}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--size", type=int, default=15)
    args = parser.parse_args()
    matrix, configs = load_matrix()
    PORTFOLIOS.mkdir(parents=True, exist_ok=True)
    for dataset in [*matrix.index, "_all"]:
        train = matrix if dataset == "_all" else matrix.drop(index=dataset)
        names = build_greedy_portfolio(train, args.size)
        (PORTFOLIOS / f"{dataset}.json").write_text(json.dumps([configs[n] for n in names], indent=1), encoding="utf-8")
        if dataset == "_all":
            print("portfolio from all datasets:", names)

    ranks = matrix.rank(axis=1, ascending=False).mean().sort_values()
    print("\nmean rank of each config over datasets (top 20):")
    print(ranks.head(20).round(1).to_string())
    coverage = matrix.notna().to_numpy().mean()
    print(f"\nmatrix: {matrix.shape[0]} datasets x {matrix.shape[1]} configs, ok cells {coverage:.0%}")


if __name__ == "__main__":
    main()
