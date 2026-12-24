"""Command line: autotab fit | predict | leaderboard."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from autotab.predictor import Predictor


def _read(path: str) -> pd.DataFrame:
    p = Path(path)
    if p.suffix.lower() == ".parquet":
        return pd.read_parquet(p)
    return pd.read_csv(p)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="autotab", description="Tabular AutoML")
    sub = parser.add_subparsers(dest="command", required=True)

    fit = sub.add_parser("fit", help="train a predictor")
    fit.add_argument("train", help="CSV or Parquet file")
    fit.add_argument("--label", required=True)
    fit.add_argument("--out", required=True, help="directory to save the predictor")
    fit.add_argument("--time-limit", type=float, default=300)
    fit.add_argument("--metric", default=None)
    fit.add_argument("--problem-type", default=None, choices=["binary", "multiclass", "regression"])
    fit.add_argument("--folds", type=int, default=None)
    fit.add_argument("--groups", default=None, help="column with group ids for GroupKFold")
    fit.add_argument("--no-hpo", action="store_true")
    fit.add_argument("--stacking", action="store_true")
    fit.add_argument("--refit-full", action="store_true")
    fit.add_argument("--seed", type=int, default=0)

    pred = sub.add_parser("predict", help="predict with a saved predictor")
    pred.add_argument("model_dir")
    pred.add_argument("data")
    pred.add_argument("--out", required=True, help="output CSV")
    pred.add_argument("--proba", action="store_true", help="write class probabilities")

    board = sub.add_parser("leaderboard", help="show model leaderboard")
    board.add_argument("model_dir")

    args = parser.parse_args(argv)

    if args.command == "fit":
        predictor = Predictor(args.label, args.problem_type, args.metric, path=args.out)
        predictor.fit(
            _read(args.train),
            time_limit=args.time_limit,
            num_folds=args.folds,
            groups=args.groups,
            hpo=not args.no_hpo,
            stacking=args.stacking,
            refit_full=args.refit_full,
            seed=args.seed,
        )
        print(predictor.leaderboard().to_string(index=False))
        print(f"Saved to {args.out}")
    elif args.command == "predict":
        predictor = Predictor.load(args.model_dir)
        data = _read(args.data)
        result = predictor.predict_proba(data) if args.proba else predictor.predict(data).to_frame()
        result.to_csv(args.out, index=False)
        print(f"Wrote {len(result)} rows to {args.out}")
    elif args.command == "leaderboard":
        print(Predictor.load(args.model_dir).leaderboard().to_string(index=False))
    return 0


if __name__ == "__main__":
    sys.exit(main())
