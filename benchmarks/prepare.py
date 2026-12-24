"""Download the benchmark suite from OpenML and write fixed train/test splits.

python benchmarks/prepare.py [--seeds 0,1,2] [--max-rows 20000]

Every system reads the same CSV files, so all comparisons use identical rows.
Datasets larger than --max-rows are subsampled once (random_state=0) before splitting.
"""

from __future__ import annotations

import argparse
import json
import warnings

import pandas as pd
from common import DATA, LABEL, parse_list
from sklearn.datasets import fetch_openml
from sklearn.model_selection import train_test_split

# name: OpenML data_id. Chosen from OpenML-CC18 / AMLB-style small-to-medium tasks:
# 8 binary, 6 multiclass, 6 regression, mixed numeric/categorical, 500 to 48k rows.
SUITE: dict[str, int] = {
    "credit-g": 31,
    "diabetes": 37,
    "phoneme": 1489,
    "blood-transfusion": 1464,
    "kc1": 1067,
    "qsar-biodeg": 1494,
    "churn": 40701,
    "adult": 1590,
    "vehicle": 54,
    "segment": 40984,
    "cmc": 23,
    "car": 40975,
    "satimage": 182,
    "splice": 46,
    "wine-quality": 287,
    "kin8nm": 189,
    "cpu_act": 197,
    "moneyball": 41021,
    "elevators": 216,
    "mercedes": 42570,
}

# Added after the engine was tuned on SUITE: used only for evaluation ("holdout" group),
# so results on them are free of the selection bias of the 20 development datasets.
HOLDOUT: dict[str, int] = {
    "jm1": 1053,
    "kc2": 1063,
    "pc1": 1068,
    "pc3": 1050,
    "pc4": 1049,
    "wilt": 40983,
    "climate-crashes": 40994,
    "cylinder-bands": 6332,
    "dresses-sales": 23381,
    "sick": 38,
    "nomao": 1486,
    "madelon": 1485,
    "ilpd": 1480,
    "credit-approval": 29,
    "bank-marketing": 1461,
    "electricity": 151,
    "wall-robot-navigation": 1497,
    "first-order-theorem": 1475,
    "steel-plates": 40982,
    "jungle-chess": 41027,
    "gesture-phase": 4538,
    "mice-protein": 40966,
    "semeion": 1501,
    "cnae-9": 1468,
    "mfeat-zernike": 22,
    "balance-scale": 11,
    "analcatdata-dmft": 469,
    "eucalyptus": 188,
    "houses": 537,
    "space-ga": 507,
    "brazilian-houses": 42688,
    "house-prices": 42563,
    "cpu-small": 562,
    "2dplanes": 215,
    "diamonds": 42225,
    "online-news": 42724,
    "colleges": 42727,
    "us-crime": 42730,
    "abalone": 42726,
    "house-sales": 42731,
}
ALL = SUITE | HOLDOUT


def fetch(data_id: int) -> pd.DataFrame:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        try:
            d = fetch_openml(data_id=data_id, as_frame=True, parser="auto")
        except TypeError:  # sklearn's pandas ARFF parser fails on some datasets under pandas 3
            d = fetch_openml(data_id=data_id, as_frame=True, parser="liac-arff")
    df = d.frame.copy()
    target = d.target.name
    df = df.rename(columns={target: LABEL})
    return df[df[LABEL].notna()].reset_index(drop=True)


def describe(df: pd.DataFrame) -> dict:
    y = df[LABEL]
    if pd.api.types.is_numeric_dtype(y) and not isinstance(y.dtype, pd.CategoricalDtype):
        problem, metric, classes = "regression", "rmse", []
    else:
        classes = sorted(y.astype(str).unique().tolist())
        problem = "binary" if len(classes) == 2 else "multiclass"
        metric = "roc_auc" if problem == "binary" else "log_loss"
    X = df.drop(columns=[LABEL])
    categorical = [c for c in X.columns if not pd.api.types.is_numeric_dtype(X[c]) or X[c].dtype == bool]
    return {"problem_type": problem, "metric": metric, "classes": classes, "categorical": categorical}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", default="0,1,2")
    parser.add_argument("--max-rows", type=int, default=20_000)
    parser.add_argument("--datasets", default=None, help="comma list; default = SUITE + HOLDOUT")
    args = parser.parse_args()
    seeds = parse_list(args.seeds, int) or [0]

    for name in parse_list(args.datasets) or list(ALL):
        if (DATA / name / "meta.json").exists():
            print(f"{name}: already prepared")
            continue
        df = fetch(ALL[name])
        original_rows = len(df)
        if len(df) > args.max_rows:
            df = df.sample(args.max_rows, random_state=0).reset_index(drop=True)
        meta = describe(df) | {"openml_id": ALL[name], "rows": len(df), "original_rows": original_rows}
        meta["group"] = "holdout" if name in HOLDOUT else "dev"
        meta["features"] = df.shape[1] - 1
        for seed in seeds:
            stratify = df[LABEL].astype(str) if meta["problem_type"] != "regression" else None
            train, test = train_test_split(df, test_size=0.25, random_state=seed, stratify=stratify)
            out = DATA / name / f"seed{seed}"
            out.mkdir(parents=True, exist_ok=True)
            train.to_csv(out / "train.csv", index=False)
            test.to_csv(out / "test.csv", index=False)
        (DATA / name / "meta.json").write_text(json.dumps(meta, indent=1), encoding="utf-8")
        print(f"{name}: {meta['problem_type']} rows={len(df)} features={meta['features']} metric={meta['metric']}")


if __name__ == "__main__":
    main()
