"""Target-free feature preprocessing shared by all models.

Fitted once on the training features (never sees the label), so it does not leak
across folds. Model-specific steps (scaling, one-hot) happen inside each model.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

MAX_CATEGORIES = 1000
DATETIME_PARTS = ("year", "month", "day", "dayofweek", "hour")


@dataclass
class FeaturePreprocessor:
    numeric: list[str] = field(default_factory=list)
    categorical: dict[str, list] = field(default_factory=dict)
    datetime: dict[str, list[str]] = field(default_factory=dict)
    dropped: dict[str, str] = field(default_factory=dict)
    input_columns: list[str] = field(default_factory=list)

    def fit(self, X: pd.DataFrame) -> FeaturePreprocessor:
        self.input_columns = list(X.columns)
        n = len(X)
        for col in X.columns:
            s = X[col]
            non_null = s.dropna()
            if non_null.nunique() <= 1:
                self.dropped[col] = "constant"
            elif pd.api.types.is_bool_dtype(s) or pd.api.types.is_numeric_dtype(s):
                self.numeric.append(col)
            elif pd.api.types.is_datetime64_any_dtype(s) or _looks_like_datetime(non_null):
                parts = _datetime_parts(pd.to_datetime(s, errors="coerce", format="mixed"))
                self.datetime[col] = [p for p in DATETIME_PARTS if parts[p].nunique(dropna=True) > 1]
            elif non_null.nunique() == n and n >= 50:
                self.dropped[col] = "id-like (unique per row)"
            else:
                counts = non_null.astype(str).value_counts()
                self.categorical[col] = counts.index[:MAX_CATEGORIES].tolist()
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        missing = [c for c in self.input_columns if c not in X.columns and c not in self.dropped]
        if missing:
            raise ValueError(f"Input is missing columns seen during fit: {missing}")
        out: dict[str, pd.Series] = {}
        for col in self.numeric:
            out[col] = pd.to_numeric(X[col], errors="coerce").astype(float)
        for col, parts in self.datetime.items():
            dt_parts = _datetime_parts(pd.to_datetime(X[col], errors="coerce", format="mixed"))
            for p in parts:
                out[f"{col}.{p}"] = dt_parts[p].astype(float)
        for col, cats in self.categorical.items():
            values = X[col].astype(str)
            values = values.where(X[col].notna() & values.isin(cats), None)
            out[col] = pd.Series(pd.Categorical(values, categories=cats), index=X.index)
        return pd.DataFrame(out, index=X.index)

    @property
    def categorical_columns(self) -> list[str]:
        return list(self.categorical)

    def summary(self) -> pd.DataFrame:
        rows = [(c, "numeric") for c in self.numeric]
        rows += [(c, f"datetime -> {', '.join(p)}") for c, p in self.datetime.items()]
        rows += [(c, f"categorical ({len(v)} levels)") for c, v in self.categorical.items()]
        rows += [(c, f"dropped: {r}") for c, r in self.dropped.items()]
        return pd.DataFrame(rows, columns=["column", "treatment"])


def _looks_like_datetime(s: pd.Series) -> bool:
    if len(s) == 0 or pd.api.types.is_numeric_dtype(s):
        return False
    sample = s.astype(str).head(200)
    if sample.str.fullmatch(r"[-+]?\d+(\.\d+)?").mean() > 0.5:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return bool(parsed.notna().mean() >= 0.9)


def _datetime_parts(dt: pd.Series) -> dict[str, pd.Series]:
    if getattr(dt.dt, "tz", None) is not None:
        dt = dt.dt.tz_convert(None)
    return {
        "year": dt.dt.year,
        "month": dt.dt.month,
        "day": dt.dt.day,
        "dayofweek": dt.dt.day_of_week,
        "hour": dt.dt.hour,
    }


def category_codes(X: pd.DataFrame) -> pd.DataFrame:
    """Numeric view of a transformed frame: categories become integer codes, NaN stays NaN."""
    out = X.copy()
    for col in out.columns:
        if isinstance(out[col].dtype, pd.CategoricalDtype):
            codes = out[col].cat.codes.astype(float)
            out[col] = codes.where(codes >= 0, np.nan)
    return out
