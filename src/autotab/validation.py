"""Validation splits.

Out-of-fold (OOF) predictions are tracked together with `mask`, the rows that
received a validation prediction. k-fold covers every row; holdout covers only
the held-out rows. A time-ordered splitter can reuse the same contract later.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
from sklearn.model_selection import GroupKFold, KFold, StratifiedKFold, train_test_split

HOLDOUT_MIN_ROWS = 100_000
DEFAULT_FOLDS = 5
SMALL_DATA_FOLDS = 8
SMALL_DATA_ROWS = 2_000


@dataclass
class Splits:
    folds: list[tuple[np.ndarray, np.ndarray]]
    mask: np.ndarray
    strategy: str

    @property
    def n_folds(self) -> int:
        return len(self.folds)


def make_splits(
    y: np.ndarray,
    is_classification: bool,
    num_folds: int | None = None,
    groups: np.ndarray | None = None,
    holdout_frac: float | None = None,
    seed: int = 0,
) -> Splits:
    n = len(y)
    index = np.arange(n)

    if holdout_frac is None and num_folds is None and groups is None and n > HOLDOUT_MIN_ROWS:
        holdout_frac = 0.1
    if holdout_frac is not None:
        stratify = y if is_classification and np.bincount(y).min() >= 2 else None
        tr, va = train_test_split(index, test_size=holdout_frac, random_state=seed, stratify=stratify)
        mask = np.zeros(n, dtype=bool)
        mask[va] = True
        return Splits([(np.sort(tr), np.sort(va))], mask, f"holdout({holdout_frac:g})")

    k = num_folds or (SMALL_DATA_FOLDS if n < SMALL_DATA_ROWS else DEFAULT_FOLDS)
    if k < 2:
        raise ValueError("num_folds must be >= 2")

    if groups is not None:
        n_groups = len(np.unique(groups))
        if n_groups < 2:
            raise ValueError("groups must contain at least 2 distinct values")
        k = min(k, n_groups)
        folds = list(GroupKFold(n_splits=k).split(index, y, groups))
        strategy = f"group-kfold({k})"
    elif is_classification:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", UserWarning)
            folds = list(StratifiedKFold(n_splits=k, shuffle=True, random_state=seed).split(index, y))
        strategy = f"stratified-kfold({k})"
    else:
        folds = list(KFold(n_splits=k, shuffle=True, random_state=seed).split(index))
        strategy = f"kfold({k})"
    return Splits(folds, np.ones(n, dtype=bool), strategy)
