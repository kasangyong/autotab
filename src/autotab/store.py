"""Run history: one record per trained (or failed) model.

With an output directory, records are appended to trials.jsonl and OOF predictions
saved as .npy, which is the raw material for rebuilding a portfolio offline.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


@dataclass
class TrialRecord:
    name: str
    family: str
    params: dict[str, Any]
    level: int
    status: str
    score: float | None = None
    fit_time: float = 0.0
    pred_time_per_row: float = 0.0
    source: str = "portfolio"
    error: str | None = None


@dataclass
class RunHistory:
    path: Path | None = None
    records: list[TrialRecord] = field(default_factory=list)

    def add(self, record: TrialRecord, oof: np.ndarray | None = None) -> None:
        self.records.append(record)
        if self.path is None:
            return
        self.path.mkdir(parents=True, exist_ok=True)
        with open(self.path / "trials.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps(asdict(record), default=str) + "\n")
        if oof is not None:
            (self.path / "oof").mkdir(exist_ok=True)
            np.save(self.path / "oof" / f"{record.name}.npy", oof)

    def to_frame(self) -> pd.DataFrame:
        return pd.DataFrame([asdict(r) for r in self.records])
