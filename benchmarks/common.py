"""Shared by every benchmark runner. Only numpy/pandas so it works in each system's venv.

Layout (all under benchmarks/):
  data/{dataset}/seed{s}/train.csv, test.csv      written once by prepare.py
  data/{dataset}/meta.json                        problem type, metric, classes, categorical columns
  results/runs/{system}/{dataset}/seed{s}/pred.npy + info.json
Runs that already have info.json are skipped, so a long benchmark can be resumed.
"""

from __future__ import annotations

import json
import os
import sys
import time
import traceback
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
DATA = ROOT / "data"
RUNS = ROOT / "results" / "runs"
LABEL = "target"


@dataclass
class Split:
    dataset: str
    seed: int
    train: pd.DataFrame
    test: pd.DataFrame
    meta: dict[str, Any]

    @property
    def problem_type(self) -> str:
        return str(self.meta["problem_type"])

    @property
    def metric(self) -> str:
        return str(self.meta["metric"])

    @property
    def classes(self) -> list[str]:
        return list(self.meta["classes"])


def _read(path: Path, meta: dict[str, Any]) -> pd.DataFrame:
    # Only empty cells are missing: pandas' default NA tokens would turn real labels/categories
    # such as "None" (analcatdata-dmft classes, house-prices MasVnrType) into NaN.
    df = pd.read_csv(
        path,
        dtype={c: str for c in meta["categorical"]} | {LABEL: str},
        keep_default_na=False,
        na_values=[""],
    )
    for col in meta["categorical"]:
        df[col] = df[col].astype("category")
    if meta["problem_type"] == "regression":
        df[LABEL] = df[LABEL].astype(float)
    return df


def datasets_available() -> list[str]:
    return sorted(p.name for p in DATA.iterdir() if (p / "meta.json").exists()) if DATA.exists() else []


def load_split(dataset: str, seed: int) -> Split:
    meta = json.loads((DATA / dataset / "meta.json").read_text(encoding="utf-8"))
    base = DATA / dataset / f"seed{seed}"
    return Split(dataset, seed, _read(base / "train.csv", meta), _read(base / "test.csv", meta), meta)


def iter_splits(datasets: list[str] | None, seeds: list[int]) -> Iterator[tuple[str, int]]:
    for name in datasets or datasets_available():
        for seed in seeds:
            yield name, seed


def run_dir(system: str, dataset: str, seed: int) -> Path:
    return RUNS / system / dataset / f"seed{seed}"


def align_proba(proba: pd.DataFrame, classes: list[str]) -> np.ndarray:
    """Reorder a probability frame (columns = class labels) to the benchmark's class order."""
    by_str = {str(c): proba[c].to_numpy(dtype=float) for c in proba.columns}
    return np.column_stack([by_str.get(c, np.zeros(len(proba))) for c in classes])


def keep_awake() -> None:
    """Stop Windows from sleeping while this process runs (one run was lost to a 10-minute sleep).

    Process-scoped: the request ends with the process; system power settings are untouched.
    """
    if sys.platform == "win32":
        import ctypes

        es_continuous, es_system_required = 0x80000000, 0x00000001
        ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | es_system_required)


def _system_busy_seconds() -> float:
    """CPU-seconds the whole machine has been busy, summed over cores (Windows only, else NaN)."""
    if sys.platform != "win32":
        return float("nan")
    import ctypes
    from ctypes import wintypes

    idle, kernel, user = wintypes.FILETIME(), wintypes.FILETIME(), wintypes.FILETIME()
    ctypes.windll.kernel32.GetSystemTimes(ctypes.byref(idle), ctypes.byref(kernel), ctypes.byref(user))

    def secs(ft: wintypes.FILETIME) -> float:
        return ((ft.dwHighDateTime << 32) | ft.dwLowDateTime) / 1e7

    return secs(kernel) + secs(user) - secs(idle)  # kernel time includes idle time


def _own_cpu_seconds() -> Callable[[], float]:
    """Return a clock of CPU-seconds used by this process and its children, including exited ones.

    On Windows the process joins a job object, which its child processes inherit; AutoGluon and
    FLAML may train in child processes, which time.process_time() would miss.
    """
    if sys.platform != "win32":
        return time.process_time
    import ctypes
    from ctypes import wintypes

    class Accounting(ctypes.Structure):  # JOBOBJECT_BASIC_ACCOUNTING_INFORMATION
        _fields_ = [
            ("user", ctypes.c_int64),
            ("kernel", ctypes.c_int64),
            ("period_user", ctypes.c_int64),
            ("period_kernel", ctypes.c_int64),
            ("page_faults", wintypes.DWORD),
            ("processes", wintypes.DWORD),
            ("active", wintypes.DWORD),
            ("terminated", wintypes.DWORD),
        ]

    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateJobObjectW.restype = wintypes.HANDLE
    k32.CreateJobObjectW.argtypes = [ctypes.c_void_p, wintypes.LPCWSTR]
    k32.GetCurrentProcess.restype = wintypes.HANDLE
    k32.AssignProcessToJobObject.argtypes = [wintypes.HANDLE, wintypes.HANDLE]
    k32.QueryInformationJobObject.argtypes = [
        wintypes.HANDLE,
        ctypes.c_int,
        ctypes.c_void_p,
        wintypes.DWORD,
        ctypes.c_void_p,
    ]
    job = k32.CreateJobObjectW(None, None)
    if not job or not k32.AssignProcessToJobObject(job, k32.GetCurrentProcess()):
        raise ctypes.WinError(ctypes.get_last_error())

    def clock() -> float:
        info = Accounting()
        if not k32.QueryInformationJobObject(job, 1, ctypes.byref(info), ctypes.sizeof(info), None):
            raise ctypes.WinError(ctypes.get_last_error())
        return (info.user + info.kernel) / 1e7

    return clock


def run_all(
    system: str,
    fit_predict: Callable[[Split, float], tuple[np.ndarray, dict[str, Any]]],
    datasets: list[str] | None,
    seeds: list[int],
    time_limit: float,
) -> None:
    """fit_predict returns (test predictions, extra info). Classification preds are (n, n_classes)."""
    keep_awake()
    own_cpu = _own_cpu_seconds()
    for name, seed in iter_splits(datasets, seeds):
        out = run_dir(system, name, seed)
        if (out / "info.json").exists():
            continue
        split = load_split(name, seed)
        out.mkdir(parents=True, exist_ok=True)
        start, busy0, own0 = time.monotonic(), _system_busy_seconds(), own_cpu()
        info: dict[str, Any] = {"system": system, "dataset": name, "seed": seed, "time_limit": time_limit}
        try:
            pred, extra = fit_predict(split, time_limit)
            info.update(extra)
            np.save(out / "pred.npy", pred)
            info["status"] = "ok"
        except Exception as e:  # one failing run must not stop the benchmark
            info["status"] = "failed"
            info["error"] = f"{type(e).__name__}: {e}"
            info["traceback"] = traceback.format_exc()[-2000:]
        info["wall_s"] = round(time.monotonic() - start, 2)
        # Share of the machine's CPU used by OTHER processes during this run: a laptop shared with
        # other work slowed one overnight session ~1.4x, invisible in the scores alone.
        foreign = _system_busy_seconds() - busy0 - (own_cpu() - own0)
        info["foreign_cpu"] = round(max(foreign, 0.0) / (info["wall_s"] * (os.cpu_count() or 1)), 3)
        info.setdefault("fit_s", info["wall_s"])
        (out / "info.json").write_text(json.dumps(info, default=str, indent=1), encoding="utf-8")
        print(f"[{system}] {name} seed{seed} {info['status']} fit={info['fit_s']:.1f}s", flush=True)


def parse_list(value: str | None, cast: Callable[[str], Any] = str) -> list[Any] | None:
    return None if not value else [cast(v) for v in value.split(",") if v]
