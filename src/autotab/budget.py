from __future__ import annotations

import time


class TimeLimitExceeded(Exception):
    pass


class TimeBudget:
    """Wall-clock budget shared by every stage of a fit."""

    def __init__(self, limit_seconds: float | None):
        self.limit = limit_seconds
        self.start = time.monotonic()

    @property
    def deadline(self) -> float | None:
        return None if self.limit is None else self.start + self.limit

    def elapsed(self) -> float:
        return time.monotonic() - self.start

    def remaining(self) -> float:
        if self.limit is None:
            return float("inf")
        return self.limit - self.elapsed()

    def check(self, needed: float = 0.0) -> None:
        if self.remaining() < needed:
            raise TimeLimitExceeded(f"needs {needed:.1f}s, {self.remaining():.1f}s left")


def seconds_left(deadline: float | None) -> float:
    return float("inf") if deadline is None else deadline - time.monotonic()
