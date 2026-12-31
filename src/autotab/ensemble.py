"""Caruana et al. (2004) greedy ensemble selection with replacement.

Returns the weights of the best iteration seen (the original definition), not the
last one; this matters because later iterations can overfit the OOF predictions.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize_scalar

from autotab.budget import seconds_left
from autotab.metrics import Metric


@dataclass
class EnsembleResult:
    weights: dict[str, float]
    score: float
    trajectory: list[float]


def caruana_selection(
    preds: dict[str, np.ndarray],
    y: np.ndarray,
    metric: Metric,
    mask: np.ndarray | None = None,
    n_iter: int = 50,
    deadline: float | None = None,
) -> EnsembleResult:
    """Stops early at `deadline` (time.monotonic) and keeps the best iteration so far."""
    if not preds:
        raise ValueError("No predictions to ensemble")
    names = list(preds)
    mask = np.ones(len(y), dtype=bool) if mask is None else mask
    P = [preds[n][mask] for n in names]
    y_m = y[mask]

    running = np.zeros_like(P[0], dtype=float)
    counts = np.zeros(len(names), dtype=int)
    best_score, best_counts = -np.inf, counts.copy()
    trajectory: list[float] = []
    for it in range(1, n_iter + 1):
        scores = [metric.score(y_m, (running + p) / it) for p in P]
        j = int(np.argmax(scores))
        running += P[j]
        counts[j] += 1
        trajectory.append(scores[j])
        if scores[j] > best_score:
            best_score, best_counts = scores[j], counts.copy()
        if seconds_left(deadline) <= 0:
            break
    total = best_counts.sum()
    weights = {n: c / total for n, c in zip(names, best_counts, strict=True) if c > 0}
    return EnsembleResult(weights, float(best_score), trajectory)


def apply_temperature(proba: np.ndarray, temperature: float) -> np.ndarray:
    """Sharpen (temperature < 1) or soften (> 1) class probabilities; the predicted class is unchanged."""
    logits = np.log(np.clip(proba, 1e-15, 1.0)) / temperature
    scaled = np.exp(logits - logits.max(axis=1, keepdims=True))
    return scaled / scaled.sum(axis=1, keepdims=True)


def fit_temperature(proba: np.ndarray, y: np.ndarray, metric: Metric) -> float:
    """Temperature with the best out-of-fold score (averaging models leaves probabilities underconfident)."""

    def loss(log_t: float) -> float:
        return -metric.score(y, apply_temperature(proba, float(np.exp(log_t))))

    result = minimize_scalar(loss, bounds=(np.log(0.3), np.log(3.0)), method="bounded")
    return float(np.exp(result.x)) if result.fun < loss(0.0) else 1.0


def weighted_prediction(preds: dict[str, np.ndarray], weights: dict[str, float]) -> np.ndarray:
    return sum(w * preds[n] for n, w in weights.items())  # type: ignore[return-value]
