"""
PROTEA Phase 1 — Validation-Only Probability Calibration (Temperature & Platt Scaling)
Never fits calibration parameters on held-out test sets.
"""

from __future__ import annotations

from typing import Sequence, Tuple

import numpy as np
from scipy.optimize import minimize_scalar
from sklearn.linear_model import LogisticRegression


def probs_to_logits(probs: Sequence[float]) -> np.ndarray:
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    return np.log(p / (1.0 - p))


def fit_temperature_scaling(val_logits: Sequence[float], val_labels: Sequence[int]) -> float:
    """Finds optimal scalar temperature T* > 0 minimizing validation NLL."""
    z = np.asarray(val_logits, dtype=float)
    y = np.asarray(val_labels, dtype=float)
    if len(np.unique(y)) < 2:
        return 1.0

    def nll(temp: float) -> float:
        t = max(0.05, temp)
        p = 1.0 / (1.0 + np.exp(-np.clip(z / t, -40.0, 40.0)))
        p = np.clip(p, 1e-7, 1.0 - 1e-7)
        return float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))

    res = minimize_scalar(nll, bounds=(0.1, 10.0), method="bounded")
    return float(res.x)


def apply_temperature_scaling(logits: Sequence[float], temperature: float) -> np.ndarray:
    z = np.asarray(logits, dtype=float) / max(0.05, float(temperature))
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


def fit_platt_scaling(val_scores: Sequence[float], val_labels: Sequence[int]) -> LogisticRegression:
    x = np.asarray(val_scores, dtype=float).reshape(-1, 1)
    y = np.asarray(val_labels, dtype=int)
    lr = LogisticRegression(C=1.0, solver="lbfgs")
    lr.fit(x, y)
    return lr
