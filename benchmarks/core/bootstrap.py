"""
PROTEA Phase 1 — Stratified Bootstrap Resampling Confidence Intervals (95% CI)
"""

from __future__ import annotations

from typing import Dict, Sequence

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def bootstrap_binary_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    n_resamples: int = 300,
    seed: int = 42,
) -> Dict[str, Dict[str, float]]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.asarray(y_prob, dtype=float)
    rng = np.random.default_rng(seed)

    pos_idx = np.where(yt == 1)[0]
    neg_idx = np.where(yt == 0)[0]
    if len(pos_idx) < 2 or len(neg_idx) < 2:
        return {
            "auroc": {"low": 0.5, "high": 0.5},
            "auprc": {"low": float(np.mean(yt)), "high": float(np.mean(yt))},
        }

    aurocs, auprcs = [], []
    for _ in range(n_resamples):
        p_samp = rng.choice(pos_idx, size=len(pos_idx), replace=True)
        n_samp = rng.choice(neg_idx, size=len(neg_idx), replace=True)
        idx = np.concatenate([p_samp, n_samp])
        aurocs.append(float(roc_auc_score(yt[idx], yp[idx])))
        auprcs.append(float(average_precision_score(yt[idx], yp[idx])))

    return {
        "auroc": {
            "low": round(float(np.percentile(aurocs, 2.5)), 4),
            "high": round(float(np.percentile(aurocs, 97.5)), 4),
        },
        "auprc": {
            "low": round(float(np.percentile(auprcs, 2.5)), 4),
            "high": round(float(np.percentile(auprcs, 97.5)), 4),
        },
    }
