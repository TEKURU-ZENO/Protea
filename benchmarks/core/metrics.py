"""
PROTEA Phase 1 — Classification, Regression, Calibration & Precision@K Metrics
"""

from __future__ import annotations

from typing import Dict, Sequence, Tuple

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    log_loss,
    matthews_corrcoef,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)
from scipy.stats import pearsonr, spearmanr


def expected_calibration_error(y_true: Sequence[int], y_prob: Sequence[float], n_bins: int = 10) -> float:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(yt)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (yp >= bins[i]) & (yp < bins[i + 1] if i < n_bins - 1 else yp <= bins[i + 1])
        if np.any(mask):
            acc = float(np.mean(yt[mask]))
            conf = float(np.mean(yp[mask]))
            ece += (float(np.sum(mask)) / n) * abs(acc - conf)
    return float(ece)


def calibration_slope_intercept(y_true: Sequence[int], y_prob: Sequence[float]) -> Tuple[float, float]:
    """Fits logit calibration curve logit(y) ~ a + b * logit(p)."""
    yt = np.asarray(y_true, dtype=float)
    p = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    logits = np.log(p / (1.0 - p))
    if np.std(logits) < 1e-8 or len(np.unique(yt)) < 2:
        return 1.0, 0.0
    from sklearn.linear_model import LogisticRegression

    lr = LogisticRegression(C=1e6, solver="lbfgs")
    lr.fit(logits.reshape(-1, 1), yt)
    return float(lr.coef_[0][0]), float(lr.intercept_[0])


def compute_classification_metrics(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    k_frac: float = 0.10,
) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=int)
    yp = np.clip(np.asarray(y_prob, dtype=float), 1e-6, 1.0 - 1e-6)
    pred_bin = (yp >= 0.5).astype(int)

    has_both = len(np.unique(yt)) >= 2
    auroc = float(roc_auc_score(yt, yp)) if has_both else 0.5
    auprc = float(average_precision_score(yt, yp)) if has_both else float(np.mean(yt))
    brier = float(brier_score_loss(yt, yp))
    ll = float(log_loss(yt, yp, labels=[0, 1]))
    f1 = float(f1_score(yt, pred_bin, zero_division=0))
    mcc = float(matthews_corrcoef(yt, pred_bin)) if has_both else 0.0
    ece = expected_calibration_error(yt, yp)
    slope, intercept = calibration_slope_intercept(yt, yp)

    k = max(1, int(round(len(yt) * k_frac)))
    top_idx = np.argsort(yp)[::-1][:k]
    prec_k = float(np.mean(yt[top_idx])) if len(top_idx) > 0 else 0.0
    rec_k = float(np.sum(yt[top_idx]) / max(1, int(np.sum(yt))))

    return {
        "auroc": round(auroc, 4),
        "auprc": round(auprc, 4),
        "mcc": round(mcc, 4),
        "f1": round(f1, 4),
        "precision_at_10pct": round(prec_k, 4),
        "recall_at_10pct": round(rec_k, 4),
        "brier_score": round(brier, 4),
        "log_loss": round(ll, 4),
        "ece": round(ece, 4),
        "calibration_slope": round(slope, 4),
        "calibration_intercept": round(intercept, 4),
    }


def compute_regression_metrics(y_true: Sequence[float], y_pred: Sequence[float]) -> Dict[str, float]:
    yt = np.asarray(y_true, dtype=float)
    yp = np.asarray(y_pred, dtype=float)
    mae = float(mean_absolute_error(yt, yp))
    rmse = float(np.sqrt(np.mean((yt - yp) ** 2)))
    pr = float(pearsonr(yt, yp).statistic) if np.std(yt) > 1e-8 and np.std(yp) > 1e-8 else 0.0
    sr = float(spearmanr(yt, yp).statistic) if np.std(yt) > 1e-8 and np.std(yp) > 1e-8 else 0.0
    r2 = float(r2_score(yt, yp)) if len(yt) >= 2 and np.std(yt) > 1e-8 else 0.0
    return {
        "mae": round(mae, 4),
        "rmse": round(rmse, 4),
        "pearson_r": round(0.0 if np.isnan(pr) else pr, 4),
        "spearman_rho": round(0.0 if np.isnan(sr) else sr, 4),
        "r2": round(r2, 4),
    }
