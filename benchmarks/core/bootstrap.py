"""
PROTEA Phase 1 / WP-32 — Stratified, Multiplicity-Preserving Cluster Bootstrap & Multiple-Comparison Adjustments.

Statistical Estimand & Methodology:
  - `bootstrap_binary_ci`: Stratified pair-level bootstrap preserving exact positive/negative class counts.
  - `cluster_block_bootstrap_ci`: Finite-population multiway cluster (protein or orthogroup) bootstrap.
    Clusters are sampled with replacement (`counts[c] ~ Multinomial(B, 1/B)`).
    For single-cluster rows (`blocks_b is None`), each row weight equals `counts[a]`.
    For dyadic/pairwise PPI rows `(a, b)`, exact cluster multiplicity is preserved via
    `w_i = float(counts[a] * counts[b])` (Cameron-Gelbach-Miller multiway dyadic weighting),
    evaluating weighted AUROC, weighted AUPRC, weighted Brier score, and weighted ECE on `w_i > 0`.
  - Limitation: Assumes distinct proteins or orthogroups form exchangeable cluster units;
    extremely sparse strata (<4 clusters) collapse to point estimates cleanly without fabricating variance.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def weighted_ece(y_true: np.ndarray, y_prob: np.ndarray, weights: np.ndarray, n_bins: int = 10) -> float:
    total_w = float(np.sum(weights))
    if total_w <= 0.0:
        return 0.0
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for b_idx in range(n_bins):
        lo, hi = bins[b_idx], bins[b_idx + 1]
        if b_idx == n_bins - 1:
            m = (y_prob >= lo) & (y_prob <= hi)
        else:
            m = (y_prob >= lo) & (y_prob < hi)
        w_bin = float(np.sum(weights[m]))
        if w_bin <= 0.0:
            continue
        acc = float(np.average(y_true[m], weights=weights[m]))
        conf = float(np.average(y_prob[m], weights=weights[m]))
        ece += (w_bin / total_w) * abs(acc - conf)
    return float(ece)


def _compute_weighted_metrics(yt: np.ndarray, yp: np.ndarray, w: np.ndarray) -> Tuple[float, float, float, float]:
    auroc = float(roc_auc_score(yt, yp, sample_weight=w))
    auprc = float(average_precision_score(yt, yp, sample_weight=w))
    brier = float(np.average((yp - yt) ** 2, weights=w))
    ece = weighted_ece(yt, yp, w)
    return auroc, auprc, brier, ece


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


def _map_clusters(
    blocks_a: Sequence[str], blocks_b: Optional[Sequence[str]]
) -> Tuple[np.ndarray, Optional[np.ndarray], int]:
    ba = list(blocks_a)
    bb = list(blocks_b) if blocks_b is not None else None
    unique_blocks = sorted(set(ba) | (set(bb) if bb is not None else set()))
    b2i = {b: idx for idx, b in enumerate(unique_blocks)}
    idx_a = np.array([b2i[a] for a in ba], dtype=np.int64)
    idx_b = np.array([b2i[b] for b in bb], dtype=np.int64) if bb is not None else None
    return idx_a, idx_b, len(unique_blocks)


def cluster_block_bootstrap_ci(
    y_true: Sequence[int],
    y_prob: Sequence[float],
    blocks_a: Sequence[str],
    blocks_b: Optional[Sequence[str]] = None,
    n_resamples: int = 300,
    seed: int = 42,
    cluster_level: str = "protein",
) -> Dict[str, Any]:
    """
    Multiplicity-preserving cluster bootstrap for single-entity or dyadic paired observations.
    Draws clusters with replacement and assigns `w_i = counts[a_i] * counts[b_i]` (or `counts[a_i]`).
    """
    yt = np.asarray(y_true, dtype=np.int64)
    yp = np.asarray(y_prob, dtype=np.float64)
    idx_a, idx_b, n_b = _map_clusters(blocks_a, blocks_b)

    if n_b < 4 or len(yt) < 10 or len(np.unique(yt)) < 2:
        w_one = np.ones(len(yt), dtype=np.float64)
        auc, ap, br, ec = (
            _compute_weighted_metrics(yt, yp, w_one)
            if len(np.unique(yt)) >= 2
            else (0.5, 0.5, 0.25, 0.0)
        )
        return {
            "estimand": f"{cluster_level}_dyadic_cluster_bootstrap_multiplicity_weighted",
            "auroc": {"low": round(auc, 4), "high": round(auc, 4)},
            "auprc": {"low": round(ap, 4), "high": round(ap, 4)},
            "brier": {"low": round(br, 4), "high": round(br, 4)},
            "ece": {"low": round(ec, 4), "high": round(ec, 4)},
            "n_unique_blocks": n_b,
            "multiplicity_preserved": True,
        }

    rng = np.random.default_rng(seed)
    aurocs, auprcs, briers, eces = [], [], [], []

    for _ in range(n_resamples):
        drawn = rng.integers(0, n_b, size=n_b)
        counts = np.bincount(drawn, minlength=n_b).astype(np.float64)
        w = counts[idx_a] * counts[idx_b] if idx_b is not None else counts[idx_a]
        mask = w > 0.0
        if int(np.sum(mask)) < 15:
            continue
        ys = yt[mask]
        if len(np.unique(ys)) < 2:
            continue
        ps = yp[mask]
        ws = w[mask]
        auc, ap, br, ec = _compute_weighted_metrics(ys, ps, ws)
        aurocs.append(auc)
        auprcs.append(ap)
        briers.append(br)
        eces.append(ec)

    if not aurocs:
        w_one = np.ones(len(yt), dtype=np.float64)
        auc, ap, br, ec = _compute_weighted_metrics(yt, yp, w_one)
        return {
            "estimand": f"{cluster_level}_dyadic_cluster_bootstrap_multiplicity_weighted",
            "auroc": {"low": round(auc, 4), "high": round(auc, 4)},
            "auprc": {"low": round(ap, 4), "high": round(ap, 4)},
            "brier": {"low": round(br, 4), "high": round(br, 4)},
            "ece": {"low": round(ec, 4), "high": round(ec, 4)},
            "n_unique_blocks": n_b,
            "multiplicity_preserved": True,
        }

    return {
        "estimand": f"{cluster_level}_dyadic_cluster_bootstrap_multiplicity_weighted",
        "multiplicity_preserved": True,
        "auroc": {"low": round(float(np.percentile(aurocs, 2.5)), 4), "high": round(float(np.percentile(aurocs, 97.5)), 4)},
        "auprc": {"low": round(float(np.percentile(auprcs, 2.5)), 4), "high": round(float(np.percentile(auprcs, 97.5)), 4)},
        "brier": {"low": round(float(np.percentile(briers, 2.5)), 4), "high": round(float(np.percentile(briers, 97.5)), 4)},
        "ece": {"low": round(float(np.percentile(eces, 2.5)), 4), "high": round(float(np.percentile(eces, 97.5)), 4)},
        "n_unique_blocks": n_b,
        "replicates_used": len(aurocs),
    }


def paired_cluster_bootstrap_delta(
    y_true: Sequence[int],
    prob_a: Sequence[float],
    prob_b: Sequence[float],
    blocks_a: Sequence[str],
    blocks_b: Optional[Sequence[str]] = None,
    n_resamples: int = 300,
    seed: int = 42,
    cluster_level: str = "protein",
) -> Dict[str, Any]:
    """
    Paired cluster-bootstrap comparison (Model A - Model B) evaluated on identical test rows
    and identical multiplicity-preserving cluster replicates for AUROC, AUPRC, Brier, and ECE.
    """
    yt = np.asarray(y_true, dtype=np.int64)
    pa = np.asarray(prob_a, dtype=np.float64)
    pb = np.asarray(prob_b, dtype=np.float64)
    idx_a, idx_b, n_b = _map_clusters(blocks_a, blocks_b)

    w_one = np.ones(len(yt), dtype=np.float64)
    auc_a0, ap_a0, br_a0, ec_a0 = _compute_weighted_metrics(yt, pa, w_one)
    auc_b0, ap_b0, br_b0, ec_b0 = _compute_weighted_metrics(yt, pb, w_one)
    obs_auc = auc_a0 - auc_b0
    obs_ap = ap_a0 - ap_b0
    obs_br = br_a0 - br_b0
    obs_ec = ec_a0 - ec_b0

    rng = np.random.default_rng(seed)
    d_auc, d_ap, d_br, d_ec = [], [], [], []
    for _ in range(n_resamples):
        drawn = rng.integers(0, n_b, size=n_b)
        counts = np.bincount(drawn, minlength=n_b).astype(np.float64)
        w = counts[idx_a] * counts[idx_b] if idx_b is not None else counts[idx_a]
        mask = w > 0.0
        if int(np.sum(mask)) < 15 or len(np.unique(yt[mask])) < 2:
            continue
        ys, ws = yt[mask], w[mask]
        auca, apa, bra, eca = _compute_weighted_metrics(ys, pa[mask], ws)
        aucb, apb, brb, ecb = _compute_weighted_metrics(ys, pb[mask], ws)
        d_auc.append(auca - aucb)
        d_ap.append(apa - apb)
        d_br.append(bra - brb)
        d_ec.append(eca - ecb)

    if not d_auc:
        return {
            "estimand": f"paired_{cluster_level}_cluster_delta_multiplicity_weighted",
            "multiplicity_preserved": True,
            "identical_replicates": True,
            "delta_auroc": round(obs_auc, 4),
            "ci_95_low": round(obs_auc, 4),
            "ci_95_high": round(obs_auc, 4),
            "delta_auprc": round(obs_ap, 4),
            "delta_brier": round(obs_br, 4),
            "delta_ece": round(obs_ec, 4),
            "one_sided_p_approx": 1.0,
            "two_sided_p_approx": 1.0,
            "n_unique_blocks": n_b,
            "replicates_used": 0,
        }

    arr_auc = np.asarray(d_auc, dtype=np.float64)
    arr_ap = np.asarray(d_ap, dtype=np.float64)
    arr_br = np.asarray(d_br, dtype=np.float64)
    arr_ec = np.asarray(d_ec, dtype=np.float64)
    p_non = float(np.mean(arr_auc <= 0.0)) if obs_auc >= 0 else float(np.mean(arr_auc >= 0.0))
    p_two = min(1.0, 2.0 * min(float(np.mean(arr_auc <= 0.0)), float(np.mean(arr_auc >= 0.0))))

    return {
        "estimand": f"paired_{cluster_level}_cluster_delta_multiplicity_weighted",
        "multiplicity_preserved": True,
        "identical_replicates": True,
        "delta_auroc": round(obs_auc, 4),
        "ci_95_low": round(float(np.percentile(arr_auc, 2.5)), 4),
        "ci_95_high": round(float(np.percentile(arr_auc, 97.5)), 4),
        "delta_auprc": round(obs_ap, 4),
        "auprc_ci_95_low": round(float(np.percentile(arr_ap, 2.5)), 4),
        "auprc_ci_95_high": round(float(np.percentile(arr_ap, 97.5)), 4),
        "delta_brier": round(obs_br, 4),
        "brier_ci_95_low": round(float(np.percentile(arr_br, 2.5)), 4),
        "brier_ci_95_high": round(float(np.percentile(arr_br, 97.5)), 4),
        "delta_ece": round(obs_ec, 4),
        "ece_ci_95_low": round(float(np.percentile(arr_ec, 2.5)), 4),
        "ece_ci_95_high": round(float(np.percentile(arr_ec, 97.5)), 4),
        "one_sided_p_approx": round(min(1.0, max(1.0 / len(d_auc), p_non)), 4),
        "two_sided_p_approx": round(min(1.0, max(1.0 / len(d_auc), p_two)), 4),
        "n_unique_blocks": n_b,
        "replicates_used": len(d_auc),
    }


def holm_bonferroni_adjust(p_values: Dict[str, float]) -> Dict[str, float]:
    """Computes Holm-Bonferroni step-down adjusted p-values for multiple model comparisons."""
    if not p_values:
        return {}
    m = len(p_values)
    ordered = sorted(p_values.items(), key=lambda kv: float(kv[1]))
    adjusted: Dict[str, float] = {}
    running_max = 0.0
    for idx, (name, raw_p) in enumerate(ordered):
        scaled = min(1.0, float(raw_p) * (m - idx))
        running_max = max(running_max, scaled)
        adjusted[name] = round(running_max, 6)
    return adjusted
