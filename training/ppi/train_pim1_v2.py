"""
WP-16: PIM-1 Sequence Intelligence v2 — Controlled Sequence-Only Tournament.

Evaluates purely sequence-derived predictors on the exact frozen WP-14 Human
family-disjoint split (`1,377 / 267 / 356` nodes), zero-shot BioPlex 3.0 AP-MS,
and frozen WP-14 cross-species sets across 3 seeds (42, 1337, 2025):
  1. Frozen ESM-2 Pairwise MLP (`[zA, zB, |zA-zB|, zA*zB]`)
  2. PIM-1 v1 SiamesePairESM2 (baseline)
  3. PIM-1 v2 BilinearSwiGLU Siamese (SwiGLU encoder + BCE + pair ranking loss)
  4. PIM-1 v2 Residue Pseudo-Token Cross-Attention (`CrossAttentionPairNet`)
  5. PIM-1 v2 XGBoost over engineered sequence/ESM-2/biochemical/SLiM pair features
  6. PIM-1 v2 Calibrated Sequence Ensemble (val-fitted logistic stack + Isotonic/Temp check)
"""

from __future__ import annotations

import gzip
import json
import os
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.decomposition import PCA
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from xgboost import XGBClassifier

sys.path.insert(0, os.path.abspath("."))

from ai.protein_interaction.pim1_models import CrossAttentionPairNet, SiamesePairESM2
from ai.protein_intelligence.representation import pie_v2
from benchmarks.core.bootstrap import bootstrap_binary_ci
from benchmarks.core.calibration import apply_temperature_scaling, fit_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader, normalize_protein_identity
from benchmarks.core.frozen_splits import (
    build_or_load_frozen_cross_species_eval,
    build_or_load_frozen_human_split,
)
from benchmarks.core.metrics import compute_classification_metrics
from benchmarks.core.negative_sampling import sample_partition_negatives


SEEDS = [42, 1337, 2025]
SLIM_KEYS = [
    "LIG_SH3_PxxP",
    "LIG_14_3_3_Mode1",
    "MOD_PKB_AGC",
    "MOD_MAPK_SP_TP",
    "LIG_RGD_INTEGRIN",
    "DEG_APCC_KEN",
]


def _set_seed(seed: int) -> None:
    torch.manual_seed(seed)
    np.random.seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class FrozenESM2PairwiseMLP(nn.Module):
    """Symmetric pairwise MLP directly over frozen [eA, eB, |eA-eB|, eA*eB] (no projection encoder)."""

    def __init__(self, in_dim: int = 640, hidden: int = 256, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim * 3, hidden),
            nn.LayerNorm(hidden),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 96),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(96, 1),
        )

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        sym = torch.cat([0.5 * (x_a + x_b), torch.abs(x_a - x_b), x_a * x_b], dim=-1)
        return self.net(sym).squeeze(-1)


class SwiGLUBlock(nn.Module):
    def __init__(self, dim: int, hidden: int, dropout: float = 0.2):
        super().__init__()
        self.norm = nn.LayerNorm(dim)
        self.w_gate = nn.Linear(dim, hidden)
        self.w_val = nn.Linear(dim, hidden)
        self.w_out = nn.Linear(hidden, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.norm(x)
        out = self.w_out(self.drop(F.silu(self.w_gate(h)) * self.w_val(h)))
        return x + out


class PIM1BilinearSwiGLUNet(nn.Module):
    """
    PIM-1 v2 Sequence-Only Encoder:
      - Accepts 640-d ESM-2 + 24-d biochemical + 6-d SLiM motif counts (= 670-d)
      - Residual SwiGLU encoder
      - Symmetric Bilinear + Hadamard + AbsDiff + Cosine interaction head
    """

    def __init__(self, in_dim: int = 670, proj_dim: int = 192, dropout: float = 0.25):
        super().__init__()
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, proj_dim),
            nn.LayerNorm(proj_dim),
        )
        self.res1 = SwiGLUBlock(proj_dim, proj_dim * 2, dropout=dropout)
        self.res2 = SwiGLUBlock(proj_dim, proj_dim * 2, dropout=dropout * 0.5)
        self.bilinear = nn.Bilinear(proj_dim, proj_dim, 64)
        self.head = nn.Sequential(
            nn.Linear(proj_dim * 3 + 64 + 1, 160),
            nn.LayerNorm(160),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(160, 64),
            nn.GELU(),
            nn.Linear(64, 1),
        )

    def encode_protein(self, x: torch.Tensor) -> torch.Tensor:
        return self.res2(self.res1(self.in_proj(x)))

    def forward(self, x_a: torch.Tensor, x_b: torch.Tensor) -> torch.Tensor:
        za = self.encode_protein(x_a)
        zb = self.encode_protein(x_b)
        bil = 0.5 * (self.bilinear(za, zb) + self.bilinear(zb, za))
        cos = F.cosine_similarity(za, zb, dim=-1, eps=1e-6).unsqueeze(-1)
        feat = torch.cat([za * zb, torch.abs(za - zb), 0.5 * (za + zb), bil, cos], dim=-1)
        return self.head(feat).squeeze(-1)


def _build_sequence_features(proteins: List[str], sequences: Dict[str, str], embeddings: torch.Tensor) -> Tuple[torch.Tensor, np.ndarray, np.ndarray]:
    """Builds strict sequence-only tensors: 640-d ESM-2, 24-d biochem, 6-d SLiM counts."""
    bio_rows, slim_rows = [], []
    for p in proteins:
        seq = sequences.get(p, "MALWMRLLPLLAL")
        bio_rows.append(pie_v2.compute_biochemical_descriptor(seq))
        slim_scan = {m["motif_id"]: float(m["count"]) for m in pie_v2.annotator.scan_sequence(seq)["matched_slims"]}
        slim_rows.append([min(5.0, slim_scan.get(k, 0.0)) / 5.0 for k in SLIM_KEYS])
    bio_arr = np.array(bio_rows, dtype=np.float32)
    slim_arr = np.array(slim_rows, dtype=np.float32)
    full_t = torch.cat([embeddings.float(), torch.tensor(bio_arr), torch.tensor(slim_arr)], dim=-1)
    return full_t, bio_arr, slim_arr


def _build_xgb_pair_matrix(
    esm_pca: np.ndarray,
    esm_norm: np.ndarray,
    bio_arr: np.ndarray,
    slim_arr: np.ndarray,
    pairs: List[Tuple[int, int]],
) -> np.ndarray:
    u = np.array([a for a, _ in pairs], dtype=np.int64)
    v = np.array([b for _, b in pairs], dtype=np.int64)
    pa, pb = esm_pca[u], esm_pca[v]
    ba, bb = bio_arr[u], bio_arr[v]
    sa, sb = slim_arr[u], slim_arr[v]

    cos_sim = np.sum(esm_norm[u] * esm_norm[v], axis=1, keepdims=True)
    l2_dist = np.linalg.norm(esm_norm[u] - esm_norm[v], axis=1, keepdims=True)
    l1_dist = np.sum(np.abs(esm_norm[u] - esm_norm[v]), axis=1, keepdims=True)
    bio_prod = ba * bb
    bio_diff = np.abs(ba - bb)
    slim_prod = sa * sb
    slim_sum = 0.5 * (sa + sb)
    pca_prod = pa * pb
    pca_diff = np.abs(pa - pb)
    pca_sum = 0.5 * (pa + pb)
    return np.hstack([cos_sim, l2_dist, l1_dist, pca_prod, pca_diff, pca_sum, bio_prod, bio_diff, slim_prod, slim_sum])


def _train_torch_model(
    model: nn.Module,
    x_feat: torch.Tensor,
    tr_pairs: List[Tuple[int, int]],
    tr_y: List[int],
    va_pairs: List[Tuple[int, int]],
    va_y: List[int],
    device: torch.device,
    seed: int,
    epochs: int = 24,
    lr: float = 1e-3,
    use_ranking_loss: bool = False,
) -> Tuple[nn.Module, float]:
    _set_seed(seed)
    model = model.to(device)
    x_dev = x_feat.to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=2e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss()

    p_t = torch.tensor(tr_pairs, dtype=torch.long)
    y_t = torch.tensor(tr_y, dtype=torch.float32)
    va_u = torch.tensor([u for u, _ in va_pairs], dtype=torch.long, device=device)
    va_v = torch.tensor([v for _, v in va_pairs], dtype=torch.long, device=device)
    va_y_t = torch.tensor(va_y, dtype=torch.float32, device=device)
    rng_g = torch.Generator().manual_seed(seed)

    best_loss = float("inf")
    best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    for _ in range(epochs):
        model.train()
        perm = torch.randperm(len(p_t), generator=rng_g)
        for st in range(0, len(p_t), 512):
            bi = perm[st : st + 512]
            bu = p_t[bi, 0].to(device)
            bv = p_t[bi, 1].to(device)
            by = y_t[bi].to(device)
            opt.zero_grad()
            logits = model(x_dev[bu], x_dev[bv])
            loss = bce(logits, by)
            if use_ranking_loss:
                pos_l = logits[by > 0.5]
                neg_l = logits[by < 0.5]
                if len(pos_l) > 4 and len(neg_l) > 4:
                    k = min(len(pos_l), len(neg_l))
                    loss = loss + 0.15 * F.margin_ranking_loss(
                        pos_l[:k], neg_l[:k], torch.ones(k, device=device), margin=1.0
                    )
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
        sched.step()

        model.eval()
        with torch.no_grad():
            vloss = float(bce(model(x_dev[va_u], x_dev[va_v]), va_y_t).item())
        if vloss < best_loss:
            best_loss = vloss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        va_logits = model(x_dev[va_u], x_dev[va_v]).cpu().numpy()
    temp = fit_temperature_scaling(va_logits, va_y)
    return model.cpu(), float(temp)


def _predict_logits(model: nn.Module, x_feat: torch.Tensor, pairs: List[Tuple[int, int]]) -> np.ndarray:
    model.eval()
    u = torch.tensor([a for a, _ in pairs], dtype=torch.long)
    v = torch.tensor([b for _, b in pairs], dtype=torch.long)
    with torch.no_grad():
        return model(x_feat[u], x_feat[v]).numpy()


def _load_bioplex_zero_overlap(bundle) -> Tuple[List[Tuple[int, int]], List[int]]:
    n2i = bundle.node_to_idx
    str_edges = set(bundle.positive_edges)
    novel_pos: Set[Tuple[int, int]] = set()
    q = '"'
    with gzip.open("datasets/raw/bioplex_293t_physical_ppi.tsv.gz", "rt", encoding="utf-8") as f:
        _ = f.readline()
        for ln in f:
            parts = [x.strip(q) for x in ln.strip().split("\t")]
            if len(parts) >= 9:
                sa = normalize_protein_identity(parts[4])
                sb = normalize_protein_identity(parts[5])
                try:
                    pint = float(parts[8])
                except ValueError:
                    continue
                if pint >= 0.90 and sa in n2i and sb in n2i and n2i[sa] != n2i[sb]:
                    e = (min(n2i[sa], n2i[sb]), max(n2i[sa], n2i[sb]))
                    if e not in str_edges:
                        novel_pos.add(e)
    pos_list = sorted(novel_pos)
    neg_res = sample_partition_negatives(
        pos_list, str_edges | novel_pos, list(range(len(bundle.proteins))), policy="degree_matched_hard", seed=141
    )
    neg_list = list(neg_res["negatives"])
    return pos_list + neg_list, [1] * len(pos_list) + [0] * len(neg_list)


def main() -> None:
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    frozen = build_or_load_frozen_human_split(seed=42)
    cs_frozen = build_or_load_frozen_cross_species_eval(sample_pos=3000, seed=42)
    bundle = dataset_loader.load_species_interactome(9606)

    seq_full_t, bio_arr, slim_arr = _build_sequence_features(bundle.proteins, bundle.sequences, bundle.embeddings)
    esm_only_t = bundle.embeddings.float()

    tr_pairs = [tuple(e) for e in frozen["train_edges"]] + [tuple(e) for e in frozen["neg_train_edges"]]
    tr_y = [1] * len(frozen["train_edges"]) + [0] * len(frozen["neg_train_edges"])
    va_pairs = [tuple(e) for e in frozen["val_edges"]] + [tuple(e) for e in frozen["neg_val_edges"]]
    va_y = [1] * len(frozen["val_edges"]) + [0] * len(frozen["neg_val_edges"])
    te_pairs = [tuple(e) for e in frozen["test_edges"]] + [tuple(e) for e in frozen["neg_test_edges"]]
    te_y = [1] * len(frozen["test_edges"]) + [0] * len(frozen["neg_test_edges"])

    # Fit PCA ONLY on training nodes (strictly leakage-free!)
    tr_node_idx = np.array(frozen["train_nodes"], dtype=np.int64)
    esm_np = bundle.embeddings.numpy()
    esm_norm = esm_np / (np.linalg.norm(esm_np, axis=1, keepdims=True) + 1e-8)
    pca = PCA(n_components=48, random_state=42)
    pca.fit(esm_np[tr_node_idx])
    esm_pca = pca.transform(esm_np)

    X_xgb_tr = _build_xgb_pair_matrix(esm_pca, esm_norm, bio_arr, slim_arr, tr_pairs)
    X_xgb_va = _build_xgb_pair_matrix(esm_pca, esm_norm, bio_arr, slim_arr, va_pairs)
    X_xgb_te = _build_xgb_pair_matrix(esm_pca, esm_norm, bio_arr, slim_arr, te_pairs)

    seed_records: Dict[str, List[Dict[str, Any]]] = {
        "frozen_esm2_pairwise_mlp": [],
        "pim1_v1_siamese_esm2": [],
        "pim1_v2_bilinear_swiglu": [],
        "pim1_v2_residue_cross_attention": [],
        "pim1_v2_xgboost": [],
        "pim1_v2_ensemble_temp_cal": [],
        "pim1_v2_ensemble_isotonic_cal": [],
    }

    best_seed42_artifacts: Dict[str, Any] = {}

    for seed in SEEDS:
        # 1. Frozen ESM-2 Pairwise MLP
        m_mlp, t_mlp = _train_torch_model(
            FrozenESM2PairwiseMLP(in_dim=640), esm_only_t, tr_pairs, tr_y, va_pairs, va_y, device, seed=seed, epochs=22
        )
        p_mlp_te = apply_temperature_scaling(_predict_logits(m_mlp, esm_only_t, te_pairs), t_mlp)
        seed_records["frozen_esm2_pairwise_mlp"].append({"seed": seed, **compute_classification_metrics(te_y, p_mlp_te)})

        # 2. PIM-1 v1 SiamesePairESM2
        m_v1, t_v1 = _train_torch_model(
            SiamesePairESM2(in_dim=640, proj_dim=128), esm_only_t, tr_pairs, tr_y, va_pairs, va_y, device, seed=seed, epochs=22
        )
        p_v1_te = apply_temperature_scaling(_predict_logits(m_v1, esm_only_t, te_pairs), t_v1)
        seed_records["pim1_v1_siamese_esm2"].append({"seed": seed, **compute_classification_metrics(te_y, p_v1_te)})

        # 3. PIM-1 v2 BilinearSwiGLU (with margin ranking + ESM2+24d+SLiM)
        m_swi, t_swi = _train_torch_model(
            PIM1BilinearSwiGLUNet(in_dim=seq_full_t.shape[1], proj_dim=192),
            seq_full_t, tr_pairs, tr_y, va_pairs, va_y, device, seed=seed, epochs=26, lr=8e-4, use_ranking_loss=True
        )
        log_swi_va = _predict_logits(m_swi, seq_full_t, va_pairs)
        log_swi_te = _predict_logits(m_swi, seq_full_t, te_pairs)
        p_swi_te = apply_temperature_scaling(log_swi_te, t_swi)
        seed_records["pim1_v2_bilinear_swiglu"].append({"seed": seed, **compute_classification_metrics(te_y, p_swi_te)})

        # 4. Cross-Attention Pair Net
        m_xa, t_xa = _train_torch_model(
            CrossAttentionPairNet(), esm_only_t, tr_pairs, tr_y, va_pairs, va_y, device, seed=seed, epochs=22
        )
        log_xa_va = _predict_logits(m_xa, esm_only_t, va_pairs)
        log_xa_te = _predict_logits(m_xa, esm_only_t, te_pairs)
        p_xa_te = apply_temperature_scaling(log_xa_te, t_xa)
        seed_records["pim1_v2_residue_cross_attention"].append({"seed": seed, **compute_classification_metrics(te_y, p_xa_te)})

        # 5. XGBoost sequence pair classifier
        xgb = XGBClassifier(
            n_estimators=260,
            max_depth=5,
            learning_rate=0.05,
            subsample=0.85,
            colsample_bytree=0.8,
            reg_lambda=2.0,
            random_state=seed,
            eval_metric="logloss",
            n_jobs=4,
        )
        xgb.fit(X_xgb_tr, tr_y, eval_set=[(X_xgb_va, va_y)], verbose=False)
        p_xgb_va = xgb.predict_proba(X_xgb_va)[:, 1]
        p_xgb_te = xgb.predict_proba(X_xgb_te)[:, 1]
        seed_records["pim1_v2_xgboost"].append({"seed": seed, **compute_classification_metrics(te_y, p_xgb_te)})

        # 6. Calibrated Ensemble fitted on validation predictions
        p_swi_va = apply_temperature_scaling(log_swi_va, t_swi)
        p_xa_va = apply_temperature_scaling(log_xa_va, t_xa)
        stack_va = np.column_stack([p_swi_va, p_xa_va, p_xgb_va])
        stack_te = np.column_stack([p_swi_te, p_xa_te, p_xgb_te])
        meta = LogisticRegression(C=1.0, random_state=seed).fit(stack_va, va_y)
        ens_raw_va = meta.decision_function(stack_va)
        ens_raw_te = meta.decision_function(stack_te)
        t_ens = fit_temperature_scaling(ens_raw_va, va_y)
        p_ens_temp = apply_temperature_scaling(ens_raw_te, t_ens)
        iso = IsotonicRegression(out_of_bounds="clip").fit(meta.predict_proba(stack_va)[:, 1], va_y)
        p_ens_iso = np.clip(iso.transform(meta.predict_proba(stack_te)[:, 1]), 1e-4, 1.0 - 1e-4)

        seed_records["pim1_v2_ensemble_temp_cal"].append({"seed": seed, **compute_classification_metrics(te_y, p_ens_temp)})
        seed_records["pim1_v2_ensemble_isotonic_cal"].append({"seed": seed, **compute_classification_metrics(te_y, p_ens_iso)})
        print(
            f"[WP-16 seed={seed}] MLP={seed_records['frozen_esm2_pairwise_mlp'][-1]['auroc']:.4f} "
            f"SiamV1={seed_records['pim1_v1_siamese_esm2'][-1]['auroc']:.4f} "
            f"SwiGLU={seed_records['pim1_v2_bilinear_swiglu'][-1]['auroc']:.4f} "
            f"XAttn={seed_records['pim1_v2_residue_cross_attention'][-1]['auroc']:.4f} "
            f"XGB={seed_records['pim1_v2_xgboost'][-1]['auroc']:.4f} "
            f"Ens={seed_records['pim1_v2_ensemble_temp_cal'][-1]['auroc']:.4f}",
            flush=True,
        )

        if seed == 42:
            best_seed42_artifacts = {
                "m_swi": m_swi,
                "t_swi": t_swi,
                "m_xa": m_xa,
                "t_xa": t_xa,
                "xgb": xgb,
                "meta": meta,
                "t_ens": t_ens,
                "p_ens_temp": p_ens_temp,
                "p_v1_te": p_v1_te,
                "p_swi_te": p_swi_te,
                "p_xgb_te": p_xgb_te,
            }

    # Summarize across seeds
    summary: Dict[str, Any] = {}
    for k, runs in seed_records.items():
        summary[k] = {
            "auroc_mean": round(float(np.mean([r["auroc"] for r in runs])), 4),
            "auroc_std": round(float(np.std([r["auroc"] for r in runs])), 4),
            "auprc_mean": round(float(np.mean([r["auprc"] for r in runs])), 4),
            "ece_mean": round(float(np.mean([r["ece"] for r in runs])), 4),
            "brier_mean": round(float(np.mean([r["brier_score"] for r in runs])), 4),
            "per_seed": runs,
        }
        print(
            f"[PIM-1 v2] {k:32s} AUROC={summary[k]['auroc_mean']:.4f} +/- {summary[k]['auroc_std']:.4f} "
            f"ECE={summary[k]['ece_mean']:.4f}"
        )

    # Zero-shot BioPlex 3.0 evaluation (seed 42 models)
    bp_pairs, bp_y = _load_bioplex_zero_overlap(bundle)
    X_xgb_bp = _build_xgb_pair_matrix(esm_pca, esm_norm, bio_arr, slim_arr, bp_pairs)
    p_bp_swi = apply_temperature_scaling(_predict_logits(best_seed42_artifacts["m_swi"], seq_full_t, bp_pairs), best_seed42_artifacts["t_swi"])
    p_bp_xa = apply_temperature_scaling(_predict_logits(best_seed42_artifacts["m_xa"], esm_only_t, bp_pairs), best_seed42_artifacts["t_xa"])
    p_bp_xgb = best_seed42_artifacts["xgb"].predict_proba(X_xgb_bp)[:, 1]
    bp_stack = np.column_stack([p_bp_swi, p_bp_xa, p_bp_xgb])
    p_bp_ens = apply_temperature_scaling(best_seed42_artifacts["meta"].decision_function(bp_stack), best_seed42_artifacts["t_ens"])

    bioplex_eval = {
        "sample_pairs": len(bp_pairs),
        "pim1_v2_bilinear_swiglu": {
            **compute_classification_metrics(bp_y, p_bp_swi),
            "ci_95": bootstrap_binary_ci(bp_y, p_bp_swi, n_resamples=300, seed=42),
        },
        "pim1_v2_xgboost": compute_classification_metrics(bp_y, p_bp_xgb),
        "pim1_v2_ensemble": {
            **compute_classification_metrics(bp_y, p_bp_ens),
            "ci_95": bootstrap_binary_ci(bp_y, p_bp_ens, n_resamples=300, seed=42),
        },
    }

    # Frozen cross-species zero-shot (Mouse 10090 & Yeast 4932) using seed 42 models
    cross_species_eval = {}
    for taxid, sp_name in [(10090, "mouse_10090"), (4932, "yeast_4932")]:
        sp_b = dataset_loader.load_species_interactome(taxid)
        sp_seq_t, sp_bio, sp_slim = _build_sequence_features(sp_b.proteins, sp_b.sequences, sp_b.embeddings)
        sp_esm_np = sp_b.embeddings.numpy()
        sp_esm_norm = sp_esm_np / (np.linalg.norm(sp_esm_np, axis=1, keepdims=True) + 1e-8)
        sp_pca = pca.transform(sp_esm_np)

        sp_rec = cs_frozen["species"][sp_name]
        cs_pairs = [tuple(e) for e in sp_rec["positive_edges"]] + [tuple(e) for e in sp_rec["negative_edges"]]
        cs_y = [1] * len(sp_rec["positive_edges"]) + [0] * len(sp_rec["negative_edges"])

        p_cs_swi = apply_temperature_scaling(_predict_logits(best_seed42_artifacts["m_swi"], sp_seq_t, cs_pairs), best_seed42_artifacts["t_swi"])
        p_cs_xa = apply_temperature_scaling(_predict_logits(best_seed42_artifacts["m_xa"], sp_b.embeddings.float(), cs_pairs), best_seed42_artifacts["t_xa"])
        X_xgb_cs = _build_xgb_pair_matrix(sp_pca, sp_esm_norm, sp_bio, sp_slim, cs_pairs)
        p_cs_xgb = best_seed42_artifacts["xgb"].predict_proba(X_xgb_cs)[:, 1]
        p_cs_ens = apply_temperature_scaling(
            best_seed42_artifacts["meta"].decision_function(np.column_stack([p_cs_swi, p_cs_xa, p_cs_xgb])),
            best_seed42_artifacts["t_ens"],
        )
        cross_species_eval[sp_name] = {
            "eval_sha256": cs_frozen["eval_sha256"],
            "sample_pairs": len(cs_pairs),
            "pim1_v2_bilinear_swiglu": {
                **compute_classification_metrics(cs_y, p_cs_swi),
                "ci_95": bootstrap_binary_ci(cs_y, p_cs_swi, n_resamples=250, seed=42),
            },
            "pim1_v2_xgboost": compute_classification_metrics(cs_y, p_cs_xgb),
            "pim1_v2_ensemble": {
                **compute_classification_metrics(cs_y, p_cs_ens),
                "ci_95": bootstrap_binary_ci(cs_y, p_cs_ens, n_resamples=250, seed=42),
            },
        }

    # Save checkpoint
    os.makedirs("models/checkpoints", exist_ok=True)
    ckpt_path = "models/checkpoints/pim1_v2_ensemble.pt"
    torch.save(
        {
            "architecture": "PIM1v2_BilinearSwiGLU_CrossAttn_MetaEnsemble",
            "in_dim": int(seq_full_t.shape[1]),
            "proj_dim": 192,
            "swiglu_state_dict": best_seed42_artifacts["m_swi"].state_dict(),
            "swiglu_temperature": best_seed42_artifacts["t_swi"],
            "xattn_state_dict": best_seed42_artifacts["m_xa"].state_dict(),
            "xattn_temperature": best_seed42_artifacts["t_xa"],
            "meta_coef": best_seed42_artifacts["meta"].coef_.tolist(),
            "meta_intercept": best_seed42_artifacts["meta"].intercept_.tolist(),
            "ensemble_temperature": best_seed42_artifacts["t_ens"],
            "frozen_split_sha256": frozen["split_sha256"],
            "metrics": summary["pim1_v2_ensemble_temp_cal"],
        },
        ckpt_path,
    )

    report = {
        "wp": "WP-16",
        "title": "PIM-1 Sequence Intelligence v2 Controlled Sequence-Only Tournament",
        "frozen_split_sha256": frozen["split_sha256"],
        "frozen_cross_species_sha256": cs_frozen["eval_sha256"],
        "seeds": SEEDS,
        "checkpoint_path": ckpt_path,
        "human_family_disjoint_results": summary,
        "seed42_ensemble_ci_95": bootstrap_binary_ci(te_y, best_seed42_artifacts["p_ens_temp"], n_resamples=300, seed=42),
        "bioplex_293t_zero_shot": bioplex_eval,
        "frozen_cross_species_zero_shot": cross_species_eval,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    os.makedirs("benchmarks/reports", exist_ok=True)
    out_path = "benchmarks/reports/wp16_pim1_v2_benchmark.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved WP-16 report -> {out_path} in {report['elapsed_seconds']}s")


if __name__ == "__main__":
    main()
