"""
WP-20: External Biological Validation & Calibration Audit.

Evaluates WP-16 (PIM-1 v2) & WP-19 (UnifiedBIFM v4 MoE) zero-shot on independent
external experimental benchmarks (zero training overlap with STRING):
  1. BioPlex 3.0 293T AP-MS (zero overlap with STRING 2,000, pInt >= 0.90)
     plus Label-Noise Stratification (pInt >= 0.99 ultra-conf vs 0.90..0.99)
  2. BioPlex 3.0 HCT116 Colon Carcinoma AP-MS (zero overlap with STRING, pInt >= 0.90)
     plus HCT116-only vs Shared (293T & HCT116) cell-context specificity analysis
  3. Harmonizome KEA Experimental Kinase-Substrate Pairs (protein-disjoint)
  4. SKEMPI 2.0 `Hold_out_proteins` Homologous-Cluster Disjoint Affinity & DDG
  5. Calibration Audit (Temperature Scaling vs 5-fold Cross-Fitted Platt & Isotonic, ECE, Brier)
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
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

sys.path.insert(0, os.path.abspath("."))

from ai.bifm.moe_v4 import UnifiedBIFMv4MoENet
from ai.protein_interaction.pim1_models import SiamesePairESM2
from benchmarks.core.bootstrap import bootstrap_binary_ci
from benchmarks.core.calibration import apply_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader, normalize_protein_identity
from benchmarks.core.metrics import compute_classification_metrics
from benchmarks.core.negative_sampling import sample_partition_negatives
from training.bifm.train_unified_bifm import _build_external_modality_tensors
from training.external_validation.run_wp08_independent_benchmarks import (
    run_harmonizome_kea_benchmark,
    run_skempi_holdout_proteins_and_assay_benchmark,
)
from training.ppi.train_pim1_v2 import PIM1BilinearSwiGLUNet, _build_sequence_features


def _load_bioplex_file(
    path: str,
    bundle,
    min_pint: float = 0.90,
    max_pint: float = 1.01,
    seed: int = 141,
) -> Tuple[List[Tuple[int, int]], List[int], Set[Tuple[int, int]]]:
    n2i = bundle.node_to_idx
    str_edges = set(bundle.positive_edges)
    novel_pos: Set[Tuple[int, int]] = set()
    q = '"'
    with gzip.open(path, "rt", encoding="utf-8") as f:
        _ = f.readline()
        for ln in f:
            parts = [x.strip(q) for x in ln.strip().split("\t")]
            if len(parts) < 9:
                continue
            sa = normalize_protein_identity(parts[4])
            sb = normalize_protein_identity(parts[5])
            try:
                pint = float(parts[8])
            except ValueError:
                continue
            if min_pint <= pint < max_pint and sa in n2i and sb in n2i and n2i[sa] != n2i[sb]:
                e = (min(n2i[sa], n2i[sb]), max(n2i[sa], n2i[sb]))
                if e not in str_edges:
                    novel_pos.add(e)
    pos_list = sorted(novel_pos)
    neg_res = sample_partition_negatives(
        pos_list, str_edges | novel_pos, list(range(len(bundle.proteins))), policy="degree_matched_hard", seed=seed
    )
    neg_list = list(neg_res["negatives"])
    return pos_list + neg_list, [1] * len(pos_list) + [0] * len(neg_list), novel_pos


def _cross_fit_calibration_audit(y: List[int], probs: np.ndarray, seed: int = 42) -> Dict[str, Any]:
    y_arr = np.array(y, dtype=np.int64)
    p_clip = np.clip(probs, 1e-5, 1.0 - 1e-5)
    raw_m = compute_classification_metrics(y_arr, p_clip)
    logits = np.log(p_clip / (1.0 - p_clip)).reshape(-1, 1)

    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    platt_oof = np.zeros_like(p_clip, dtype=np.float64)
    iso_oof = np.zeros_like(p_clip, dtype=np.float64)
    for tr_i, te_i in skf.split(logits, y_arr):
        lr = LogisticRegression(C=1.0).fit(logits[tr_i], y_arr[tr_i])
        platt_oof[te_i] = lr.predict_proba(logits[te_i])[:, 1]
        iso = IsotonicRegression(out_of_bounds="clip").fit(p_clip[tr_i], y_arr[tr_i])
        iso_oof[te_i] = np.clip(iso.transform(p_clip[te_i]), 1e-4, 1.0 - 1e-4)

    return {
        "unadjusted_external": raw_m,
        "oof_platt_recalibrated": compute_classification_metrics(y_arr, platt_oof),
        "oof_isotonic_recalibrated": compute_classification_metrics(y_arr, iso_oof),
    }


def main() -> None:
    t0 = time.time()
    bundle = dataset_loader.load_species_interactome(9606)
    uniprot_ann = dataset_loader.load_uniprot_annotations()
    seq_t, _, _ = _build_sequence_features(bundle.proteins, bundle.sequences, bundle.embeddings)
    dom_t, ctx_t = _build_external_modality_tensors(bundle, uniprot_ann)

    # Load trained models
    v1_ckpt = torch.load("models/checkpoints/pim1_siamese_esm2_v1.pt", map_location="cpu", weights_only=True)
    m_v1 = SiamesePairESM2(in_dim=int(v1_ckpt.get("in_dim", 640)), proj_dim=int(v1_ckpt.get("proj_dim", 128)))
    m_v1.load_state_dict(v1_ckpt["model_state_dict"])
    m_v1.eval()
    t_v1 = float(v1_ckpt.get("temperature", 1.0))

    m_swi, t_swi = None, 1.0
    if os.path.exists("models/checkpoints/pim1_v2_ensemble.pt"):
        v2_ckpt = torch.load("models/checkpoints/pim1_v2_ensemble.pt", map_location="cpu", weights_only=True)
        m_swi = PIM1BilinearSwiGLUNet(in_dim=int(v2_ckpt.get("in_dim", 670)), proj_dim=int(v2_ckpt.get("proj_dim", 192)))
        m_swi.load_state_dict(v2_ckpt["swiglu_state_dict"])
        m_swi.eval()
        t_swi = float(v2_ckpt.get("swiglu_temperature", 1.0))

    m_v4, t_v4 = None, 1.0
    if os.path.exists("models/checkpoints/unified_bifm_v4.pt"):
        v4_ckpt = torch.load("models/checkpoints/unified_bifm_v4.pt", map_location="cpu", weights_only=True)
        m_v4 = UnifiedBIFMv4MoENet(
            seq_dim=int(v4_ckpt.get("seq_dim", 670)),
            dom_dim=int(v4_ckpt.get("dom_dim", 80)),
            ctx_dim=int(v4_ckpt.get("ctx_dim", 64)),
            net_dim=int(v4_ckpt.get("net_dim", 128)),
            latent_dim=int(v4_ckpt.get("latent_dim", 64)),
        )
        m_v4.load_state_dict(v4_ckpt["model_state_dict"])
        m_v4.eval()
        t_v4 = float(v4_ckpt.get("temperature", 1.0))

    esm_norm = bundle.embeddings.numpy()
    esm_norm = esm_norm / (np.linalg.norm(esm_norm, axis=1, keepdims=True) + 1e-8)

    def _score_pairs(pairs: List[Tuple[int, int]]) -> Dict[str, np.ndarray]:
        u = torch.tensor([a for a, _ in pairs], dtype=torch.long)
        v = torch.tensor([b for _, b in pairs], dtype=torch.long)
        out: Dict[str, np.ndarray] = {}
        out["esm2_cosine"] = 0.5 * (np.sum(esm_norm[u.numpy()] * esm_norm[v.numpy()], axis=1) + 1.0)
        with torch.no_grad():
            out["pim1_v1_siamese"] = apply_temperature_scaling(
                m_v1(bundle.embeddings[u], bundle.embeddings[v]).numpy(), t_v1
            )
            if m_swi is not None:
                out["pim1_v2_bilinear_swiglu"] = apply_temperature_scaling(m_swi(seq_t[u], seq_t[v]).numpy(), t_swi)
            if m_v4 is not None:
                z_net = torch.zeros((len(pairs), 128))
                out_seq = m_v4.forward_with_details(
                    seq_t[u], dom_t[u], ctx_t[u], z_net,
                    seq_t[v], dom_t[v], ctx_t[v], z_net,
                    torch.zeros(len(pairs)), torch.zeros(len(pairs)), torch.zeros(len(pairs)),
                )
                out["unified_bifm_v4_seq_only"] = apply_temperature_scaling(out_seq["fused_logit"].numpy(), t_v4)
                out_mm = m_v4.forward_with_details(
                    seq_t[u], dom_t[u], ctx_t[u], z_net,
                    seq_t[v], dom_t[v], ctx_t[v], z_net,
                    torch.ones(len(pairs)), torch.ones(len(pairs)), torch.zeros(len(pairs)),
                )
                out["unified_bifm_v4_multimodal"] = apply_temperature_scaling(out_mm["fused_logit"].numpy(), t_v4)
        return out

    # 1. BioPlex 3.0 293T + Label-Noise Stratification
    bp293_pairs, bp293_y, bp293_pos_set = _load_bioplex_file("datasets/raw/bioplex_293t_physical_ppi.tsv.gz", bundle, 0.90, 1.01, seed=141)
    s293 = _score_pairs(bp293_pairs)
    bp293_ultra_p, bp293_ultra_y, _ = _load_bioplex_file("datasets/raw/bioplex_293t_physical_ppi.tsv.gz", bundle, 0.99, 1.01, seed=142)
    s293_ultra = _score_pairs(bp293_ultra_p)
    bp293_mod_p, bp293_mod_y, _ = _load_bioplex_file("datasets/raw/bioplex_293t_physical_ppi.tsv.gz", bundle, 0.90, 0.99, seed=143)
    s293_mod = _score_pairs(bp293_mod_p)

    # 2. BioPlex 3.0 HCT116 + Cell-Context Overlap Analysis
    bp_hct_res = {"available": False}
    if os.path.exists("datasets/raw/bioplex_hct116_physical_ppi.tsv.gz"):
        hct_pairs, hct_y, hct_pos_set = _load_bioplex_file("datasets/raw/bioplex_hct116_physical_ppi.tsv.gz", bundle, 0.90, 1.01, seed=144)
        shct = _score_pairs(hct_pairs)
        shared_293_hct = sorted(bp293_pos_set & hct_pos_set)
        hct_only = sorted(hct_pos_set - bp293_pos_set)
        shared_scores = _score_pairs(shared_293_hct) if shared_293_hct else {}
        hct_only_scores = _score_pairs(hct_only) if hct_only else {}

        bp_hct_res = {
            "available": True,
            "novel_zero_overlap_pos": len(hct_pos_set),
            "shared_with_293t_pos": len(shared_293_hct),
            "hct116_cell_specific_pos": len(hct_only),
            "models": {
                k: {
                    **compute_classification_metrics(hct_y, p),
                    "ci_95": bootstrap_binary_ci(hct_y, p, n_resamples=250, seed=42),
                }
                for k, p in shct.items()
            },
            "mean_predicted_prob_comparison": {
                k: {
                    "shared_293t_hct116": round(float(np.mean(shared_scores[k])), 4) if k in shared_scores else None,
                    "hct116_specific": round(float(np.mean(hct_only_scores[k])), 4) if k in hct_only_scores else None,
                }
                for k in shct
            },
            "calibration_audit_best_multimodal": _cross_fit_calibration_audit(
                hct_y, shct.get("unified_bifm_v4_multimodal", shct["pim1_v1_siamese"])
            ),
        }

    # 3 & 4. Harmonizome KEA + SKEMPI 2.0 Hold_out_proteins
    kea_metrics = run_harmonizome_kea_benchmark(bundle, uniprot_ann)
    skempi_metrics = run_skempi_holdout_proteins_and_assay_benchmark()

    best_bp293_key = "unified_bifm_v4_multimodal" if "unified_bifm_v4_multimodal" in s293 else "pim1_v1_siamese"
    report = {
        "wp": "WP-20",
        "title": "External Biological Validation (BioPlex 293T + HCT116, KEA, SKEMPI) & Calibration Audit",
        "bioplex_293t_zero_overlap": {
            "novel_pos": len(bp293_pos_set),
            "models": {
                k: {
                    **compute_classification_metrics(bp293_y, p),
                    "ci_95": bootstrap_binary_ci(bp293_y, p, n_resamples=250, seed=42),
                }
                for k, p in s293.items()
            },
            "calibration_audit": _cross_fit_calibration_audit(bp293_y, s293[best_bp293_key]),
            "label_noise_sensitivity": {
                "ultra_conf_pint_ge_0.99_pairs": len(bp293_ultra_p),
                "ultra_conf_metrics": {k: compute_classification_metrics(bp293_ultra_y, p) for k, p in s293_ultra.items()},
                "moderate_conf_0.90_to_0.99_pairs": len(bp293_mod_p),
                "moderate_conf_metrics": {k: compute_classification_metrics(bp293_mod_y, p) for k, p in s293_mod.items()},
            },
        },
        "bioplex_hct116_zero_overlap": bp_hct_res,
        "harmonizome_kea_kinase_substrate": kea_metrics,
        "skempi_2_0_holdout_proteins_disjoint": skempi_metrics,
        "elapsed_seconds": round(time.time() - t0, 2),
    }

    os.makedirs("benchmarks/reports", exist_ok=True)
    out_path = "benchmarks/reports/wp20_external_validation.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved WP-20 report -> {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
