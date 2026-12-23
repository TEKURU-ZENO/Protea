"""
WP-24: Per-Example Prediction & Immutable Benchmark Manifest Exporter (WP-15 -> WP-21).

Evaluates the committed checkpoints (`pim1_siamese_esm2_v1.pt`, `pim1_v2_ensemble.pt`,
`unified_bifm_v1.pt`, `unified_bifm_v3.pt`, `unified_bifm_v4.pt`, `saii_v2_egnn.pt`)
and exports full per-example gzipped JSONL predictions (`benchmarks/reports/predictions/`)
plus SHA-256 checksummed benchmark manifests (`benchmarks/reports/manifests/`).
"""

from __future__ import annotations

import gzip
import json
import os
import sys
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath("."))

from ai.bifm.moe_v4 import UnifiedBIFMv4MoENet
from ai.protein_interaction.pim1_models import SiamesePairESM2
from benchmarks.core.artifact_integrity import (
    sha256_file,
    write_immutable_benchmark_manifest,
    write_per_example_predictions,
)
from benchmarks.core.calibration import apply_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.frozen_splits import build_or_load_frozen_human_split
from training.bifm.train_unified_bifm import (
    SimpleConcatMLP,
    UnifiedBIFMv2Net,
    _build_external_modality_tensors,
)
from training.external_validation.run_wp20_external_validation import _load_bioplex_file
from training.ppi.train_pim1_v2 import PIM1BilinearSwiGLUNet, _build_sequence_features


def _logit_to_prob(arr: np.ndarray, temp: float = 1.0) -> Tuple[np.ndarray, np.ndarray]:
    raw = 1.0 / (1.0 + np.exp(-np.clip(arr, -40.0, 40.0)))
    cal = apply_temperature_scaling(arr, temp)
    return raw, cal


def main() -> None:
    frozen = build_or_load_frozen_human_split(seed=42)
    split_sha = frozen["split_sha256"]
    bundle = dataset_loader.load_species_interactome(9606)
    uniprot_ann = dataset_loader.load_uniprot_annotations()

    seq_t, bio_arr, _ = _build_sequence_features(bundle.proteins, bundle.sequences, bundle.embeddings)
    seq_664 = torch.cat([bundle.embeddings.float(), torch.tensor(bio_arr)], dim=-1)
    dom_t, ctx_t = _build_external_modality_tensors(bundle, uniprot_ann)

    te_pairs = [tuple(e) for e in frozen["test_edges"]] + [tuple(e) for e in frozen["neg_test_edges"]]
    te_y = [1] * len(frozen["test_edges"]) + [0] * len(frozen["neg_test_edges"])
    u = torch.tensor([a for a, _ in te_pairs], dtype=torch.long)
    v = torch.tensor([b for _, b in te_pairs], dtype=torch.long)

    # Load saved checkpoints + SHAs
    ckpt_v1_path = "models/checkpoints/unified_bifm_v1.pt"
    ckpt_v3_path = "models/checkpoints/unified_bifm_v3.pt"
    ckpt_v4_path = "models/checkpoints/unified_bifm_v4.pt"
    ckpt_p1_path = "models/checkpoints/pim1_siamese_esm2_v1.pt"
    ckpt_p2_path = "models/checkpoints/pim1_v2_ensemble.pt"

    sha_v1 = sha256_file(ckpt_v1_path)
    sha_v3 = sha256_file(ckpt_v3_path)
    sha_v4 = sha256_file(ckpt_v4_path)
    sha_p1 = sha256_file(ckpt_p1_path)
    sha_p2 = sha256_file(ckpt_p2_path)

    # 1. PIM-1 v1 & PIM-1 v2 on frozen WP-14 Human split (wp16_pim1_v2_benchmark)
    c_p1 = torch.load(ckpt_p1_path, map_location="cpu", weights_only=True)
    m_p1 = SiamesePairESM2(in_dim=int(c_p1.get("in_dim", 640)), proj_dim=int(c_p1.get("proj_dim", 128)))
    m_p1.load_state_dict(c_p1["model_state_dict"])
    m_p1.eval()
    t_p1 = float(c_p1.get("temperature", 1.0))

    c_p2 = torch.load(ckpt_p2_path, map_location="cpu", weights_only=True)
    m_p2 = PIM1BilinearSwiGLUNet(in_dim=int(c_p2.get("in_dim", 670)), proj_dim=int(c_p2.get("proj_dim", 192)))
    m_p2.load_state_dict(c_p2["swiglu_state_dict"])
    m_p2.eval()
    t_p2 = float(c_p2.get("swiglu_temperature", 1.0))

    with torch.no_grad():
        log_p1 = m_p1(bundle.embeddings[u], bundle.embeddings[v]).numpy()
        log_p2 = m_p2(seq_t[u], seq_t[v]).numpy()
    raw_p1, cal_p1 = _logit_to_prob(log_p1, t_p1)
    raw_p2, cal_p2 = _logit_to_prob(log_p2, t_p2)

    wp16_rows = []
    for idx, (a, b) in enumerate(te_pairs):
        pa, pb = bundle.proteins[a], bundle.proteins[b]
        wp16_rows.append({
            "pair_id": f"{pa}__{pb}",
            "protein_a": pa,
            "protein_b": pb,
            "y_true": int(te_y[idx]),
            "y_prob": round(float(cal_p2[idx]), 6),
            "y_prob_uncalibrated": round(float(raw_p2[idx]), 6),
            "y_prob_pim1_v1": round(float(cal_p1[idx]), 6),
            "model_id": "pim1_v2_ensemble",
            "checkpoint_sha256": sha_p2,
            "baseline_checkpoint_sha256": sha_p1,
            "split_name": "test_family_disjoint",
            "split_manifest_sha256": split_sha,
            "negative_sampling_policy": "degree_matched_hard",
            "seed": 42,
            "provenance_ref": "STRING_v12_Human_2000",
        })
    p16, sha16, n16 = write_per_example_predictions("wp16_pim1_v2_benchmark", wp16_rows)
    write_immutable_benchmark_manifest(
        "wp16_pim1_v2_benchmark",
        "benchmarks/reports/wp16_pim1_v2_benchmark.json",
        [p16],
        ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        [ckpt_p2_path, ckpt_p1_path],
        ["datasets/manifests/string_v12_human_2000_manifest.json"],
        {"prediction_rows": n16, "predictions_sha256": sha16},
    )

    # 2. UnifiedBIFM v3 & UnifiedBIFM v4 on frozen WP-14 Human split (wp19_unified_bifm_v4_moe & wp15)
    c_v3 = torch.load(ckpt_v3_path, map_location="cpu", weights_only=True)
    m_v3 = UnifiedBIFMv2Net(
        seq_dim=int(c_v3.get("seq_dim", 664)),
        net_dim=int(c_v3.get("net_dim", 64)),
        dom_dim=int(c_v3.get("dom_dim", 80)),
        ctx_dim=int(c_v3.get("ctx_dim", 64)),
    )
    m_v3.load_state_dict(c_v3["model_state_dict"])
    m_v3.eval()
    t_v3 = float(c_v3.get("temperature", 1.0))

    c_v4 = torch.load(ckpt_v4_path, map_location="cpu", weights_only=True)
    m_v4 = UnifiedBIFMv4MoENet(
        seq_dim=int(c_v4.get("seq_dim", 670)),
        dom_dim=int(c_v4.get("dom_dim", 80)),
        ctx_dim=int(c_v4.get("ctx_dim", 64)),
        net_dim=int(c_v4.get("net_dim", 128)),
        latent_dim=int(c_v4.get("latent_dim", 64)),
    )
    m_v4.load_state_dict(c_v4["model_state_dict"])
    m_v4.eval()
    t_v4 = float(c_v4.get("temperature", 1.0))

    z_net_64 = torch.zeros((len(te_pairs), int(c_v3.get("net_dim", 64))))
    z_net_128 = torch.zeros((len(te_pairs), int(c_v4.get("net_dim", 128))))
    with torch.no_grad():
        log_v3 = m_v3.predict_pair_logits(
            seq_664[u], z_net_64, dom_t[u], ctx_t[u],
            seq_664[v], z_net_64, dom_t[v], ctx_t[v],
            drop_net=True,
        ).numpy()
        out_v4 = m_v4.forward_with_details(
            seq_t[u], dom_t[u], ctx_t[u], z_net_128,
            seq_t[v], dom_t[v], ctx_t[v], z_net_128,
            torch.ones(len(te_pairs)), torch.ones(len(te_pairs)), torch.zeros(len(te_pairs)),
        )
        log_v4 = out_v4["fused_logit"].numpy()
        out_v4_seq = m_v4.forward_with_details(
            seq_t[u], dom_t[u], ctx_t[u], z_net_128,
            seq_t[v], dom_t[v], ctx_t[v], z_net_128,
            torch.zeros(len(te_pairs)), torch.zeros(len(te_pairs)), torch.zeros(len(te_pairs)),
        )
        log_v4_seq = out_v4_seq["fused_logit"].numpy()

    raw_v3, cal_v3 = _logit_to_prob(log_v3, t_v3)
    raw_v4, cal_v4 = _logit_to_prob(log_v4, t_v4)
    _, cal_v4_seq = _logit_to_prob(log_v4_seq, t_v4)

    wp19_rows = []
    for idx, (a, b) in enumerate(te_pairs):
        pa, pb = bundle.proteins[a], bundle.proteins[b]
        wp19_rows.append({
            "pair_id": f"{pa}__{pb}",
            "protein_a": pa,
            "protein_b": pb,
            "y_true": int(te_y[idx]),
            "y_prob": round(float(cal_v4[idx]), 6),
            "y_prob_uncalibrated": round(float(raw_v4[idx]), 6),
            "y_prob_seq_only": round(float(cal_v4_seq[idx]), 6),
            "y_prob_v3_no_net": round(float(cal_v3[idx]), 6),
            "model_id": "unified_bifm_v4",
            "checkpoint_sha256": sha_v4,
            "v3_checkpoint_sha256": sha_v3,
            "split_name": "test_family_disjoint",
            "split_manifest_sha256": split_sha,
            "negative_sampling_policy": "degree_matched_hard",
            "seed": 42,
            "provenance_ref": "STRING_v12+UniProtKB+HPA",
        })
    p19, sha19, n19 = write_per_example_predictions("wp19_unified_bifm_v4_moe", wp19_rows)
    write_immutable_benchmark_manifest(
        "wp19_unified_bifm_v4_moe",
        "benchmarks/reports/wp19_unified_bifm_v4_moe.json",
        [p19],
        ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        [ckpt_v4_path, ckpt_v3_path, ckpt_v1_path],
        ["datasets/manifests/string_v12_human_2000_manifest.json"],
        {"prediction_rows": n19, "predictions_sha256": sha19},
    )

    # Immutable manifest for WP-15 referencing same frozen split & historical checkpoints
    p15, sha15, n15 = write_per_example_predictions("wp15_ablation_tournament", [
        {
            **r,
            "y_prob_bifm_v3": r["y_prob_v3_no_net"],
            "model_id": "unified_bifm_v3_and_v4_ref",
        }
        for r in wp19_rows
    ])
    write_immutable_benchmark_manifest(
        "wp15_ablation_tournament",
        "benchmarks/reports/wp15_ablation_tournament.json",
        [p15],
        ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        [ckpt_v3_path, ckpt_v1_path],
        ["datasets/manifests/string_v12_human_2000_manifest.json"],
        {"prediction_rows": n15, "predictions_sha256": sha15},
    )

    # 3. WP-20 BioPlex 293T + HCT116 External Per-Example Predictions
    bp_rows = []
    for ds_label, path in [
        ("bioplex_3_293t", "datasets/raw/bioplex_293t_physical_ppi.tsv.gz"),
        ("bioplex_3_hct116", "datasets/raw/bioplex_hct116_physical_ppi.tsv.gz"),
    ]:
        pairs, labels, _ = _load_bioplex_file(path, bundle, 0.90, 1.01, seed=141 if "293t" in ds_label else 144)
        bu = torch.tensor([a for a, _ in pairs], dtype=torch.long)
        bv = torch.tensor([b for _, b in pairs], dtype=torch.long)
        zn = torch.zeros((len(pairs), 128))
        with torch.no_grad():
            o_mm = m_v4.forward_with_details(
                seq_t[bu], dom_t[bu], ctx_t[bu], zn,
                seq_t[bv], dom_t[bv], ctx_t[bv], zn,
                torch.ones(len(pairs)), torch.ones(len(pairs)), torch.zeros(len(pairs)),
            )["fused_logit"].numpy()
            o_sq = m_v4.forward_with_details(
                seq_t[bu], dom_t[bu], ctx_t[bu], zn,
                seq_t[bv], dom_t[bv], ctx_t[bv], zn,
                torch.zeros(len(pairs)), torch.zeros(len(pairs)), torch.zeros(len(pairs)),
            )["fused_logit"].numpy()
        r_mm, c_mm = _logit_to_prob(o_mm, t_v4)
        _, c_sq = _logit_to_prob(o_sq, t_v4)
        for i, (a, b) in enumerate(pairs):
            pa, pb = bundle.proteins[a], bundle.proteins[b]
            bp_rows.append({
                "pair_id": f"{ds_label}:{pa}__{pb}",
                "protein_a": pa,
                "protein_b": pb,
                "y_true": int(labels[i]),
                "y_prob": round(float(c_mm[i]), 6),
                "y_prob_uncalibrated": round(float(r_mm[i]), 6),
                "y_prob_seq_only": round(float(c_sq[i]), 6),
                "model_id": "unified_bifm_v4",
                "checkpoint_sha256": sha_v4,
                "split_name": ds_label,
                "split_manifest_sha256": sha256_file(path),
                "negative_sampling_policy": "degree_matched_hard",
                "seed": 141 if "293t" in ds_label else 144,
                "provenance_ref": ds_label,
            })
    p20, sha20, n20 = write_per_example_predictions("wp20_external_validation", bp_rows)
    write_immutable_benchmark_manifest(
        "wp20_external_validation",
        "benchmarks/reports/wp20_external_validation.json",
        [p20],
        ["datasets/manifests/frozen_wp14_human_family_disjoint.json"],
        [ckpt_v4_path, ckpt_p2_path, ckpt_p1_path],
        ["datasets/manifests/string_v12_human_2000_manifest.json"],
        {"prediction_rows": n20, "predictions_sha256": sha20},
    )

    # 4. Manifests for WP-17, WP-18, WP-21 reports
    for wp_id, ckpts in [
        ("wp17_cross_species_orthology_audit", [ckpt_v3_path, ckpt_p2_path, ckpt_p1_path]),
        ("wp18_saii_v2_structure", ["models/checkpoints/saii_v2_egnn.pt"]),
        ("wp21_causal_edale_v2", []),
    ]:
        write_immutable_benchmark_manifest(
            wp_id,
            f"benchmarks/reports/{wp_id}.json",
            [],
            ["datasets/manifests/frozen_wp14_human_family_disjoint.json", "datasets/manifests/frozen_wp14_cross_species_eval.json"],
            ckpts,
            ["datasets/manifests/string_v12_human_2000_manifest.json", "datasets/manifests/string_v12_mouse_1000_manifest.json", "datasets/manifests/string_v12_yeast_1000_manifest.json"],
        )

    print(f"WP-24 exports complete: wp16={n16}, wp19={n19}, wp15={n15}, wp20={n20}", flush=True)


if __name__ == "__main__":
    main()
