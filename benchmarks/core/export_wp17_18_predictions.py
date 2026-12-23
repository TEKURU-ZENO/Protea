"""
WP-32: Export deterministic per-example prediction archives for WP-17 (Cross-Species
Orthology Audit) and WP-18 (SAII v2 15-Complex Unbound Structure Benchmark) using
their existing frozen splits and checkpoints (no retraining), and emit versioned v2
benchmark manifests.
"""

from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict, List

import numpy as np
import torch

sys.path.insert(0, os.path.abspath("."))

from ai.protein_interaction.pim1_models import SiamesePairESM2
from ai.structure_intelligence.equivariant_gnn import InterfaceEGNNDockQScorer
from benchmarks.core.artifact_integrity import (
    sha256_file,
    write_immutable_benchmark_manifest,
    write_per_example_predictions,
)
from benchmarks.core.calibration import apply_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.frozen_splits import build_or_load_frozen_cross_species_eval
from benchmarks.core.prediction_validator import validate_prediction_archive
from training.bifm.train_unified_bifm import UnifiedBIFMv2Net
from training.ppi.train_pim1_v2 import PIM1BilinearSwiGLUNet, _build_sequence_features
from training.structure.run_wp18_saii_v2 import _UNBOUND_COMPLEXES_15, _generate_complex_pose_pool


def export_wp17_predictions() -> Dict[str, Any]:
    cs_frozen = build_or_load_frozen_cross_species_eval(sample_pos=3000, seed=42)

    p1_path = "models/checkpoints/pim1_siamese_esm2_v1.pt"
    p2_path = "models/checkpoints/pim1_v2_ensemble.pt"
    v3_path = "models/checkpoints/unified_bifm_v3.pt"

    p1_sha = sha256_file(p1_path)
    p2_sha = sha256_file(p2_path)
    v3_sha = sha256_file(v3_path)

    pim1_v1_ckpt = torch.load(p1_path, map_location="cpu", weights_only=True)
    m_v1 = SiamesePairESM2(
        in_dim=int(pim1_v1_ckpt.get("in_dim", 640)),
        proj_dim=int(pim1_v1_ckpt.get("proj_dim", 128)),
    )
    m_v1.load_state_dict(pim1_v1_ckpt["model_state_dict"])
    m_v1.eval()
    t_v1 = float(pim1_v1_ckpt.get("temperature", 1.0))

    v2_ckpt = torch.load(p2_path, map_location="cpu", weights_only=True)
    m_swi = PIM1BilinearSwiGLUNet(
        in_dim=int(v2_ckpt.get("in_dim", 670)),
        proj_dim=int(v2_ckpt.get("proj_dim", 192)),
    )
    m_swi.load_state_dict(v2_ckpt["swiglu_state_dict"])
    m_swi.eval()
    t_swi = float(v2_ckpt.get("swiglu_temperature", 1.0))

    bifm_ckpt = torch.load(v3_path, map_location="cpu", weights_only=True)
    m_bifm = UnifiedBIFMv2Net(
        seq_dim=int(bifm_ckpt.get("seq_dim", 664)),
        net_dim=int(bifm_ckpt.get("net_dim", 64)),
        dom_dim=int(bifm_ckpt.get("dom_dim", 80)),
        ctx_dim=int(bifm_ckpt.get("ctx_dim", 64)),
    )
    m_bifm.load_state_dict(bifm_ckpt["model_state_dict"])
    m_bifm.eval()
    t_bifm = float(bifm_ckpt.get("temperature", 1.0))

    records: List[Dict[str, Any]] = []
    for taxid, sp_name in [(10090, "mouse_10090"), (4932, "yeast_4932")]:
        sp_b = dataset_loader.load_species_interactome(taxid)
        sp_rec = cs_frozen["species"][sp_name]
        pos_e = [tuple(e) for e in sp_rec["positive_edges"]]
        neg_e = [tuple(e) for e in sp_rec["negative_edges"]]
        all_pairs = pos_e + neg_e
        all_y = [1] * len(pos_e) + [0] * len(neg_e)

        sp_seq_t, sp_bio, _ = _build_sequence_features(sp_b.proteins, sp_b.sequences, sp_b.embeddings)
        sp_seq_664 = torch.cat([sp_b.embeddings.float(), torch.tensor(sp_bio)], dim=-1)
        u_idx = torch.tensor([a for a, _ in all_pairs], dtype=torch.long)
        v_idx = torch.tensor([b for _, b in all_pairs], dtype=torch.long)

        with torch.no_grad():
            prob_v1 = apply_temperature_scaling(
                m_v1(sp_b.embeddings[u_idx], sp_b.embeddings[v_idx]).numpy(), t_v1
            )
            zeros_net = torch.zeros((len(sp_b.proteins), int(bifm_ckpt.get("net_dim", 64))))
            zeros_dom = torch.zeros((len(sp_b.proteins), int(bifm_ckpt.get("dom_dim", 80))))
            zeros_ctx = torch.zeros((len(sp_b.proteins), int(bifm_ckpt.get("ctx_dim", 64))))
            log_bifm = m_bifm.predict_pair_logits(
                sp_seq_664[u_idx],
                zeros_net[u_idx],
                zeros_dom[u_idx],
                zeros_ctx[u_idx],
                sp_seq_664[v_idx],
                zeros_net[v_idx],
                zeros_dom[v_idx],
                zeros_ctx[v_idx],
                drop_net=True,
                drop_dom=True,
                drop_ctx=True,
            ).numpy()
            prob_bifm = apply_temperature_scaling(log_bifm, t_bifm)
            prob_swi = apply_temperature_scaling(
                m_swi(sp_seq_t[u_idx], sp_seq_t[v_idx]).numpy(), t_swi
            )

        for idx, ((a, b), y) in enumerate(zip(all_pairs, all_y)):
            pa, pb = sp_b.proteins[a], sp_b.proteins[b]
            records.append(
                {
                    "example_id": f"{sp_name}:{pa}__{pb}",
                    "dataset_id": f"string_v12_{sp_name}",
                    "split_id": "frozen_wp14_cross_species_eval",
                    "split_name": f"frozen_{sp_name}",
                    "model_id": "wp17_cross_species_seq_bundle",
                    "seed": 42,
                    "species": sp_name,
                    "protein_a": pa,
                    "protein_b": pb,
                    "y_true": int(y),
                    "y_prob": float(prob_swi[idx]),
                    "y_prob_pim1_v1_cal": float(prob_v1[idx]),
                    "y_prob_pim1_v2_cal": float(prob_swi[idx]),
                    "y_prob_v3_cal": float(prob_bifm[idx]),
                    "checkpoint_sha256": p2_sha,
                    "auxiliary_checkpoint_shas": {"pim1_v1": p1_sha, "v3": v3_sha},
                }
            )

    out_path, sha, n = write_per_example_predictions("wp17_cross_species_orthology_audit", records)
    val = validate_prediction_archive(
        out_path,
        expected_sha256=sha,
        expected_checkpoint_shas={p2_sha},
        require_strict_schema=True,
    )
    manifest = write_immutable_benchmark_manifest(
        "wp17_cross_species_orthology_audit",
        "benchmarks/reports/wp17_cross_species_orthology_audit.json",
        [out_path],
        [
            "datasets/manifests/frozen_wp14_human_family_disjoint.json",
            "datasets/manifests/frozen_wp14_cross_species_eval.json",
        ],
        [v3_path, p2_path, p1_path],
        [
            "datasets/manifests/string_v12_human_2000_manifest.json",
            "datasets/manifests/string_v12_mouse_1000_manifest.json",
            "datasets/manifests/string_v12_yeast_1000_manifest.json",
        ],
        extra_metadata={"wp32_prediction_export": True, "row_count": n},
        version_if_exists=True,
    )
    return {"path": out_path, "sha256": sha, "rows": n, "manifest_version": manifest["manifest_version"], "valid": val["valid"]}


def export_wp18_predictions() -> Dict[str, Any]:
    ckpt_path = "models/checkpoints/saii_v2_egnn.pt"
    ckpt_sha = sha256_file(ckpt_path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)

    model = InterfaceEGNNDockQScorer(node_in_dim=26, hidden_dim=64, num_layers=3)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    # Use same rng stream (seed=42) over all 15 complexes in exact order of run_wp18_saii_v2.py
    rng = np.random.default_rng(42)
    records: List[Dict[str, Any]] = []
    for row in _UNBOUND_COMPLEXES_15:
        bound_id, ba, bb, unb_a, ca, unb_b, cb, fam, split = row
        c_data = _generate_complex_pose_pool(bound_id, ba, bb, unb_a, ca, unb_b, cb, rng, n_poses=28)
        if split != "test":
            continue
        with torch.no_grad():
            for p in c_data["poses"]:
                g = p["graph"]
                egnn_pred = float(
                    model(
                        g["node_feat"],
                        g["coords"],
                        g["edge_index"],
                        g["edge_type"],
                        p["geom_scalars"],
                    ).item()
                )
                norm_phys = max(-1.0, min(1.0, -p["phys_energy"] / 80.0))
                hybrid_score = 0.65 * egnn_pred + 0.35 * (0.5 * (norm_phys + 1.0))
                records.append(
                    {
                        "example_id": f"{bound_id}_pose_{p['pose_idx']:02d}",
                        "dataset_id": "benchmark_5_5_unbound_15",
                        "split_id": "saii_v2_structural_family_disjoint",
                        "complex_id": bound_id,
                        "pose_idx": int(p["pose_idx"]),
                        "structural_family": fam,
                        "split_name": "heldout_structural_family",
                        "model_id": "saii_v2_egnn_and_hybrid",
                        "seed": 42,
                        "dockq_true": float(p["dockq"]),
                        "fnat": float(p["fnat"]),
                        "irmsd": float(p["irmsd"]),
                        "lrmsd": float(p["lrmsd"]),
                        "capri_tier": p["capri_tier"],
                        "egnn_score": egnn_pred,
                        "physics_score": float(-p["phys_energy"]),
                        "hybrid_score": float(hybrid_score),
                        "checkpoint_sha256": ckpt_sha,
                    }
                )

    out_path, sha, n = write_per_example_predictions("wp18_saii_v2_structure", records)
    val = validate_prediction_archive(
        out_path,
        expected_sha256=sha,
        allowed_splits={"heldout_structural_family"},
        expected_checkpoint_shas={ckpt_sha},
        require_strict_schema=True,
    )
    manifest = write_immutable_benchmark_manifest(
        "wp18_saii_v2_structure",
        "benchmarks/reports/wp18_saii_v2_structure.json",
        [out_path],
        [],
        [ckpt_path],
        [],
        extra_metadata={"wp32_prediction_export": True, "row_count": n},
        version_if_exists=True,
    )
    return {"path": out_path, "sha256": sha, "rows": n, "manifest_version": manifest["manifest_version"], "valid": val["valid"]}


def main() -> None:
    res17 = export_wp17_predictions()
    print("[WP-17 Export]", json.dumps(res17), flush=True)
    res18 = export_wp18_predictions()
    print("[WP-18 Export]", json.dumps(res18), flush=True)


if __name__ == "__main__":
    main()
