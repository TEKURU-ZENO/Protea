"""
WP-25: Strict Cross-Species Generalization Closure (V4 vs V3 vs PIM-1 v1/v2 vs Conservation).

Evaluates UnifiedBIFMv4 (sequence-only inference mode) directly on:
  1. Full frozen Mouse (10090) & Yeast (4932) cohorts PLUS newly curated Drosophila melanogaster (7227)
  2. Exact WP-17 strict orthogroup- & homology-disjoint subsets (<30% MMseqs2 ID,
     zero shared UniProt family, zero shared gene symbol with Human training proteins)
  3. Evolutionary strata by sequence identity (<30%, 30-70%, >=70%) and alignment coverage
  4. Both pair-level AND protein-block bootstrap 95% confidence intervals + paired block deltas
  5. Exports per-example gzipped JSONL predictions and immutable benchmark manifest.
"""

from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath("."))

from ai.bifm.moe_v4 import UnifiedBIFMv4MoENet
from ai.protein_interaction.pim1_models import SiamesePairESM2
from benchmarks.core.artifact_integrity import (
    paired_protein_block_delta,
    protein_block_bootstrap_ci,
    sha256_file,
    write_immutable_benchmark_manifest,
    write_per_example_predictions,
)
from benchmarks.core.bootstrap import bootstrap_binary_ci
from benchmarks.core.calibration import apply_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.frozen_splits import (
    build_or_load_frozen_cross_species_eval,
    build_or_load_frozen_human_split,
)
from benchmarks.core.metrics import compute_classification_metrics
from benchmarks.core.negative_sampling import sample_partition_negatives
from training.bifm.train_unified_bifm import UnifiedBIFMv2Net
from training.external_validation.run_wp17_cross_species_audit import run_mmseqs_cross_species_search
from training.ppi.train_pim1_v2 import PIM1BilinearSwiGLUNet, _build_sequence_features


def _eval_subset(
    mask: List[int],
    all_pairs: List[Tuple[int, int]],
    all_y: List[int],
    proteins: List[str],
    probs_map: Dict[str, np.ndarray],
    include_block_ci: bool = True,
) -> Dict[str, Any]:
    if len(mask) < 20:
        return {"n": len(mask), "insufficient_samples": True}
    ym = [all_y[i] for i in mask]
    if len(set(ym)) < 2:
        return {"n": len(mask), "single_class": True}
    ba = [proteins[all_pairs[i][0]] for i in mask]
    bb = [proteins[all_pairs[i][1]] for i in mask]
    out: Dict[str, Any] = {"n": len(mask), "n_pos": int(sum(ym)), "n_neg": int(len(ym) - sum(ym))}
    for m_name, arr in probs_map.items():
        pm = arr[mask]
        entry = compute_classification_metrics(ym, pm)
        if include_block_ci:
            entry["pair_ci_95"] = bootstrap_binary_ci(ym, pm, n_resamples=250, seed=42)
            entry["protein_block_ci_95"] = protein_block_bootstrap_ci(ym, pm, ba, bb, n_resamples=250, seed=42)
        out[m_name] = entry
    if include_block_ci and "unified_bifm_v4_seq_only" in probs_map and "unified_bifm_v3_seq_only" in probs_map:
        out["paired_block_delta_v4_vs_v3"] = paired_protein_block_delta(
            ym, probs_map["unified_bifm_v4_seq_only"][mask], probs_map["unified_bifm_v3_seq_only"][mask], ba, bb, n_resamples=250, seed=42
        )
        out["paired_block_delta_v4_vs_pim1_v2"] = paired_protein_block_delta(
            ym, probs_map["unified_bifm_v4_seq_only"][mask], probs_map["pim1_v2_bilinear_swiglu"][mask], ba, bb, n_resamples=250, seed=42
        )
    return out


def main() -> None:
    t0 = time.time()
    frozen_h = build_or_load_frozen_human_split(seed=42)
    cs_frozen = build_or_load_frozen_cross_species_eval(sample_pos=3000, seed=42)
    h_bundle = dataset_loader.load_species_interactome(9606)
    family_map = dataset_loader.load_uniprot_family_map()

    human_train_proteins = [h_bundle.proteins[i] for i in frozen_h["train_nodes"]]
    human_train_upper = {p.upper() for p in human_train_proteins}
    human_train_families: Set[str] = set()
    for p in human_train_proteins:
        human_train_families |= set(family_map.get(p, []))

    # Load checkpoints
    c_v1 = torch.load("models/checkpoints/pim1_siamese_esm2_v1.pt", map_location="cpu", weights_only=True)
    m_v1 = SiamesePairESM2(in_dim=int(c_v1.get("in_dim", 640)), proj_dim=int(c_v1.get("proj_dim", 128)))
    m_v1.load_state_dict(c_v1["model_state_dict"])
    m_v1.eval()
    t_v1 = float(c_v1.get("temperature", 1.0))

    c_v2 = torch.load("models/checkpoints/pim1_v2_ensemble.pt", map_location="cpu", weights_only=True)
    m_swi = PIM1BilinearSwiGLUNet(in_dim=int(c_v2.get("in_dim", 670)), proj_dim=int(c_v2.get("proj_dim", 192)))
    m_swi.load_state_dict(c_v2["swiglu_state_dict"])
    m_swi.eval()
    t_swi = float(c_v2.get("swiglu_temperature", 1.0))

    c_v3 = torch.load("models/checkpoints/unified_bifm_v3.pt", map_location="cpu", weights_only=True)
    m_v3 = UnifiedBIFMv2Net(
        seq_dim=int(c_v3.get("seq_dim", 664)),
        net_dim=int(c_v3.get("net_dim", 64)),
        dom_dim=int(c_v3.get("dom_dim", 80)),
        ctx_dim=int(c_v3.get("ctx_dim", 64)),
    )
    m_v3.load_state_dict(c_v3["model_state_dict"])
    m_v3.eval()
    t_v3 = float(c_v3.get("temperature", 1.0))

    c_v4 = torch.load("models/checkpoints/unified_bifm_v4.pt", map_location="cpu", weights_only=True)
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
    sha_v4 = sha256_file("models/checkpoints/unified_bifm_v4.pt")

    species_configs: List[Tuple[int, str]] = [(10090, "mouse_10090"), (4932, "yeast_4932")]
    if os.path.exists("data/string/processed_fly_string_graph.pt"):
        species_configs.append((7227, "fly_7227"))

    species_reports: Dict[str, Any] = {}
    pred_records: List[Dict[str, Any]] = []

    for taxid, sp_name in species_configs:
        sp_b = dataset_loader.load_species_interactome(taxid)
        mm_audit = run_mmseqs_cross_species_search(
            human_train_proteins, h_bundle.sequences, sp_b.proteins, sp_b.sequences
        )
        hits = mm_audit["best_hits"]
        id_vals = [hits[p]["max_seq_id_pct"] if p in hits else 0.0 for p in sp_b.proteins]
        cov_vals = [hits[p]["qcov"] if p in hits else 0.0 for p in sp_b.proteins]

        homolog_ge30 = {p for p in sp_b.proteins if hits.get(p, {}).get("max_seq_id_pct", 0.0) >= 30.0}
        same_symbol = {p for p in sp_b.proteins if p.upper() in human_train_upper}
        shared_fam = {p for p in sp_b.proteins if (set(family_map.get(p, [])) & human_train_families)}
        excluded_homologs = homolog_ge30 | same_symbol | shared_fam

        if sp_name in cs_frozen["species"]:
            sp_rec = cs_frozen["species"][sp_name]
            pos_e = [tuple(e) for e in sp_rec["positive_edges"]]
            neg_e = [tuple(e) for e in sp_rec["negative_edges"]]
        else:
            rng_sp = np.random.default_rng(42)
            all_pos = list(sp_b.positive_edges)
            idx_sample = rng_sp.choice(len(all_pos), size=min(3000, len(all_pos)), replace=False)
            pos_e = [all_pos[int(i)] for i in sorted(idx_sample)]
            neg_e = sample_partition_negatives(
                pos_e, set(all_pos), list(range(len(sp_b.proteins))), policy="degree_matched_hard", seed=42
            )["negatives"]

        all_pairs = pos_e + neg_e
        all_y = [1] * len(pos_e) + [0] * len(neg_e)

        sp_seq_t, sp_bio, _ = _build_sequence_features(sp_b.proteins, sp_b.sequences, sp_b.embeddings)
        sp_seq_664 = torch.cat([sp_b.embeddings.float(), torch.tensor(sp_bio)], dim=-1)
        u_idx = torch.tensor([a for a, _ in all_pairs], dtype=torch.long)
        v_idx = torch.tensor([b for _, b in all_pairs], dtype=torch.long)

        with torch.no_grad():
            prob_v1 = apply_temperature_scaling(m_v1(sp_b.embeddings[u_idx], sp_b.embeddings[v_idx]).numpy(), t_v1)
            prob_swi = apply_temperature_scaling(m_swi(sp_seq_t[u_idx], sp_seq_t[v_idx]).numpy(), t_swi)
            z_net64 = torch.zeros((len(sp_b.proteins), int(c_v3.get("net_dim", 64))))
            z_dom = torch.zeros((len(sp_b.proteins), int(c_v3.get("dom_dim", 80))))
            z_ctx = torch.zeros((len(sp_b.proteins), int(c_v3.get("ctx_dim", 64))))
            prob_v3 = apply_temperature_scaling(
                m_v3.predict_pair_logits(
                    sp_seq_664[u_idx], z_net64[u_idx], z_dom[u_idx], z_ctx[u_idx],
                    sp_seq_664[v_idx], z_net64[v_idx], z_dom[v_idx], z_ctx[v_idx],
                    drop_net=True, drop_dom=True, drop_ctx=True,
                ).numpy(),
                t_v3,
            )
            z_net128 = torch.zeros((len(all_pairs), int(c_v4.get("net_dim", 128))))
            z_d4 = torch.zeros((len(all_pairs), int(c_v4.get("dom_dim", 80))))
            z_c4 = torch.zeros((len(all_pairs), int(c_v4.get("ctx_dim", 64))))
            out_v4 = m_v4.forward_with_details(
                sp_seq_t[u_idx], z_d4, z_c4, z_net128,
                sp_seq_t[v_idx], z_d4, z_c4, z_net128,
                torch.zeros(len(all_pairs)), torch.zeros(len(all_pairs)), torch.zeros(len(all_pairs)),
            )
            raw_v4_logits = out_v4["fused_logit"].numpy()
            prob_v4 = apply_temperature_scaling(raw_v4_logits, t_v4)

        esm_norm = sp_b.embeddings.numpy()
        esm_norm = esm_norm / (np.linalg.norm(esm_norm, axis=1, keepdims=True) + 1e-8)
        pair_cos = 0.5 * (np.sum(esm_norm[u_idx.numpy()] * esm_norm[v_idx.numpy()], axis=1) + 1.0)
        pair_cons = np.array([0.5 * (id_vals[a] / 100.0 + id_vals[b] / 100.0) for a, b in all_pairs], dtype=np.float64)
        prob_evo = np.clip(0.85 * prob_swi + 0.15 * (0.6 * pair_cos + 0.4 * pair_cons), 1e-4, 1.0 - 1e-4)

        probs_map = {
            "pim1_v1_siamese": prob_v1,
            "pim1_v2_bilinear_swiglu": prob_swi,
            "unified_bifm_v3_seq_only": prob_v3,
            "unified_bifm_v4_seq_only": prob_v4,
            "evo_conservation_blend": prob_evo,
        }

        full_mask = list(range(len(all_pairs)))
        strict_mask = [
            i for i, (a, b) in enumerate(all_pairs)
            if sp_b.proteins[a] not in excluded_homologs and sp_b.proteins[b] not in excluded_homologs
        ]
        strict_set = set(strict_mask)
        low_id_mask = [i for i, (a, b) in enumerate(all_pairs) if max(id_vals[a], id_vals[b]) < 30.0]
        mid_id_mask = [i for i, (a, b) in enumerate(all_pairs) if 30.0 <= max(id_vals[a], id_vals[b]) < 70.0]
        high_id_mask = [i for i, (a, b) in enumerate(all_pairs) if max(id_vals[a], id_vals[b]) >= 70.0]
        high_cov_mask = [i for i, (a, b) in enumerate(all_pairs) if min(cov_vals[a], cov_vals[b]) >= 0.60]
        low_cov_mask = [i for i, (a, b) in enumerate(all_pairs) if min(cov_vals[a], cov_vals[b]) < 0.60]

        for i, (a, b) in enumerate(all_pairs):
            pa, pb = sp_b.proteins[a], sp_b.proteins[b]
            raw_p4 = float(1.0 / (1.0 + np.exp(-np.clip(raw_v4_logits[i], -40.0, 40.0))))
            pred_records.append({
                "pair_id": f"{sp_name}:{pa}__{pb}",
                "protein_a": pa,
                "protein_b": pb,
                "y_true": int(all_y[i]),
                "y_prob": round(float(prob_v4[i]), 6),
                "y_prob_uncalibrated": round(raw_p4, 6),
                "y_prob_v3": round(float(prob_v3[i]), 6),
                "y_prob_pim1_v1": round(float(prob_v1[i]), 6),
                "y_prob_pim1_v2": round(float(prob_swi[i]), 6),
                "model_id": "unified_bifm_v4",
                "checkpoint_sha256": sha_v4,
                "split_name": "strict_orthogroup_disjoint" if i in strict_set else "species_held_out_homologous",
                "split_manifest_sha256": cs_frozen["eval_sha256"],
                "negative_sampling_policy": "degree_matched_hard",
                "max_seq_id_to_human_train_pct": round(float(max(id_vals[a], id_vals[b])), 2),
                "min_alignment_qcov": round(float(min(cov_vals[a], cov_vals[b])), 4),
                "seed": 42,
                "provenance_ref": f"STRING_v12_{sp_name}",
            })

        species_reports[sp_name] = {
            "taxid": taxid,
            "total_proteins": len(sp_b.proteins),
            "mean_max_seq_id_pct": round(float(np.mean(id_vals)), 2),
            "strict_remote_disjoint_proteins": len(sp_b.proteins) - len(excluded_homologs),
            "full_species_cohort": _eval_subset(full_mask, all_pairs, all_y, sp_b.proteins, probs_map, include_block_ci=True),
            "strict_orthogroup_and_homology_disjoint": _eval_subset(strict_mask, all_pairs, all_y, sp_b.proteins, probs_map, include_block_ci=True),
            "evolutionary_strata": {
                "both_lt_30pct_seq_id": _eval_subset(low_id_mask, all_pairs, all_y, sp_b.proteins, probs_map, include_block_ci=False),
                "max_30_to_70pct_seq_id": _eval_subset(mid_id_mask, all_pairs, all_y, sp_b.proteins, probs_map, include_block_ci=False),
                "max_ge_70pct_seq_id": _eval_subset(high_id_mask, all_pairs, all_y, sp_b.proteins, probs_map, include_block_ci=False),
                "high_coverage_ge_0.60": _eval_subset(high_cov_mask, all_pairs, all_y, sp_b.proteins, probs_map, include_block_ci=False),
                "low_coverage_lt_0.60": _eval_subset(low_cov_mask, all_pairs, all_y, sp_b.proteins, probs_map, include_block_ci=False),
            },
        }
        v4_strict = species_reports[sp_name]["strict_orthogroup_and_homology_disjoint"].get("unified_bifm_v4_seq_only", {}).get("auroc")
        v4_full = species_reports[sp_name]["full_species_cohort"]["unified_bifm_v4_seq_only"]["auroc"]
        print(f"[WP-25] {sp_name}: full_v4={v4_full} | strict_remote_v4={v4_strict} (n_strict={len(strict_mask)})", flush=True)

    pred_path, pred_sha, pred_n = write_per_example_predictions("wp25_cross_species_v4_strict", pred_records)
    report = {
        "wp": "WP-25",
        "title": "Cross-Species Generalization Closure: V4 vs V3 vs PIM-1 on Strict Orthogroup-Disjoint & Full Cohorts",
        "frozen_human_split_sha256": frozen_h["split_sha256"],
        "frozen_cross_species_sha256": cs_frozen["eval_sha256"],
        "predictions_path": pred_path,
        "predictions_sha256": pred_sha,
        "prediction_rows": pred_n,
        "species": species_reports,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    os.makedirs("benchmarks/reports", exist_ok=True)
    out_path = "benchmarks/reports/wp25_cross_species_v4_strict.json"
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(report, indent=2) + "\n")

    write_immutable_benchmark_manifest(
        "wp25_cross_species_v4_strict",
        out_path,
        [pred_path],
        ["datasets/manifests/frozen_wp14_human_family_disjoint.json", "datasets/manifests/frozen_wp14_cross_species_eval.json"],
        [
            "models/checkpoints/unified_bifm_v4.pt",
            "models/checkpoints/unified_bifm_v3.pt",
            "models/checkpoints/pim1_v2_ensemble.pt",
            "models/checkpoints/pim1_siamese_esm2_v1.pt",
        ],
        ["datasets/manifests/string_v12_human_2000_manifest.json", "datasets/manifests/string_v12_mouse_1000_manifest.json", "datasets/manifests/string_v12_yeast_1000_manifest.json"],
    )
    print(f"Saved WP-25 report -> {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
