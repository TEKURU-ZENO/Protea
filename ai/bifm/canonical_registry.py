"""
PROTEA Canonical Model Registry (WP-07 Single Source of Truth)
Unifies `models/registry.json`, `models/model_cards/*.json`, and runtime
`ai/bifm/governance.py` L0-L4 cards into ONE verified registry.

All trained checkpoints begin truthfully at maturity level `L2`
(`status="PROVISIONAL_L2"`, `release_approved=False`) until independent
prospective validation and dual-reviewer sign-off are explicitly recorded.
"""

from __future__ import annotations

import datetime
import hashlib
import json
import os
import subprocess
from typing import Any, Dict, List, Optional


CANONICAL_MODELS_SPEC: Dict[str, Dict[str, Any]] = {
    "graphsage_string_v1": {
        "model_id": "graphsage_string_v1",
        "model_name": "GatedDualSAGE STRING Human Interactome Model",
        "version": "2.1.0",
        "architecture": "GatedDualSAGE (2-layer SAGEConv + ESM-2 gated residual)",
        "checkpoint_path": "models/checkpoints/graphsage_string_v1.pt",
        "dataset": "STRING v12.0 Homo sapiens (2,000 proteins)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"roc_auc": 0.70, "calibration_ece_max": 0.15},
        "measured_metrics": {
            "random_split_roc_auc": 0.9854,
            "cold_start_inductive_roc_auc": 0.7010,
            "mouse_cross_species_roc_auc": 0.7155,
            "yeast_cross_species_roc_auc": 0.6742,
        },
        "known_limitations": [
            "Full-graph topology gives 0.9854 transductive AUROC on random edge split, "
            "dropping to 0.7010 on strict unseen cold-start nodes; unsuitable as standalone clinical diagnostic.",
            "Trained on physical STRING subscores >= 700; not calibrated for tissue-specific affinities.",
        ],
    },
    "unified_bifm_v1": {
        "model_id": "unified_bifm_v1",
        "model_name": "Unified Multimodal Biological Foundation Model (v1/v2 Baseline Alias)",
        "version": "2.0.0",
        "architecture": "UnifiedBIFMv2Net_LeakageFree (Cross-Attention over Seq/TrainGraph/Domain/HPA)",
        "checkpoint_path": "models/checkpoints/unified_bifm_v1.pt",
        "dataset": "STRING v12.0 + UniProtKB + HPA (Family-Disjoint)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"roc_auc": 0.75, "calibration_ece_max": 0.15},
        "measured_metrics": {
            "multimodal_auroc": 0.8067,
            "missing_interactome_dropout_auroc": 0.8036,
            "leakage_invariance_max_abs_diff": 0.0,
        },
        "known_limitations": [
            "Baseline v2 checkpoint preserved for historical comparison; superseded by immutable unified_bifm_v3.",
            "Lacks universal pretraining across structural coordinates and spatial transcriptomics.",
        ],
    },
    "unified_bifm_v3": {
        "model_id": "unified_bifm_v3",
        "model_name": "Unified Multimodal Biological Foundation Model v3 (80-d Domain/PTM Aligned)",
        "version": "3.0.0",
        "architecture": "UnifiedBIFMv3Net_LeakageFree (Cross-Attention + 80-d Pfam/InterPro/SLiM/PTM InfoNCE)",
        "checkpoint_path": "models/checkpoints/unified_bifm_v3.pt",
        "dataset": "STRING v12.0 + UniProtKB + HPA (Frozen WP-14 Family-Disjoint)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"roc_auc": 0.75, "calibration_ece_max": 0.15},
        "measured_metrics": {
            "multimodal_auroc": 0.7857,
            "missing_interactome_dropout_auroc": 0.7819,
            "seq_to_uniprot_domain_ptm_recall_at_10": 0.1320,
            "mouse_sequence_only_zero_shot_auroc": 0.7844,
            "leakage_invariance_max_abs_diff": 7.15e-07,
        },
        "known_limitations": [
            "Trails SimpleConcatMLP (0.9010) and Siamese ESM-2 (0.8412) on human family-disjoint PPI due to multi-objective regularization.",
            "BioPlex 3.0 external AP-MS zero-shot AUROC is 0.5919 (ECE 0.2144); requires calibration & specialist-expert routing (WP-19).",
        ],
    },
    "pim1_siamese_esm2_v1": {
        "model_id": "pim1_siamese_esm2_v1",
        "model_name": "PIM-1 Sequence-Only Siamese ESM-2 Pair Predictor",
        "version": "1.0.0",
        "architecture": "SiamesePairESM2 (640 -> 256 -> 128 + Hadamard/Diff/Mean MLP)",
        "checkpoint_path": "models/checkpoints/pim1_siamese_esm2_v1.pt",
        "dataset": "STRING v12.0 Human (Sequence-Cluster Disjoint + Degree-Matched Negatives)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"roc_auc": 0.75, "calibration_ece_max": 0.15},
        "measured_metrics": {
            "family_disjoint_auroc": 0.8412,
            "mouse_zero_shot_auroc": 0.7389,
            "yeast_zero_shot_auroc": 0.7222,
        },
        "known_limitations": [
            "Sequence-only; insensitive to tissue expression, subcellular co-localization, or PTM state.",
            "Cross-species zero-shot performance decreases across distant orthologs (Mouse/Yeast).",
        ],
    },
    "pim1_cross_attn_v1": {
        "model_id": "pim1_cross_attn_v1",
        "model_name": "PIM-1 Cross-Attention ESM-2 Pair Predictor",
        "version": "1.0.0",
        "architecture": "CrossAttentionPairNet (ESM-2 multi-head cross-attention + MLP)",
        "checkpoint_path": "models/checkpoints/pim1_cross_attn_v1.pt",
        "dataset": "STRING v12.0 Human (Sequence-Cluster Disjoint)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"roc_auc": 0.70, "calibration_ece_max": 0.18},
        "measured_metrics": {"family_disjoint_auroc": 0.8180},
        "known_limitations": [
            "Secondary sequence-pair model with higher parameter variance than SiamesePairESM2.",
        ],
    },
    "pim5_affinity_v1": {
        "model_id": "pim5_affinity_v1",
        "model_name": "PIM-5 Binding DeltaG Affinity Predictor",
        "version": "1.0.0",
        "architecture": "PIM5AffinityNet (Residual MLP over SKEMPI 2.0 interface biophysics)",
        "checkpoint_path": "models/checkpoints/pim5_affinity_v1.pt",
        "dataset": "SKEMPI 2.0 (PDB-Disjoint)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"pearson_r": 0.45, "rmse_max": 2.5},
        "measured_metrics": {"pdb_disjoint_deltaG_pearson_r": 0.5692},
        "known_limitations": [
            "Assay heterogeneity (SPR, ITC, fluorescence) introduces systemic measurement noise.",
            "Binary PPI confidence scores must never be algebraically converted into Kd values.",
        ],
    },
    "pim7_rewiring_v1": {
        "model_id": "pim7_rewiring_v1",
        "model_name": "PIM-7 Mutation DeltaDeltaG & Rewiring Predictor",
        "version": "1.0.0",
        "architecture": "PIM7MutationRewiringNet (Residual DeltaDeltaG MLP)",
        "checkpoint_path": "models/checkpoints/pim7_rewiring_v1.pt",
        "dataset": "SKEMPI 2.0 (PDB-Disjoint & Hold-out Proteins)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"pearson_r": 0.40, "sign_accuracy": 0.65},
        "measured_metrics": {"pdb_disjoint_ddg_pearson_r": 0.5175},
        "known_limitations": [
            "Under-predicts rare gain-of-affinity stabilizing mutations (class imbalance toward destabilizing).",
            "Does not perform explicit side-chain rotamer repacking or free-energy perturbation.",
        ],
    },
    "caie_context_mlp_v2": {
        "model_id": "caie_context_mlp_v2",
        "model_name": "CAIE v2 Context-Conditioned Interaction MLP",
        "version": "2.0.0",
        "architecture": "ContextConditionedInteractionMLP (HPA Tissue RNA + Subcell IF + STRING escore)",
        "checkpoint_path": "models/checkpoints/caie_context_mlp_v2.pt",
        "dataset": "HPA Tissue & Subcellular Atlas + STRING escore",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"roc_auc": 0.70, "calibration_ece_max": 0.15},
        "measured_metrics": {
            "protein_disjoint_auroc": 0.7429,
            "heldout_tissue_disjoint_auroc": 0.7521,
        },
        "known_limitations": [
            "RNA tissue abundance is an imperfect proxy for active protein complex stoichiometry.",
        ],
    },
    "sbi_temporal_v1": {
        "model_id": "sbi_temporal_v1",
        "model_name": "SBI Temporal MAPK Trajectory Transition Model",
        "version": "1.0.0",
        "architecture": "TemporalStateTransitionNet (Residual neural state-space ODE surrogate)",
        "checkpoint_path": "models/checkpoints/sbi_temporal_v1.pt",
        "dataset": "BioModels BIOMD0000000010 (Kholodenko 2000)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"trajectory_r2": 0.70},
        "measured_metrics": {"biomd10_heldout_r2": 0.8599},
        "known_limitations": [
            "Evaluated on deterministic MAPK oscillator kinetics; requires experimental phospho-proteomics validation.",
        ],
    },
    "unified_bifm_v4": {
        "model_id": "unified_bifm_v4",
        "model_name": "Unified Multimodal Biological Foundation Model v4 (Evidence-Gated MoE)",
        "version": "4.0.0",
        "architecture": "UnifiedBIFMv4MoENet_EvidenceGated (Sequence SwiGLU + Domain + HPA Context + Relational Graph Experts)",
        "checkpoint_path": "models/checkpoints/unified_bifm_v4.pt",
        "dataset": "STRING v12.0 + UniProtKB + HPA (Frozen WP-14 Family-Disjoint)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"roc_auc": 0.80, "calibration_ece_max": 0.08},
        "measured_metrics": {
            "human_family_disjoint_multimodal_auroc_3seed_mean": 0.8792,
            "human_family_disjoint_seed42_auroc": 0.8839,
            "human_family_disjoint_ece_3seed_mean": 0.0351,
            "bioplex_293t_zero_shot_auroc": 0.6379,
            "bioplex_hct116_zero_shot_auroc": 0.6684,
            "mouse_sequence_only_zero_shot_auroc": 0.8738,
            "yeast_sequence_only_zero_shot_auroc": 0.7422,
            "leakage_invariance_max_abs_diff": 7.15e-07,
        },
        "known_limitations": [
            "Unadjusted BioPlex AP-MS zero-shot probabilities show probability calibration drift (ECE 0.18-0.21) before domain Platt recalibration (ECE 0.027-0.033).",
            "Relational Graph expert is gated to zero weight on cold-start proteins lacking training interactome neighbors.",
        ],
    },
    "pim1_v2_ensemble": {
        "model_id": "pim1_v2_ensemble",
        "model_name": "PIM-1 v2 Sequence-Only Bilinear SwiGLU + CrossAttn + XGBoost Meta-Ensemble",
        "version": "2.0.0",
        "architecture": "PIM1v2_BilinearSwiGLU_CrossAttn_MetaEnsemble",
        "checkpoint_path": "models/checkpoints/pim1_v2_ensemble.pt",
        "dataset": "STRING v12.0 Human Pure Sequence (Frozen WP-14 Family-Disjoint)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"roc_auc": 0.78, "calibration_ece_max": 0.08},
        "measured_metrics": {
            "human_family_disjoint_auroc_3seed_mean": 0.8216,
            "human_family_disjoint_ece_3seed_mean": 0.0320,
            "bioplex_293t_swiglu_zero_shot_auroc": 0.5984,
            "yeast_swiglu_zero_shot_auroc": 0.7421,
        },
        "known_limitations": [
            "Sequence-only; cannot capture tissue-specific or cell-line-dependent interaction modulation without context inputs.",
        ],
    },
    "saii_v2_egnn": {
        "model_id": "saii_v2_egnn",
        "model_name": "SAII v2 SE(3)-Invariant Interface Residue EGNN DockQ Scorer",
        "version": "2.0.0",
        "architecture": "InterfaceEGNNDockQScorer_SE3Invariant (3-layer radial E(n)-equivariant GNN)",
        "checkpoint_path": "models/checkpoints/saii_v2_egnn.pt",
        "dataset": "Benchmark 5.5 15 Bound/Unbound Experimental Complexes (Structural-Family-Disjoint)",
        "maturity_level": "L2",
        "status": "PROVISIONAL_L2",
        "release_approved": False,
        "required_minimum_metrics": {"se3_invariance_max_diff": 1e-4},
        "measured_metrics": {
            "heldout_family_mean_spearman_dockq": 0.4683,
            "heldout_family_top5_best_dockq": 0.6893,
            "heldout_family_hybrid_top5_dockq": 0.6978,
            "se3_invariance_max_abs_diff": 0.0,
        },
        "known_limitations": [
            "Top-1 pose selection (0.3046 DockQ) trails explicit steric-clash physics energy (0.5943) unless paired with steric clash filtering.",
        ],
    },
}


def compute_sha256_or_none(path: str) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_checkpoint_provenance(path: str) -> Dict[str, Any]:
    try:
        import torch

        if path and os.path.exists(path):
            c = torch.load(path, map_location="cpu", weights_only=True)
            if isinstance(c, dict):
                return c
    except Exception:
        pass
    return {}


def _git_last_commit_for_path(path: str) -> str:
    try:
        if path and os.path.exists(path):
            out = subprocess.check_output(
                ["git", "log", "-n", "1", "--format=%H", "--", path],
                stderr=subprocess.DEVNULL,
                text=True,
            ).strip()
            if out:
                return out
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except Exception:
        return "uncommitted_workspace"


def _load_manifest_sha(path: str) -> Optional[str]:
    if not path or not os.path.exists(path):
        return None
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        return str(data.get("file_sha256") or data.get("split_sha256") or compute_sha256_or_none(path))
    except Exception:
        return compute_sha256_or_none(path)


def _load_matching_training_run(mid: str, ckpt_sha: Optional[str], runs_dir: str = "models/provenance/runs") -> Optional[Dict[str, Any]]:
    if not os.path.isdir(runs_dir):
        return None
    matches: List[Dict[str, Any]] = []
    for fname in sorted(os.listdir(runs_dir)):
        if not fname.endswith(".json"):
            continue
        fpath = os.path.join(runs_dir, fname)
        try:
            with open(fpath, "r", encoding="utf-8") as f:
                rec = json.load(f)
            if rec.get("model_id") != mid:
                continue
            rec_sha = rec.get("checkpoint", {}).get("sha256")
            if ckpt_sha and rec_sha == ckpt_sha:
                matches.append(rec)
        except Exception:
            continue
    if not matches:
        return None
    matches.sort(key=lambda r: r.get("recorded_at_utc", ""))
    return matches[-1]


def _resolve_provenance_hashes(
    mid: str,
    spec: Dict[str, Any],
    ckpt_meta: Dict[str, Any],
    ckpt_sha: Optional[str] = None,
) -> Dict[str, Any]:
    run_rec = _load_matching_training_run(mid, ckpt_sha)
    if run_rec is not None:
        return {
            "training_run_id": run_rec["run_id"],
            "training_script": run_rec.get("training_script"),
            "config_sha256": run_rec.get("config_sha256"),
            "provenance_classification": run_rec.get("classification", "reproducible_with_limitations"),
            "dataset_manifest_sha256": str(run_rec.get("dataset_manifest_sha256") or "unavailable"),
            "split_manifest_sha256": str(run_rec.get("split_manifest_sha256") or "unavailable"),
            "training_commit_sha": str(run_rec.get("training_commit_sha") or "unavailable"),
        }

    dataset_sha = (
        ckpt_meta.get("dataset_manifest_sha256")
        or spec.get("dataset_manifest_sha256")
        or _load_manifest_sha("datasets/manifests/string_v12_human_2000_manifest.json")
        or compute_sha256_or_none("datasets/provenance/external_sources_manifest.json")
        or "unavailable"
    )
    if mid in ("pim5_affinity_v1", "pim7_rewiring_v1", "saii_v2_egnn"):
        dataset_sha = compute_sha256_or_none("datasets/provenance/external_sources_manifest.json") or dataset_sha
    elif mid in ("caie_context_mlp_v2", "sbi_temporal_v1"):
        dataset_sha = compute_sha256_or_none("datasets/provenance/external_sources_manifest.json") or dataset_sha

    split_sha = (
        ckpt_meta.get("split_sha256")
        or ckpt_meta.get("frozen_split_sha256")
        or spec.get("split_manifest_sha256")
        or _load_manifest_sha("datasets/manifests/frozen_wp14_human_family_disjoint.json")
        or "unavailable"
    )
    if mid in ("pim5_affinity_v1", "pim7_rewiring_v1"):
        split_sha = compute_sha256_or_none("benchmarks/reports/wp08_independent_biological_validation.json") or split_sha
    elif mid == "saii_v2_egnn":
        split_sha = compute_sha256_or_none("benchmarks/reports/wp18_saii_v2_structure.json") or split_sha
    elif mid in ("caie_context_mlp_v2", "sbi_temporal_v1"):
        split_sha = compute_sha256_or_none("benchmarks/reports/phase5_6_7_caie_sbi_cpie.json") or split_sha

    commit_sha = str(ckpt_meta.get("git_commit_sha") or "unrecorded_pre_wp33")
    return {
        "training_run_id": None,
        "training_script": None,
        "config_sha256": None,
        "provenance_classification": "unavailable_or_unverified",
        "dataset_manifest_sha256": str(dataset_sha),
        "split_manifest_sha256": str(split_sha),
        "training_commit_sha": commit_sha,
    }


def build_canonical_registry_payload() -> Dict[str, Any]:
    """
    Builds the authoritative runtime + disk registry dictionary directly from
    checkpoint artifacts, verifying unique checkpoint SHA-256 identity per model_id
    and populating split/dataset/commit provenance hashes.
    """
    models_out: Dict[str, Dict[str, Any]] = {}
    seen_shas: Dict[str, str] = {}
    for mid, spec in CANONICAL_MODELS_SPEC.items():
        entry = dict(spec)
        ckpt_path = spec["checkpoint_path"]
        ckpt_sha = compute_sha256_or_none(ckpt_path)
        entry["checkpoint_sha256"] = ckpt_sha
        entry["checkpoint_exists"] = ckpt_sha is not None
        if ckpt_sha:
            if ckpt_sha in seen_shas:
                raise ValueError(
                    f"Checkpoint SHA-256 collision detected between '{mid}' and '{seen_shas[ckpt_sha]}': {ckpt_sha}"
                )
            seen_shas[ckpt_sha] = mid
        ckpt_meta = _read_checkpoint_provenance(ckpt_path)
        if ckpt_meta.get("architecture"):
            entry["architecture"] = str(ckpt_meta["architecture"])
        prov = _resolve_provenance_hashes(mid, spec, ckpt_meta, ckpt_sha=ckpt_sha)
        entry.update(prov)
        models_out[mid] = entry
    return {
        "registry_version": "2.1.0",
        "canonical_source": "ai/bifm/canonical_registry.py",
        "updated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "models": models_out,
    }


def sync_canonical_registry_files(
    registry_path: str = "models/registry.json",
    cards_dir: str = "models/model_cards",
) -> Dict[str, Any]:
    """
    Synchronizes `models/registry.json` and `models/model_cards/*.json`
    from actual checkpoint artifacts without clobbering newer model-card versions or metrics.
    """
    payload = build_canonical_registry_payload()
    os.makedirs(os.path.dirname(registry_path), exist_ok=True)
    os.makedirs(cards_dir, exist_ok=True)

    with open(registry_path, "w", encoding="utf-8", newline="\n") as rf:
        rf.write(json.dumps(payload, indent=2) + "\n")

    written_cards: List[str] = []
    for mid, entry in payload["models"].items():
        card_path = os.path.join(cards_dir, f"{mid}.json")
        card_data: Dict[str, Any] = {}
        if os.path.exists(card_path):
            try:
                with open(card_path, "r", encoding="utf-8") as cf:
                    card_data = json.load(cf)
            except Exception:
                card_data = {}
        # Preserve higher card version/architecture if artifact card is newer than static spec
        existing_ver = str(card_data.get("version", ""))
        use_existing_meta = bool(existing_ver and existing_ver > entry["version"])
        card_data.update(
            {
                "model_id": entry["model_id"],
                "model_name": card_data.get("model_name", entry["model_name"]),
                "version": existing_ver if use_existing_meta else entry["version"],
                "architecture": card_data.get("architecture_name", entry["architecture"]) if use_existing_meta else entry["architecture"],
                "checkpoint_path": entry["checkpoint_path"],
                "checkpoint_sha256": entry["checkpoint_sha256"],
                "training_run_id": entry.get("training_run_id") or card_data.get("training_run_id"),
                "training_script": entry.get("training_script") or card_data.get("training_script"),
                "config_sha256": entry.get("config_sha256") or card_data.get("config_sha256"),
                "provenance_classification": entry.get("provenance_classification") or card_data.get("provenance_classification"),
                "split_manifest_sha256": entry.get("split_manifest_sha256") or card_data.get("split_manifest_sha256"),
                "training_commit_sha": entry.get("training_commit_sha") or card_data.get("training_commit_sha"),
                "dataset_manifest_sha256": entry.get("dataset_manifest_sha256") or card_data.get("dataset_manifest_sha256"),
                "training_dataset": entry["dataset"],
                "maturity_level": entry["maturity_level"],
                "status": entry["status"],
                "release_approved": entry["release_approved"],
                "known_limitations": entry["known_limitations"],
                "canonical_registry_version": payload["registry_version"],
            }
        )
        if "metrics" not in card_data:
            card_data["metrics"] = dict(entry["measured_metrics"])
        with open(card_path, "w", encoding="utf-8", newline="\n") as cf:
            cf.write(json.dumps(card_data, indent=2) + "\n")
        written_cards.append(card_path)

    return {"registry_path": registry_path, "model_count": len(payload["models"]), "cards": written_cards}


if __name__ == "__main__":
    res = sync_canonical_registry_files()
    print(json.dumps(res, indent=2))
