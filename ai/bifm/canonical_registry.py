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
from typing import Any, Dict, List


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
        "model_name": "Unified Multimodal Biological Foundation Model",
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
            "Domain/PTM alignment remains weak until dense Pfam/InterPro contrastive supervision is scaled.",
            "Lacks universal pretraining across structural coordinates and spatial transcriptomics.",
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
}


def compute_sha256_or_none(path: str) -> str | None:
    if not path or not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_canonical_registry_payload() -> Dict[str, Any]:
    """Builds the authoritative runtime + disk registry dictionary with live checkpoint hashes."""
    models_out: Dict[str, Dict[str, Any]] = {}
    for mid, spec in CANONICAL_MODELS_SPEC.items():
        entry = dict(spec)
        entry["checkpoint_sha256"] = compute_sha256_or_none(spec["checkpoint_path"])
        entry["checkpoint_exists"] = entry["checkpoint_sha256"] is not None
        models_out[mid] = entry
    return {
        "registry_version": "2.0.0",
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
    preserving any detailed evaluation fields in existing model cards while
    enforcing canonical `maturity_level`, `status`, `release_approved`, and `checkpoint_sha256`.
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
        card_data.update(
            {
                "model_id": entry["model_id"],
                "model_name": entry["model_name"],
                "version": entry["version"],
                "architecture": entry["architecture"],
                "checkpoint_path": entry["checkpoint_path"],
                "checkpoint_sha256": entry["checkpoint_sha256"],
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
