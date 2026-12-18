"""
PROTEA Section 12 & 13 — Durable Model Governance & Maturity Registry (L0-L4)
Enforces explicit L0-L4 maturity tiers, durable SQLite audit trail with reviewer/timestamp/
checkpoint/dataset/benchmark manifests, synthetic-benchmark promotion blocks, and rollback.
"""

from __future__ import annotations

import datetime
import hashlib
import os
import sqlite3
import uuid
from typing import Any, Dict, List, Optional

from packages.biological_contracts import MaturityLevel, ModelCardGovernance


def _sha256_file_if_exists(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class ModelGovernanceRegistry:
    """Durable SQLite-backed governance catalog enforcing L0-L4 promotion & rollback."""

    def __init__(self, db_path: str = "data/artifacts/governance_ledger.db"):
        self.db_path = db_path
        ckpt_sha = _sha256_file_if_exists("models/checkpoints/graphsage_string_v1.pt") or "checkpoint_unavailable"
        pim1_sha = _sha256_file_if_exists("models/checkpoints/pim1_siamese_esm2_v1.pt") or "checkpoint_unavailable"
        caie2_sha = _sha256_file_if_exists("models/checkpoints/caie_context_mlp_v2.pt") or "checkpoint_unavailable"
        ubifm_sha = _sha256_file_if_exists("models/checkpoints/unified_bifm_v1.pt") or "checkpoint_unavailable"
        self._cards: Dict[str, ModelCardGovernance] = {
            "graphsage_string_v1": ModelCardGovernance(
                model_id="graphsage_string_v1",
                version="2.1.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Research interactome candidate prioritization within 2,000-protein STRING subgraph or inductive ESM-2 inputs.",
                checkpoint_sha256=ckpt_sha,
                supported_input_domain="Homo sapiens STRING v12 physical subgraph (2,000 proteins) & 640-dim ESM-2 vectors.",
                unsupported_input_domain="Quantitative binding affinity K_D, wet-lab causality claims, or clinical diagnosis.",
                calibration_status="temperature_scaling_val_fitted (T=1.1611, ECE=0.0097)",
                uncertainty_method="Validation-fitted Temperature Scaling + neighbor disagreement epistemic score",
                known_failure_modes=[
                    "Assay-bias in curated STRING edges vs cold-start dark proteins",
                    "Physical vs functional subtype probabilities are not independently trained",
                ],
                release_approved=False,
            ),
            "pim1_siamese_esm2_v1": ModelCardGovernance(
                model_id="pim1_siamese_esm2_v1",
                version="1.0.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Cold-start sequence-only physical PPI candidate scoring across human, mouse, and yeast proteins.",
                checkpoint_sha256=pim1_sha,
                supported_input_domain="Pairs of 640-dim ESM-2 protein representations evaluated under sequence_cluster_disjoint splits.",
                unsupported_input_domain="Quantitative binding affinity K_D or sub-residue docking geometry.",
                calibration_status="temperature_scaling_val_fitted (T=1.3724, ECE=0.0229)",
                uncertainty_method="Validation-fitted Temperature Scaling + 95% bootstrap AUROC CI [0.7667, 0.7979]",
                known_failure_modes=["Cold-start accuracy drops relative to transductive graph hubs without interactome neighborhood"],
                release_approved=False,
            ),
            "caie_context_mlp_v2": ModelCardGovernance(
                model_id="caie_context_mlp_v2",
                version="2.0.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Context-conditioned experimental PPI filtering across co-expression/localization signals.",
                checkpoint_sha256=caie2_sha,
                supported_input_domain="ESM-2 protein pairs + STRING sub-evidence/compartment context descriptors.",
                unsupported_input_domain="Unseen clinical biopsies lacking expression measurements.",
                calibration_status="temperature_scaling_val_fitted (T=2.2077, ECE=0.0487)",
                uncertainty_method="Validation Temperature Scaling + context-blind ablation gap tracking",
                known_failure_modes=["Trained on STRING sub-evidence channels rather than primary clinical proteomics cohorts"],
                release_approved=False,
            ),
            "unified_bifm_v1": ModelCardGovernance(
                model_id="unified_bifm_v1",
                version="1.0.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Multimodal sequence-interactome representation, cross-modal retrieval, and missing-modality PPI inference.",
                checkpoint_sha256=ubifm_sha,
                supported_input_domain="Aligned 640-dim ESM-2 + 24-dim biochemical + 64-dim GatedDualSAGE representations (supports missing interactome).",
                unsupported_input_domain="Replacement of specialist GatedDualSAGE on transductive links or wet-lab proof.",
                calibration_status="temperature_scaling_val_fitted (T=2.7843, ECE=0.0654)",
                uncertainty_method="25% modality-dropout robustness + InfoNCE retrieval calibration",
                known_failure_modes=["Transductive static PPI still led by specialist GatedDualSAGE (0.9867 vs 0.9456 multimodal disjoint)"],
                release_approved=False,
            ),
            "caie_context_interactome_v1": ModelCardGovernance(
                model_id="caie_context_interactome_v1",
                version="1.0.0",
                maturity_level=MaturityLevel.L1_TECHNICALLY_VERIFIED,
                permitted_use="Rule-based context-conditioned hypothesis prototype (requires tissue-disjoint dataset before L2+).",
                checkpoint_sha256="rule_engine_no_learned_weights",
                supported_input_domain="Structured ContextRecord queries over curated signaling genes.",
                unsupported_input_domain="Quantitative patient stratification or tissue-disjoint empirical claims.",
                calibration_status="uncalibrated_rule_overlay",
                uncertainty_method="Missing context-dimension uncertainty penalty",
                known_failure_modes=["Context factors are biological prior multipliers rather than learned parameters"],
                release_approved=False,
            ),
            "unified_bifm_fusion_v2": ModelCardGovernance(
                model_id="unified_bifm_fusion_v2",
                version="2.0.0",
                maturity_level=MaturityLevel.L0_PROTOTYPE,
                permitted_use="Untrained cross-modal shared/private fusion architecture prototype; specialist GatedDualSAGE remains active.",
                checkpoint_sha256="untrained_fixed_seed_42",
                supported_input_domain="Aligned biochemical (24d) + interactome (64d) + SHA-256 context (8d) tensors.",
                unsupported_input_domain="Production link prediction or downstream clinical/biological claims.",
                calibration_status="Requires large-corpus training and task-head calibration prior to L2/L3 promotion",
                uncertainty_method="Modality-dropout variance & specialist baseline comparison",
                known_failure_modes=["Architecture prototype only; not trained on large multimodal biological corpus"],
                release_approved=False,
            ),
        }
        self._init_db()
        self._sync_from_db()

    def _connect(self) -> sqlite3.Connection:
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._connect() as conn:
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS governance_state (
                    model_id TEXT PRIMARY KEY,
                    maturity_level TEXT NOT NULL,
                    release_approved INTEGER NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS governance_events (
                    event_id TEXT PRIMARY KEY,
                    model_id TEXT NOT NULL,
                    action TEXT NOT NULL,
                    previous_level TEXT NOT NULL,
                    new_level TEXT NOT NULL,
                    approved_by TEXT NOT NULL,
                    reviewer_role TEXT NOT NULL,
                    rationale TEXT NOT NULL,
                    evidence_tier TEXT NOT NULL,
                    checkpoint_sha256 TEXT NOT NULL,
                    dataset_version TEXT NOT NULL,
                    benchmark_version TEXT NOT NULL,
                    created_at TEXT NOT NULL
                )
                """
            )

    def _sync_from_db(self) -> None:
        with self._connect() as conn:
            rows = conn.execute("SELECT model_id, maturity_level, release_approved FROM governance_state").fetchall()
            for r in rows:
                mid = r["model_id"]
                if mid in self._cards:
                    self._cards[mid].maturity_level = MaturityLevel(r["maturity_level"])
                    self._cards[mid].release_approved = bool(r["release_approved"])

    def list_cards(self) -> List[Dict[str, Any]]:
        self._sync_from_db()
        return [c.model_dump() for c in self._cards.values()]

    def list_audit_events(self, model_id: Optional[str] = None, limit: int = 50) -> List[Dict[str, Any]]:
        with self._connect() as conn:
            if model_id:
                rows = conn.execute(
                    "SELECT * FROM governance_events WHERE model_id = ? ORDER BY created_at DESC LIMIT ?",
                    (model_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM governance_events ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def promote_maturity(
        self,
        model_id: str,
        target_level: MaturityLevel,
        approved_by: str,
        rationale: str,
        reviewer_role: str = "scientific_reviewer",
        evidence_tier: str = "prototype_engineering_benchmark",
        dataset_version: str = "",
        benchmark_version: str = "",
        checkpoint_sha256: Optional[str] = None,
    ) -> Dict[str, Any]:
        if model_id not in self._cards:
            raise KeyError(f"Model '{model_id}' not registered in governance catalog.")
        if not approved_by.strip() or not rationale.strip():
            raise ValueError("Authenticated reviewer identity and rationale are required.")

        card = self._cards[model_id]
        prev_level = card.maturity_level

        # Section 13: Never promote synthetic/prototype-only benchmarks into L2+ or L3+
        if target_level in (
            MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            MaturityLevel.L4_PRODUCTION_RELEASED,
        ) and evidence_tier.lower() in ("synthetic", "prototype", "prototype_engineering_benchmark"):
            raise ValueError(
                f"Cannot promote '{model_id}' to {target_level.value} using '{evidence_tier}' evidence; "
                "independent empirical dataset benchmarks are required."
            )

        # Calibration & artifact hash gate for L3/L4
        if target_level in (
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            MaturityLevel.L4_PRODUCTION_RELEASED,
        ):
            cal_lower = card.calibration_status.lower()
            if "uncalibrated" in cal_lower or "requires" in cal_lower:
                raise ValueError(f"Cannot promote uncalibrated model '{model_id}' to {target_level.value}.")
            effective_sha = checkpoint_sha256 or card.checkpoint_sha256 or ""
            if not effective_sha or "unavailable" in effective_sha or "untrained" in effective_sha:
                raise ValueError(f"Valid trained checkpoint SHA-256 required for {target_level.value} promotion.")
            if not dataset_version.strip() or not benchmark_version.strip():
                raise ValueError("Both dataset_version and benchmark_version manifests are required for L3/L4 promotion.")

        card.maturity_level = target_level
        card.release_approved = target_level in (
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            MaturityLevel.L4_PRODUCTION_RELEASED,
        )
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        event_id = f"gov-{uuid.uuid4().hex[:12]}"
        effective_sha = checkpoint_sha256 or card.checkpoint_sha256 or ""

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO governance_state (model_id, maturity_level, release_approved, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    maturity_level = excluded.maturity_level,
                    release_approved = excluded.release_approved,
                    updated_at = excluded.updated_at
                """,
                (model_id, card.maturity_level.value, int(card.release_approved), now),
            )
            conn.execute(
                """
                INSERT INTO governance_events (
                    event_id, model_id, action, previous_level, new_level, approved_by,
                    reviewer_role, rationale, evidence_tier, checkpoint_sha256,
                    dataset_version, benchmark_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    model_id,
                    "PROMOTE",
                    prev_level.value,
                    card.maturity_level.value,
                    approved_by.strip(),
                    reviewer_role.strip(),
                    rationale.strip(),
                    evidence_tier,
                    effective_sha,
                    dataset_version,
                    benchmark_version,
                    now,
                ),
            )
        return {
            "event_id": event_id,
            "model_id": model_id,
            "previous_maturity": prev_level.value,
            "new_maturity": card.maturity_level.value,
            "release_approved": card.release_approved,
            "approved_by": approved_by.strip(),
            "created_at": now,
        }

    def rollback_maturity(self, model_id: str, approved_by: str, rationale: str) -> Dict[str, Any]:
        if model_id not in self._cards:
            raise KeyError(f"Model '{model_id}' not registered in governance catalog.")
        if not approved_by.strip() or not rationale.strip():
            raise ValueError("Reviewer identity and rationale required for rollback.")

        events = self.list_audit_events(model_id=model_id, limit=1)
        if not events:
            raise ValueError(f"No prior promotion history exists to rollback for '{model_id}'.")

        latest = events[0]
        target_level = MaturityLevel(latest["previous_level"])
        card = self._cards[model_id]
        prev_level = card.maturity_level
        card.maturity_level = target_level
        card.release_approved = target_level in (
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            MaturityLevel.L4_PRODUCTION_RELEASED,
        )
        now = datetime.datetime.now(datetime.timezone.utc).isoformat()
        event_id = f"gov-{uuid.uuid4().hex[:12]}"

        with self._connect() as conn:
            conn.execute(
                """
                INSERT INTO governance_state (model_id, maturity_level, release_approved, updated_at)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(model_id) DO UPDATE SET
                    maturity_level = excluded.maturity_level,
                    release_approved = excluded.release_approved,
                    updated_at = excluded.updated_at
                """,
                (model_id, card.maturity_level.value, int(card.release_approved), now),
            )
            conn.execute(
                """
                INSERT INTO governance_events (
                    event_id, model_id, action, previous_level, new_level, approved_by,
                    reviewer_role, rationale, evidence_tier, checkpoint_sha256,
                    dataset_version, benchmark_version, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    event_id,
                    model_id,
                    "ROLLBACK",
                    prev_level.value,
                    card.maturity_level.value,
                    approved_by.strip(),
                    "release_engineer",
                    rationale.strip(),
                    latest["evidence_tier"],
                    latest["checkpoint_sha256"],
                    latest["dataset_version"],
                    latest["benchmark_version"],
                    now,
                ),
            )
        return {
            "event_id": event_id,
            "model_id": model_id,
            "rolled_back_from": prev_level.value,
            "restored_maturity": card.maturity_level.value,
            "approved_by": approved_by.strip(),
            "created_at": now,
        }


governance_registry = ModelGovernanceRegistry()
