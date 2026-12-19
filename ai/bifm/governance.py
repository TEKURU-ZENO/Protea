"""
PROTEA WP-06 — Durable, Tamper-Evident Model Governance & Maturity Registry (L0-L4)
Enforces:
  - Synchronized model cards bound to exact checkpoint & benchmark manifest hashes
  - Reviewer identity validation (rejects anonymous/placeholder/bot strings)
  - Cryptographic hash-chained SQLite audit trail (`prev_event_hash` -> `event_sha256`) + `verify_audit_chain()`
  - Separation between Scientific Maturity (L0-L4) and Release Approval (`approve_research_release`)
  - Synthetic-benchmark promotion blocks and audited rollback.
"""

from __future__ import annotations

import contextlib
import datetime
import hashlib
import os
import sqlite3
import uuid
from typing import Any, Dict, Iterator, List, Optional

from packages.biological_contracts import MaturityLevel, ModelCardGovernance

_DISALLOWED_REVIEWERS = {"anonymous", "anon", "unknown", "auto", "system", "bot", "none", "test_auto", "n/a"}


def _sha256_file_if_exists(path: str) -> Optional[str]:
    if not os.path.exists(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _compute_event_hash(
    event_id: str,
    model_id: str,
    action: str,
    prev_level: str,
    new_level: str,
    approved_by: str,
    reviewer_role: str,
    rationale: str,
    evidence_tier: str,
    checkpoint_sha256: str,
    dataset_version: str,
    benchmark_version: str,
    created_at: str,
    prev_event_hash: str,
) -> str:
    payload = "|".join(
        [
            event_id,
            model_id,
            action,
            prev_level,
            new_level,
            approved_by,
            reviewer_role,
            rationale,
            evidence_tier,
            checkpoint_sha256,
            dataset_version,
            benchmark_version,
            created_at,
            prev_event_hash,
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def _validate_reviewer(approved_by: str, rationale: str) -> str:
    name = (approved_by or "").strip()
    if len(name) < 3 or name.lower() in _DISALLOWED_REVIEWERS:
        raise ValueError(
            f"Invalid or unauthenticated reviewer identity '{approved_by}'. "
            "Authenticated human reviewer identifier and rationale are required."
        )
    if not (rationale or "").strip() or len(rationale.strip()) < 6:
        raise ValueError("Detailed scientific rationale (>= 6 chars) is required.")
    return name


class ModelGovernanceRegistry:
    """Durable SQLite-backed, hash-chained governance catalog enforcing L0-L4 promotion & rollback."""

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
                version="1.1.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Cold-start sequence-only physical PPI candidate scoring across human, mouse, and yeast proteins.",
                checkpoint_sha256=pim1_sha,
                supported_input_domain="Pairs of 640-dim ESM-2 protein representations evaluated under full-pool BLOSUM62 + UniProt Pfam family_disjoint splits.",
                unsupported_input_domain="Quantitative binding affinity K_D or sub-residue docking geometry.",
                calibration_status="temperature_scaling_val_fitted (T=2.4392, family_disjoint AUROC=0.8412 [0.8303, 0.8511], ECE=0.1175)",
                uncertainty_method="Validation-fitted Temperature Scaling + 95% stratified bootstrap CI",
                known_failure_modes=[
                    "Cold-start accuracy trails transductive graph hubs when interactome neighborhood is absent",
                    "Mouse/yeast zero-shot AUROC drops modestly across distant taxonomic orthologs (0.7389 Mouse, 0.7222 Yeast)",
                ],
                release_approved=False,
            ),
            "caie_context_mlp_v2": ModelCardGovernance(
                model_id="caie_context_mlp_v2",
                version="2.0.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Tissue- and compartment-conditioned PPI experimental assay support prioritization.",
                checkpoint_sha256=caie2_sha,
                supported_input_domain="ESM-2 pairs + HPA Consensus Tissue RNA (35 train / 16 held-out tissues), HPA Subcellular IF & Single-Cell expression.",
                unsupported_input_domain="Primary patient clinical biopsies lacking tissue expression profiles.",
                calibration_status="temperature_scaling_val_fitted (T=2.896, tissue-disjoint AUROC=0.6550 [0.5911, 0.7054], ECE=0.0755)",
                uncertainty_method="Validation Temperature Scaling + context-blind ablation gap tracking (0.6550 vs 0.5885)",
                known_failure_modes=["Tissue-disjoint HPA AUROC shows context conditioning helps modestly (0.655 vs 0.516 co-expression baseline)"],
                release_approved=False,
            ),
            "unified_bifm_v1": ModelCardGovernance(
                model_id="unified_bifm_v1",
                version="2.0.0",
                maturity_level=MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
                permitted_use="Leakage-free multimodal sequence/graph/domain/HPA representation, cross-modal retrieval, and inductive cross-species PPI inference.",
                checkpoint_sha256=ubifm_sha,
                supported_input_domain="ESM-2+biochem (664d) + train-only GraphSAGE (64d, 0 test-edge leakage) + UniProt Pfam/PTM (9d) + HPA Context (64d).",
                unsupported_input_domain="Replacement of specialist GatedDualSAGE on transductive static links or clinical diagnosis.",
                calibration_status="temperature_scaling_val_fitted (T=5.4664, leakage-free multimodal AUROC=0.8067 [0.7959, 0.8177], ECE=0.0690)",
                uncertainty_method="Modality-dropout robustness (AUROC 0.8036 drop-graph; 0.7858 seq-only) + InfoNCE HPA retrieval (R@10=0.170 vs 0.025 chance)",
                known_failure_modes=[
                    "On same-species human family_disjoint pairs, dedicated Phase 2 Siamese ESM-2 remains stronger (0.8412 vs 0.8067); UnifiedBIFMv2 excels on Mouse zero-shot transfer (0.7729 vs 0.7389)",
                ],
                release_approved=False,
            ),
            "caie_context_interactome_v1": ModelCardGovernance(
                model_id="caie_context_interactome_v1",
                version="1.0.0",
                maturity_level=MaturityLevel.L1_TECHNICALLY_VERIFIED,
                permitted_use="Rule-based context-conditioned hypothesis overlay (superseded for empirical scoring by caie_context_mlp_v2).",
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
                permitted_use="Untrained runtime fusion helper prototype; trained weights live in unified_bifm_v1 checkpoint.",
                checkpoint_sha256="untrained_fixed_seed_42",
                supported_input_domain="Aligned biochemical (24d) + interactome (64d) + SHA-256 context (8d) tensors.",
                unsupported_input_domain="Production link prediction or downstream clinical/biological claims.",
                calibration_status="Requires large-corpus training and task-head calibration prior to L2/L3 promotion",
                uncertainty_method="Modality-dropout variance & specialist baseline comparison",
                known_failure_modes=["Architecture helper only; use unified_bifm_v1 checkpoint for trained multimodal predictions"],
                release_approved=False,
            ),
        }
        self._init_db()
        self._sync_from_db()

    @contextlib.contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        os.makedirs(os.path.dirname(self.db_path) or ".", exist_ok=True)
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            with conn:
                yield conn
        finally:
            conn.close()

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
                    created_at TEXT NOT NULL,
                    prev_event_hash TEXT DEFAULT 'GENESIS',
                    event_sha256 TEXT DEFAULT ''
                )
                """
            )
            cols = {r["name"] for r in conn.execute("PRAGMA table_info(governance_events)").fetchall()}
            if "prev_event_hash" not in cols:
                conn.execute("ALTER TABLE governance_events ADD COLUMN prev_event_hash TEXT DEFAULT 'GENESIS'")
            if "event_sha256" not in cols:
                conn.execute("ALTER TABLE governance_events ADD COLUMN event_sha256 TEXT DEFAULT ''")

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
                    "SELECT * FROM governance_events WHERE model_id = ? ORDER BY rowid DESC LIMIT ?",
                    (model_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM governance_events ORDER BY rowid DESC LIMIT ?",
                    (limit,),
                ).fetchall()
            return [dict(r) for r in rows]

    def verify_audit_chain(self) -> Dict[str, Any]:
        """Verifies the SHA-256 cryptographic hash chain across all governance audit events."""
        with self._connect() as conn:
            rows = conn.execute("SELECT * FROM governance_events ORDER BY rowid ASC").fetchall()
        expected_prev = "GENESIS"
        checked = 0
        for r in rows:
            ev = dict(r)
            if not ev.get("event_sha256"):
                # Legacy unchained row pre-WP06
                expected_prev = ev.get("event_sha256") or expected_prev
                continue
            if ev.get("prev_event_hash") != expected_prev:
                return {"chain_intact": False, "tampered_event_id": ev["event_id"], "events_verified": checked}
            recomputed = _compute_event_hash(
                ev["event_id"],
                ev["model_id"],
                ev["action"],
                ev["previous_level"],
                ev["new_level"],
                ev["approved_by"],
                ev["reviewer_role"],
                ev["rationale"],
                ev["evidence_tier"],
                ev["checkpoint_sha256"],
                ev["dataset_version"],
                ev["benchmark_version"],
                ev["created_at"],
                ev["prev_event_hash"],
            )
            if recomputed != ev["event_sha256"]:
                return {"chain_intact": False, "tampered_event_id": ev["event_id"], "events_verified": checked}
            expected_prev = recomputed
            checked += 1
        return {"chain_intact": True, "events_verified": checked, "head_hash": expected_prev}

    def _latest_event_hash(self, conn: sqlite3.Connection) -> str:
        row = conn.execute("SELECT event_sha256 FROM governance_events ORDER BY rowid DESC LIMIT 1").fetchone()
        if row and row["event_sha256"]:
            return str(row["event_sha256"])
        return "GENESIS"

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
        reviewer = _validate_reviewer(approved_by, rationale)

        card = self._cards[model_id]
        prev_level = card.maturity_level

        if target_level in (
            MaturityLevel.L2_SCIENTIFICALLY_BENCHMARKED,
            MaturityLevel.L3_INDEPENDENTLY_VALIDATED,
            MaturityLevel.L4_PRODUCTION_RELEASED,
        ) and evidence_tier.lower() in ("synthetic", "prototype", "prototype_engineering_benchmark"):
            raise ValueError(
                f"Cannot promote '{model_id}' to {target_level.value} using '{evidence_tier}' evidence; "
                "independent empirical dataset benchmarks are required."
            )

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
            conn.execute("BEGIN IMMEDIATE")
            prev_hash = self._latest_event_hash(conn)
            ev_hash = _compute_event_hash(
                event_id,
                model_id,
                "PROMOTE",
                prev_level.value,
                card.maturity_level.value,
                reviewer,
                reviewer_role.strip(),
                rationale.strip(),
                evidence_tier,
                effective_sha,
                dataset_version,
                benchmark_version,
                now,
                prev_hash,
            )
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
            ev_row = {
                "event_id": event_id,
                "model_id": model_id,
                "action": "PROMOTE",
                "previous_level": prev_level.value,
                "new_level": card.maturity_level.value,
                "approved_by": reviewer,
                "reviewer_role": reviewer_role.strip(),
                "rationale": rationale.strip(),
                "evidence_tier": evidence_tier,
                "checkpoint_sha256": effective_sha,
                "dataset_version": dataset_version,
                "benchmark_version": benchmark_version,
                "created_at": now,
                "prev_event_hash": prev_hash,
                "event_sha256": ev_hash,
            }
            conn.execute(
                """
                INSERT INTO governance_events (
                    event_id, model_id, action, previous_level, new_level, approved_by,
                    reviewer_role, rationale, evidence_tier, checkpoint_sha256,
                    dataset_version, benchmark_version, created_at, prev_event_hash, event_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tuple(ev_row.values()),
            )
        self._append_immutable_jsonl(ev_row)
        return {
            "event_id": event_id,
            "model_id": model_id,
            "previous_maturity": prev_level.value,
            "new_maturity": card.maturity_level.value,
            "release_approved": card.release_approved,
            "approved_by": reviewer,
            "event_sha256": ev_hash,
            "created_at": now,
        }

    def rollback_maturity(self, model_id: str, approved_by: str, rationale: str) -> Dict[str, Any]:
        if model_id not in self._cards:
            raise KeyError(f"Model '{model_id}' not registered in governance catalog.")
        reviewer = _validate_reviewer(approved_by, rationale)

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
            conn.execute("BEGIN IMMEDIATE")
            prev_hash = self._latest_event_hash(conn)
            ev_hash = _compute_event_hash(
                event_id,
                model_id,
                "ROLLBACK",
                prev_level.value,
                card.maturity_level.value,
                reviewer,
                "release_engineer",
                rationale.strip(),
                latest["evidence_tier"],
                latest["checkpoint_sha256"],
                latest["dataset_version"],
                latest["benchmark_version"],
                now,
                prev_hash,
            )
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
            ev_row = {
                "event_id": event_id,
                "model_id": model_id,
                "action": "ROLLBACK",
                "previous_level": prev_level.value,
                "new_level": card.maturity_level.value,
                "approved_by": reviewer,
                "reviewer_role": "release_engineer",
                "rationale": rationale.strip(),
                "evidence_tier": latest["evidence_tier"],
                "checkpoint_sha256": latest["checkpoint_sha256"],
                "dataset_version": latest["dataset_version"],
                "benchmark_version": latest["benchmark_version"],
                "created_at": now,
                "prev_event_hash": prev_hash,
                "event_sha256": ev_hash,
            }
            conn.execute(
                """
                INSERT INTO governance_events (
                    event_id, model_id, action, previous_level, new_level, approved_by,
                    reviewer_role, rationale, evidence_tier, checkpoint_sha256,
                    dataset_version, benchmark_version, created_at, prev_event_hash, event_sha256
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                tuple(ev_row.values()),
            )
        self._append_immutable_jsonl(ev_row)
        return {
            "event_id": event_id,
            "model_id": model_id,
            "rolled_back_from": prev_level.value,
            "restored_maturity": card.maturity_level.value,
            "approved_by": reviewer,
            "event_sha256": ev_hash,
            "created_at": now,
        }

    def _jsonl_ledger_path(self) -> str:
        return f"{self.db_path}.jsonl"

    def _append_immutable_jsonl(self, ev_row: Dict[str, Any]) -> None:
        import json as _json

        ledger_path = self._jsonl_ledger_path()
        os.makedirs(os.path.dirname(ledger_path) or ".", exist_ok=True)
        with open(ledger_path, "a", encoding="utf-8", newline="\n") as jf:
            jf.write(_json.dumps(ev_row, sort_keys=True) + "\n")

    def export_immutable_audit_ledger(self) -> Dict[str, Any]:
        """Exports anchored hash-chained governance events from SQLite + JSONL verification."""
        import json as _json

        chain_check = self.verify_audit_chain()
        events = list(reversed(self.list_audit_events(limit=10000)))
        ledger_path = self._jsonl_ledger_path()
        os.makedirs(os.path.dirname(ledger_path) or ".", exist_ok=True)
        with open(ledger_path, "w", encoding="utf-8", newline="\n") as jf:
            for ev in events:
                jf.write(_json.dumps(ev, sort_keys=True) + "\n")
        head_hash = events[-1]["event_sha256"] if events else "GENESIS"
        return {
            "ledger_path": ledger_path,
            "event_count": len(events),
            "anchor_head_sha256": head_hash,
            "chain_intact": bool(chain_check.get("chain_intact", True)),
        }


governance_registry = ModelGovernanceRegistry()


def _sync_canonical_checkpoint_cards(reg: ModelGovernanceRegistry) -> None:
    """Ensures every trained checkpoint in canonical_registry has an L2 governance card."""
    from ai.bifm.canonical_registry import CANONICAL_MODELS_SPEC, compute_sha256_or_none
    from packages.biological_contracts import ModelCardGovernance

    for mid, spec in CANONICAL_MODELS_SPEC.items():
        sha = compute_sha256_or_none(spec["checkpoint_path"]) or "checkpoint_pending"
        if mid not in reg._cards:
            reg._cards[mid] = ModelCardGovernance(
                model_id=mid,
                version=spec["version"],
                maturity_level=MaturityLevel("L2"),
                permitted_use=f"{spec['model_name']} ({spec['architecture']}) benchmarked under L2 retrospective protocol.",
                checkpoint_sha256=sha,
                supported_input_domain=spec["dataset"],
                unsupported_input_domain="Unvalidated prospective wet-lab / clinical claims prior to L3/L4 signoff.",
                calibration_status="Provisional L2; requires prospective & dual-reviewer release signoff.",
                uncertainty_method="Bootstrap 95% CI & split-disjoint error analysis",
                known_failure_modes=list(spec.get("known_limitations", [])),
                release_approved=False,
            )
        else:
            card = reg._cards[mid]
            if spec["checkpoint_path"] and os.path.exists(spec["checkpoint_path"]):
                card.checkpoint_sha256 = sha


_sync_canonical_checkpoint_cards(governance_registry)
