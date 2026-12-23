"""BIEL Provenance Tracker & Thread-Safe Lineage Ledger."""

import json
import os
import threading
from typing import Any, Dict, List, Optional
from packages.biological_contracts import (
    DatasetRef,
    EvidenceClass,
    EvidenceRef,
    ModelRef,
    ProvenanceEnvelope,
    build_provenance_envelope,
)


class ProvenanceTracker:
    """Propagates parent trace IDs and appends concurrency-safe JSONL provenance records."""

    def __init__(self, ledger_path: str = "data/artifacts/provenance_ledger.jsonl"):
        self.ledger_path = ledger_path
        self._lock = threading.Lock()

    def record(
        self,
        pipeline_stage: str,
        evidence_class: EvidenceClass,
        inputs_summary: Dict[str, Any],
        dataset_refs: Optional[List[DatasetRef]] = None,
        model_refs: Optional[List[ModelRef]] = None,
        evidence_refs: Optional[List[EvidenceRef]] = None,
        transformations: Optional[List[str]] = None,
        parent_trace_ids: Optional[List[str]] = None,
        compute_device: str = "cpu",
        deterministic_seed: Optional[int] = None,
        output_payload: Any = None,
        persist: bool = True,
    ) -> ProvenanceEnvelope:
        env = build_provenance_envelope(
            pipeline_stage=pipeline_stage,
            evidence_class=evidence_class,
            inputs_summary=inputs_summary,
            dataset_refs=dataset_refs,
            model_refs=model_refs,
            evidence_refs=evidence_refs,
            transformations=transformations,
            parent_trace_ids=parent_trace_ids,
            compute_device=compute_device,
            deterministic_seed=deterministic_seed,
            output_payload=output_payload,
        )
        if persist:
            line = json.dumps(env.model_dump(), sort_keys=True) + "\n"
            with self._lock:
                os.makedirs(os.path.dirname(self.ledger_path), exist_ok=True)
                with open(self.ledger_path, "a", encoding="utf-8") as f:
                    f.write(line)
                    f.flush()
                    os.fsync(f.fileno())
        return env

    def load_all(self) -> Dict[str, ProvenanceEnvelope]:
        records: Dict[str, ProvenanceEnvelope] = {}
        with self._lock:
            if not os.path.exists(self.ledger_path):
                return records
            with open(self.ledger_path, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        env = ProvenanceEnvelope(**json.loads(line))
                        records[env.trace_id] = env
                    except (ValueError, json.JSONDecodeError) as exc:
                        import logging

                        logging.getLogger(__name__).debug(
                            f"Skipping malformed provenance ledger line: {exc}"
                        )
        return records

    def replay_chain(self, trace_id: str) -> List[Dict[str, Any]]:
        """Reconstructs ordered ancestor provenance chain from ledger up to target trace_id."""
        records = self.load_all()
        visited = set()
        chain: List[Dict[str, Any]] = []

        def _visit(tid: str) -> None:
            if tid in visited or tid not in records:
                return
            visited.add(tid)
            env = records[tid]
            for parent_id in env.parent_trace_ids:
                _visit(parent_id)
            chain.append(env.model_dump())

        _visit(trace_id)
        return chain


provenance_tracker = ProvenanceTracker()
