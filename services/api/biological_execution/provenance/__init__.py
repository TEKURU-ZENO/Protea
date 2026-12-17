"""BIEL Provenance Tracker & Lineage Propagation."""

import json
import os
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
    """Propagates parent trace IDs and records immutable JSONL provenance envelopes."""

    def __init__(self, ledger_path: str = "data/artifacts/provenance_ledger.jsonl"):
        self.ledger_path = ledger_path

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
            os.makedirs(os.path.dirname(self.ledger_path), exist_ok=True)
            with open(self.ledger_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(env.model_dump()) + "\n")
        return env


provenance_tracker = ProvenanceTracker()
