"""
PROTEA Canonical Biological Data & Provenance Contracts (SCIV-03 / Section 8 BIEL)
Pydantic v2 contracts guaranteeing strict distinction between:
- OBSERVED experimental measurements
- CURATED database annotations
- INFERRED statistical/graph associations
- PREDICTED ML/GNN outputs (with explicit calibration state)
- SIMULATED mechanistic ODE/stochastic trajectories
"""

from __future__ import annotations

import datetime
import hashlib
import json
import uuid
from enum import Enum
from typing import Any, Dict, List, Optional

from pydantic import BaseModel, ConfigDict, Field


def utc_now_iso() -> str:
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def compute_content_sha256(payload: Any) -> str:
    """Deterministically hashes structured biological payloads for provenance integrity."""
    encoded = json.dumps(payload, sort_keys=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


class EvidenceClass(str, Enum):
    """Canonical epistemic evidence stratification vocabulary."""

    OBSERVED = "observed"
    CURATED = "curated"
    INFERRED = "inferred"
    PREDICTED = "predicted"
    SIMULATED = "simulated"


class BiologicalEntityRef(BaseModel):
    """Isoform-aware, assembly-aware canonical biological entity identity."""

    model_config = ConfigDict(extra="forbid")

    entity_id: str = Field(..., description="Canonical identifier, e.g. 'uniprot:P15056' or 'gene:BRAF'")
    entity_type: str = Field(..., description="protein | gene | transcript | pathway | variant | drug | disease | cell")
    symbol: Optional[str] = None
    uniprot_accession: Optional[str] = None
    isoform_id: Optional[str] = None
    ensembl_gene_id: Optional[str] = None
    ensembl_transcript_id: Optional[str] = None
    string_id: Optional[str] = None
    ncbi_taxid: int = Field(9606, description="NCBI Taxonomy ID (e.g. 9606 Human, 10090 Mouse, 4932 Yeast)")
    organism_name: str = "Homo sapiens"
    genome_assembly: Optional[str] = None
    sequence_sha256: Optional[str] = None


class BiologicalContext(BaseModel):
    """Explicit experimental, anatomical, and disease context for context-dependent claims."""

    model_config = ConfigDict(extra="forbid")

    organism_taxid: int = 9606
    tissue_uberon: Optional[str] = None
    cell_type_cl: Optional[str] = None
    disease_mondo: Optional[str] = None
    condition: str = "baseline"
    developmental_stage: Optional[str] = None
    perturbation: Optional[str] = None


class DatasetRef(BaseModel):
    """Versioned dataset manifest and license reference."""

    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    source_database: str
    version: str
    release_date: Optional[str] = None
    license: str = "CC-BY-4.0"
    manifest_sha256: Optional[str] = None
    url: Optional[str] = None


class ModelRef(BaseModel):
    """Immutable reference to an inference model, checkpoint, and calibration status."""

    model_config = ConfigDict(extra="forbid")

    model_id: str
    model_family: str
    version: str
    checkpoint_path: Optional[str] = None
    checkpoint_sha256: Optional[str] = None
    trained_dataset_id: Optional[str] = None
    calibration_method: Optional[str] = None
    is_calibrated: bool = False


class AssayMetadata(BaseModel):
    """Structured experimental assay and detection metadata."""

    model_config = ConfigDict(extra="forbid")

    assay_id: str
    assay_type: str
    detection_method_psi_mi: Optional[str] = None
    experimental_system: Optional[str] = None
    throughput: str = "unknown"
    organism_taxid: int = 9606


class EvidenceRef(BaseModel):
    """Single traceable evidence item preserving independence group and raw source score."""

    model_config = ConfigDict(extra="forbid")

    evidence_id: str
    evidence_class: EvidenceClass
    source_database: str
    source_record_id: Optional[str] = None
    publication_id: Optional[str] = None
    assay: Optional[AssayMetadata] = None
    independence_group: str = Field(
        "default",
        description="Cluster key preventing correlated databases from being double-counted as independent",
    )
    raw_score: Optional[float] = None
    raw_score_semantics: str = "source_native_score"
    qualification_note: Optional[str] = None


class ProvenanceEnvelope(BaseModel):
    """End-to-end lineage envelope attached to every BIEL scientific output."""

    model_config = ConfigDict(extra="forbid")

    trace_id: str = Field(default_factory=lambda: f"prov-{uuid.uuid4().hex[:12]}")
    created_at: str = Field(default_factory=utc_now_iso)
    pipeline_stage: str
    evidence_class: EvidenceClass
    inputs_summary: Dict[str, Any] = Field(default_factory=dict)
    dataset_refs: List[DatasetRef] = Field(default_factory=list)
    model_refs: List[ModelRef] = Field(default_factory=list)
    evidence_refs: List[EvidenceRef] = Field(default_factory=list)
    transformations: List[str] = Field(default_factory=list)
    parent_trace_ids: List[str] = Field(default_factory=list)
    compute_device: str = "cpu"
    deterministic_seed: Optional[int] = None
    content_sha256: str = ""


class UncertaintyEstimate(BaseModel):
    """Explicit uncertainty and calibration status—prevents mislabeling raw logits as true probabilities."""

    model_config = ConfigDict(extra="forbid")

    calibrated: bool = False
    calibration_method: Optional[str] = None
    ece: Optional[float] = None
    brier_score: Optional[float] = None
    confidence_interval_95: Optional[List[float]] = None
    std_dev: Optional[float] = None
    epistemic_note: Optional[str] = None


class PredictionResult(BaseModel):
    """Unified typed prediction contract across PIE, IPE, MTIE, and BIFM."""

    model_config = ConfigDict(extra="forbid")

    result_id: str = Field(default_factory=lambda: f"res-{uuid.uuid4().hex[:12]}")
    task: str
    status: str = "completed"
    entities: List[BiologicalEntityRef] = Field(default_factory=list)
    context: BiologicalContext = Field(default_factory=BiologicalContext)
    raw_score: float
    calibrated_score: Optional[float] = None
    score_type: str = "uncalibrated_model_score"
    prediction_label: Optional[str] = None
    details: Dict[str, Any] = Field(default_factory=dict)
    uncertainty: UncertaintyEstimate = Field(default_factory=UncertaintyEstimate)
    evidence: List[EvidenceRef] = Field(default_factory=list)
    dataset_refs: List[DatasetRef] = Field(default_factory=list)
    model_ref: Optional[ModelRef] = None
    provenance: ProvenanceEnvelope


class SimulationResult(BaseModel):
    """Typed mechanistic or stochastic simulation result contract."""

    model_config = ConfigDict(extra="forbid")

    simulation_id: str = Field(default_factory=lambda: f"sim-{uuid.uuid4().hex[:12]}")
    model_name: str
    solver: str
    evidence_class: EvidenceClass = EvidenceClass.SIMULATED
    time_points: List[float]
    species_trajectories: Dict[str, List[float]]
    conservation_checks: Dict[str, Any] = Field(default_factory=dict)
    parameter_provenance: Dict[str, Any] = Field(default_factory=dict)
    provenance: ProvenanceEnvelope


class ResearchHypothesis(BaseModel):
    """Falsifiable scientific hypothesis contract for BRE and ABDE."""

    model_config = ConfigDict(extra="forbid")

    hypothesis_id: str = Field(default_factory=lambda: f"hyp-{uuid.uuid4().hex[:10]}")
    statement: str
    rationale: str
    supporting_evidence: List[EvidenceRef] = Field(default_factory=list)
    contradictory_evidence: List[EvidenceRef] = Field(default_factory=list)
    falsification_criteria: str
    status: str = "hypothesized"
    provenance: Optional[ProvenanceEnvelope] = None


class InterventionSpec(BaseModel):
    """Typed counterfactual or experimental perturbation specification."""

    model_config = ConfigDict(extra="forbid")

    intervention_id: str = Field(default_factory=lambda: f"int-{uuid.uuid4().hex[:10]}")
    intervention_type: str
    target_entity: BiologicalEntityRef
    magnitude: float = Field(1.0, ge=0.0)
    unit: str = "relative_activity_factor"
    context: BiologicalContext = Field(default_factory=BiologicalContext)


class JobStatus(str, Enum):
    QUEUED = "queued"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


class ScientificJob(BaseModel):
    """Tracked execution job managed by BIEL JobManager."""

    model_config = ConfigDict(extra="forbid")

    job_id: str = Field(default_factory=lambda: f"job-{uuid.uuid4().hex[:12]}")
    workflow_name: str
    status: JobStatus = JobStatus.QUEUED
    progress: float = Field(0.0, ge=0.0, le=1.0)
    created_at: str = Field(default_factory=utc_now_iso)
    updated_at: str = Field(default_factory=utc_now_iso)
    payload: Dict[str, Any] = Field(default_factory=dict)
    artifact_id: Optional[str] = None
    error: Optional[str] = None


class ScientificArtifact(BaseModel):
    """Immutable, content-addressed research output persisted by BIEL ArtifactStore."""

    model_config = ConfigDict(extra="forbid")

    artifact_id: str = Field(default_factory=lambda: f"art-{uuid.uuid4().hex[:12]}")
    workflow_name: str
    job_id: Optional[str] = None
    created_at: str = Field(default_factory=utc_now_iso)
    summary: str
    payload: Dict[str, Any]
    provenance: ProvenanceEnvelope


def build_provenance_envelope(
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
) -> ProvenanceEnvelope:
    """Constructs a SHA-256 content-hashed ProvenanceEnvelope for downstream propagation."""
    ds = dataset_refs or []
    ms = model_refs or []
    evs = evidence_refs or []
    tx = transformations or []
    parents = parent_trace_ids or []
    digest = compute_content_sha256(
        {
            "pipeline_stage": pipeline_stage,
            "evidence_class": evidence_class.value,
            "inputs": inputs_summary,
            "datasets": [d.model_dump() for d in ds],
            "models": [m.model_dump() for m in ms],
            "transformations": tx,
            "parent_trace_ids": parents,
            "output": output_payload,
        }
    )
    return ProvenanceEnvelope(
        pipeline_stage=pipeline_stage,
        evidence_class=evidence_class,
        inputs_summary=inputs_summary,
        dataset_refs=ds,
        model_refs=ms,
        evidence_refs=evs,
        transformations=tx,
        parent_trace_ids=parents,
        compute_device=compute_device,
        deterministic_seed=deterministic_seed,
        content_sha256=digest,
    )
