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
    owner_id: Optional[str] = None
    tenant_id: Optional[str] = None
    worker_id: Optional[str] = None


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
    owner_id: Optional[str] = None
    tenant_id: Optional[str] = None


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


class MaturityLevel(str, Enum):
    """Explicit scientific model & workflow governance maturity tiers (Section 12)."""

    L0_PROTOTYPE = "L0"
    L1_TECHNICALLY_VERIFIED = "L1"
    L2_SCIENTIFICALLY_BENCHMARKED = "L2"
    L3_INDEPENDENTLY_VALIDATED = "L3"
    L4_PRODUCTION_RELEASED = "L4"


class InteractionCategory(str, Enum):
    """12-category biological interaction taxonomy (Section 3.1)."""

    PHYSICAL_BINARY_PPI = "physical_binary_ppi"
    CO_COMPLEX_ASSOCIATION = "co_complex_association"
    FUNCTIONAL_ASSOCIATION = "functional_association"
    ENZYME_SUBSTRATE = "enzyme_substrate"
    RECEPTOR_LIGAND = "receptor_ligand"
    TRANSIENT_INTERACTION = "transient_interaction"
    STABLE_INTERACTION = "stable_interaction"
    DOMAIN_MEDIATED = "domain_mediated"
    MOTIF_MEDIATED = "motif_mediated"
    PTM_DEPENDENT = "ptm_dependent"
    MUTANT_INTERACTION = "mutant_interaction"
    ALLOSTERIC_INTERACTION = "allosteric_interaction"


class ProteinRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    entity_id: str
    gene_symbol: str
    uniprot_accession: Optional[str] = None
    isoform_id: Optional[str] = None
    organism_taxid: int = 9606
    sequence: Optional[str] = None
    sequence_length: Optional[int] = None
    sequence_sha256: Optional[str] = None
    tissues: List[str] = Field(default_factory=list)
    compartments: List[str] = Field(default_factory=list)
    source_database: str = "UniProt"
    evidence_class: EvidenceClass = EvidenceClass.CURATED


class StructureRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    structure_id: str
    protein_symbol: str
    source_database: str
    chains: List[str] = Field(default_factory=list)
    resolution_angstrom: Optional[float] = None
    mean_plddt: Optional[float] = None
    is_experimental: bool = False
    interface_residues: List[int] = Field(default_factory=list)


class ProteinDomainRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protein_symbol: str
    domain_id: str
    domain_name: str
    start: int
    end: int
    source_database: str = "Pfam"
    motifs: List[str] = Field(default_factory=list)


class ContextRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    organism_taxid: int = 9606
    tissue: Optional[str] = None
    cell_type: Optional[str] = None
    disease: Optional[str] = None
    developmental_stage: Optional[str] = None
    subcellular_location: Optional[str] = None
    abundance_a: Optional[float] = None
    abundance_b: Optional[float] = None
    ptm_state: Optional[str] = None
    treatment: Optional[str] = None
    timepoint_hours: Optional[float] = None


class InteractionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protein_a: str
    protein_b: str
    interaction_category: InteractionCategory
    evidence_class: EvidenceClass
    context: Optional[ContextRecord] = None
    confidence: Optional[float] = None
    supporting_evidence: List[EvidenceRef] = Field(default_factory=list)
    contradictory_evidence: List[EvidenceRef] = Field(default_factory=list)


class ComplexRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    complex_id: str
    name: str
    subunits: List[str]
    stoichiometry: Dict[str, int] = Field(default_factory=dict)
    cohesion_score: Optional[float] = None
    source_database: str = "CORUM"
    evidence_class: EvidenceClass = EvidenceClass.CURATED


class VariantRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    gene_symbol: str
    reference_assembly: str = "GRCh38"
    transcript_id: Optional[str] = None
    protein_isoform: Optional[str] = None
    hgvs_p: str
    wildtype_aa: str
    position: int
    mutant_aa: str


class PerturbationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    perturbation_id: str
    target_gene: str
    intervention_type: str
    magnitude: float = 1.0
    context: ContextRecord = Field(default_factory=ContextRecord)
    is_causal_intervention: bool = True
    measured_effects: Dict[str, float] = Field(default_factory=dict)
    evidence_class: EvidenceClass = EvidenceClass.OBSERVED


class OmicsDatasetRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    dataset_id: str
    modality: str
    source_database: str
    version: str
    sample_count: int = 0
    manifest_sha256: Optional[str] = None
    qc_passed: bool = True
    provenance_files: List[str] = Field(default_factory=list)
    retrieved_at: str = Field(default_factory=utc_now_iso)


class ExperimentRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    experiment_id: str
    assay_type: str
    target_entities: List[str] = Field(default_factory=list)
    expected_information_gain: Optional[float] = None
    estimated_cost_units: float = 1.0
    requires_human_approval: bool = True
    approved: bool = False
    observations: Dict[str, Any] = Field(default_factory=dict)


class ModelPredictionRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prediction: PredictionResult
    maturity_level: MaturityLevel = MaturityLevel.L1_TECHNICALLY_VERIFIED
    epistemic_uncertainty: Optional[float] = None
    aleatoric_uncertainty: Optional[float] = None
    ood_status: str = "in_domain"


class HypothesisRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    hypothesis: ResearchHypothesis
    prior_probability: float = Field(0.5, ge=0.0, le=1.0)
    posterior_probability: Optional[float] = Field(None, ge=0.0, le=1.0)
    distinguishing_assays: List[str] = Field(default_factory=list)


class ModelCardGovernance(BaseModel):
    model_config = ConfigDict(extra="forbid")

    model_id: str
    version: str
    maturity_level: MaturityLevel
    permitted_use: str
    checkpoint_sha256: Optional[str] = None
    supported_input_domain: str
    unsupported_input_domain: str
    calibration_status: str
    uncertainty_method: str
    known_failure_modes: List[str] = Field(default_factory=list)
    release_approved: bool = False


class PTMRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    protein_symbol: str
    uniprot_accession: Optional[str] = None
    residue_position: int = Field(..., ge=1)
    residue_aa: str = Field(..., min_length=1, max_length=3)
    modification_type: str  # phosphorylation, acetylation, ubiquitination, methylation
    occupancy: Optional[float] = Field(None, ge=0.0, le=1.0)
    source_database: str = "curated_ptm"
    condition: Optional[str] = None
    evidence_class: EvidenceClass = EvidenceClass.CURATED


class SimulationRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    simulation_id: str
    model_name: str
    solver: str
    timepoints: List[float]
    state_trajectories: Dict[str, List[float]]
    parameter_sources: Dict[str, str] = Field(default_factory=dict)
    assumptions: List[str] = Field(default_factory=list)
    conservation_verified: bool = False
    identifiability_status: str = "partially_identifiable"
    evidence_class: EvidenceClass = EvidenceClass.SIMULATED


class BenchmarkManifestRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")

    benchmark_id: str
    benchmark_version: str
    git_commit_sha: str
    dataset_versions: Dict[str, str]
    dataset_manifest_hashes: Dict[str, str]
    split_definition: str
    homology_cluster_version: str
    negative_sampling_policy: str
    model_id: str
    model_checkpoint_hash: str
    random_seed: int
    metrics: Dict[str, Any]
    confidence_intervals: Dict[str, Any] = Field(default_factory=dict)
    calibration_results: Dict[str, Any] = Field(default_factory=dict)
    limitations: List[str] = Field(default_factory=list)
    evidence_tier: str = "independent_empirical_benchmark"
    manifest_sha256: str


