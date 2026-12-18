export interface Protein {
  id: string;
  uniprotId: string;
  name: string;
  organism: string;
  sequence: string;
  length: number;
  structureFileUrl?: string; // e.g. MinIO PDB link
  molecularWeight?: number;
  subcellularLocation?: string;
  molecularFunction?: string[];
}

export interface Interaction {
  sourceProteinId: string;
  targetProteinId: string;
  confidenceScore: number;
  interactionType:
    "phosphorylation" | "ubiquitination" | "binding" | "regulatory" | "unknown";
  tissueSpecificity?: string[];
  evidenceCodes: string[]; // e.g. ECO codes
  uncertaintyVariance?: number; // Bayesian uncertainty metric
}

export interface Mutation {
  proteinId: string;
  position: number;
  wildType: string;
  mutant: string;
  deltaDeltaG?: number; // stability impact
  pathogenicity?:
    | "benign"
    | "likely_benign"
    | "uncertain"
    | "likely_pathogenic"
    | "pathogenic";
  clinicalContexts?: string[];
}

export interface Pathway {
  id: string;
  name: string;
  nodes: string[]; // Protein IDs
  edges: { source: string; target: string; weight?: number; type?: string }[];
  organism: string;
  description?: string;
  confidenceScore?: number;
}

export interface SimulationState {
  time: number;
  abundances: Record<string, number>; // Protein ID -> relative abundance
}

export interface SystemStatus {
  status: "healthy" | "unstable" | "degraded";
  databases: {
    postgres: boolean;
    neo4j: boolean;
    redis: boolean;
    qdrant: boolean;
    minio: boolean;
  };
  uptimeSeconds: number;
  version: string;
}

export type EvidenceClass =
  "observed" | "curated" | "inferred" | "predicted" | "simulated";

export interface ProvenanceEnvelope {
  trace_id: string;
  created_at: string;
  pipeline_stage: string;
  evidence_class: EvidenceClass;
  transformations: string[];
  parent_trace_ids: string[];
  content_sha256: string;
}

export interface ScientificJob {
  job_id: string;
  workflow_name: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  progress: number;
  created_at: string;
  updated_at: string;
  artifact_id?: string | null;
  error?: string | null;
}

export type MaturityLevel = "L0" | "L1" | "L2" | "L3" | "L4";

export type InteractionCategory =
  | "physical_binary_ppi"
  | "co_complex_association"
  | "functional_association"
  | "enzyme_substrate"
  | "receptor_ligand"
  | "transient_interaction"
  | "stable_interaction"
  | "domain_mediated"
  | "motif_mediated"
  | "ptm_dependent"
  | "mutant_interaction"
  | "allosteric_interaction";

export interface ContextRecord {
  organism_taxid: number;
  tissue?: string | null;
  cell_type?: string | null;
  disease?: string | null;
  subcellular_location?: string | null;
  ptm_state?: string | null;
  treatment?: string | null;
  timepoint_hours?: number | null;
}

export interface ScientificArtifact {
  artifact_id: string;
  workflow_name: string;
  job_id?: string | null;
  created_at: string;
  summary: string;
  payload: Record<string, any>;
  provenance: ProvenanceEnvelope;
}
