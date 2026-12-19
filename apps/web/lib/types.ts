export type EvidenceClass =
  | "observed_experimental"
  | "curated_database"
  | "model_prediction"
  | "mechanistic_inference"
  | "simulation_output"
  | "hypothesis";

export type MaturityLevel = "L0" | "L1" | "L2" | "L3" | "L4";

export type DiscoveryTabId =
  | "overview"
  | "protein"
  | "graph"
  | "prediction"
  | "pathway"
  | "reasoning"
  | "simulation"
  | "therapeutics"
  | "moeie"
  | "ai_scientist"
  | "bifm"
  | "workbench"
  | "governance";

export interface SystemHealthState {
  status: string;
  uptime: number;
  services: Record<string, string>;
}

export interface GovernanceModelCard {
  model_id: string;
  version: string;
  maturity_level: MaturityLevel;
  permitted_use: string;
  checkpoint_sha256: string;
  supported_input_domain: string;
  unsupported_input_domain: string;
  calibration_status: string;
  uncertainty_method: string;
  known_failure_modes: string[];
  release_approved: boolean;
}

export interface GovernanceAuditEvent {
  event_id: string;
  model_id: string;
  action: string;
  previous_level: MaturityLevel;
  new_level: MaturityLevel;
  approved_by: string;
  reviewer_role: string;
  rationale: string;
  evidence_tier: string;
  checkpoint_sha256: string;
  created_at: string;
  event_sha256: string;
}

export interface BielJobRecord {
  job_id: string;
  workflow_name: string;
  status: string;
  progress: number;
  created_at: string;
  updated_at: string;
  artifact_id?: string | null;
  error?: string | null;
}

export interface StudioWorkspaceProps {
  onLog?: (msg: string) => void;
  onApiError?: (msg: string | null) => void;
}
