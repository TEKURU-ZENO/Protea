import axios from "axios";

export const API_BASE_URL =
  process.env.NEXT_PUBLIC_API_URL || "http://localhost:8000";

export const apiClient = axios.create({
  baseURL: API_BASE_URL,
  timeout: 30000,
});

export function extractApiError(err: unknown, context?: string): string {
  if (axios.isAxiosError(err)) {
    const detail = err.response?.data?.detail;
    const status = err.response?.status;
    const message =
      typeof detail === "string"
        ? detail
        : err.message || "Network or API error";
    const statusPrefix = status ? `[HTTP ${status}] ` : "";
    return context
      ? `${context}: ${statusPrefix}${message}`
      : `${statusPrefix}${message}`;
  }
  if (err instanceof Error) {
    return context ? `${context}: ${err.message}` : err.message;
  }
  return context ? `${context}: Unknown error` : "Unknown error";
}

export interface M1WorkflowPayload {
  protein_a: string;
  protein_b?: string;
  top_k?: number;
  sequence?: string;
}

export interface ReleaseApprovalPayload {
  approved_by: string;
  rationale: string;
  min_roc_auc: number;
}

export const bifmApi = {
  listProteins: () => apiClient.get("/api/v1/bifm/proteins"),
  getEmbedding: (proteinId: string) =>
    apiClient.get(`/api/v1/bifm/embeddings/${encodeURIComponent(proteinId)}`),
  predictInteraction: (protein_a: string, protein_b: string) =>
    apiClient.post("/api/v1/bifm/predict-interaction", {
      protein_a,
      protein_b,
    }),
  getNeighbors: (proteinId: string, topK = 8) =>
    apiClient.get(
      `/api/v1/bifm/neighbors/${encodeURIComponent(proteinId)}?top_k=${topK}`,
    ),
  getBenchmarks: () => apiClient.get("/api/v1/bifm/benchmarks"),
  getBaselines: () => apiClient.get("/api/v1/bifm/baselines"),
  getCrossSpecies: () => apiClient.get("/api/v1/bifm/cross-species"),
  getAudit: () => apiClient.get("/api/v1/bifm/audit"),
  listModels: () => apiClient.get("/api/v1/bifm/models"),
  releaseModel: (modelId: string, payload: ReleaseApprovalPayload) =>
    apiClient.post(
      `/api/v1/bifm/models/${encodeURIComponent(modelId)}/release`,
      payload,
    ),
};

export const executionApi = {
  listWorkflows: () => apiClient.get("/api/v1/execution/workflows"),
  runM1ProteinToInteractome: (payload: M1WorkflowPayload) =>
    apiClient.post("/api/v1/execution/m1/protein-to-interactome", payload),
  submitJob: (workflow_name: string, payload: Record<string, unknown>) =>
    apiClient.post("/api/v1/execution/jobs", { workflow_name, payload }),
  listJobs: (limit = 15) =>
    apiClient.get(`/api/v1/execution/jobs?limit=${limit}`),
  listDeadLetterJobs: (limit = 25) =>
    apiClient.get(`/api/v1/execution/jobs/dead-letter?limit=${limit}`),
  getJob: (jobId: string) =>
    apiClient.get(`/api/v1/execution/jobs/${encodeURIComponent(jobId)}`),
  cancelJob: (jobId: string) =>
    apiClient.post(
      `/api/v1/execution/jobs/${encodeURIComponent(jobId)}/cancel`,
    ),
  getArtifact: (artifactId: string) =>
    apiClient.get(
      `/api/v1/execution/artifacts/${encodeURIComponent(artifactId)}`,
    ),
};

export const proteinApi = {
  embed: (sequence: string, uniprot_id: string, model: string) =>
    apiClient.post("/api/v1/protein/embed", { sequence, uniprot_id, model }),
  search: (query: string) =>
    apiClient.post("/api/v1/protein/search", { query }),
};

export const graphApi = {
  queryCypher: (cypher: string) =>
    apiClient.post("/api/v1/graph/query", { cypher }),
  findPaths: (source: string, target: string) =>
    apiClient.post("/api/v1/graph/paths", { source, target }),
  searchNodes: (query: string) =>
    apiClient.post("/api/v1/graph/search", { query }),
};

export const predictionApi = {
  predictLink: (source: string, target: string, model_name: string) =>
    apiClient.post("/api/v1/predictions/link", { source, target, model_name }),
  benchmark: () => apiClient.get("/api/v1/predictions/benchmark"),
};

export const pathwayApi = {
  enrichment: (genes: string[]) =>
    apiClient.post("/api/v1/pathways/enrichment", { genes }),
  discover: (seed_genes: string[]) =>
    apiClient.post("/api/v1/pathways/discover", { seed_genes }),
  causalAnalysis: (genes: string[]) =>
    apiClient.post("/api/v1/pathways/causal-analysis", { genes }),
};

export const reasoningApi = {
  queryMechanism: (query: string) =>
    apiClient.post("/api/v1/reasoning/query", { query }),
  simulateCounterfactual: (target_gene: string, intervention: string) =>
    apiClient.post("/api/v1/reasoning/counterfactual/simulate", {
      target_gene,
      intervention,
    }),
};

export const twinSimApi = {
  listTwins: () => apiClient.get("/api/v1/twins/"),
  getState: (twinId: string) =>
    apiClient.get(`/api/v1/twins/${encodeURIComponent(twinId)}/state`),
  listSimModels: () => apiClient.get("/api/v1/simulation/models"),
  runOde: (model_id: string, duration_hours = 24) =>
    apiClient.post("/api/v1/simulation/run/deterministic", {
      model_id,
      duration_hours,
    }),
  runSimBenchmarks: () => apiClient.get("/api/v1/simulation/benchmarks"),
};

export const researchApi = {
  createInvestigation: (research_question: string) =>
    apiClient.post("/api/v1/research/create", {
      research_question,
      require_human_approval: true,
    }),
  runFullInvestigation: (research_question: string) =>
    apiClient.post("/api/v1/research/run", {
      research_question,
      auto_approve_simulation: false,
    }),
  stepInvestigation: (investigation_id: string, user_approved = true) =>
    apiClient.post("/api/v1/research/step", {
      investigation_id,
      user_approved,
    }),
  orchestrateAgents: (query: string) =>
    apiClient.post("/api/v1/agents/orchestrate", { research_goal: query }),
};

export const moeieApi = {
  runBenchmarks: () => apiClient.get("/api/v1/moeie/benchmarks"),
  getConservation: (gene: string) =>
    apiClient.get(
      `/api/v1/moeie/evolution/conservation/${encodeURIComponent(gene)}`,
    ),
  getOrthology: (gene: string) =>
    apiClient.get(
      `/api/v1/moeie/evolution/orthology/${encodeURIComponent(gene)}`,
    ),
};

export const mtieApi = {
  runBenchmarks: () => apiClient.get("/api/v1/therapeutics/benchmarks/run"),
  predictMutation: (gene: string, hgvs_p: string) =>
    apiClient.post("/api/v1/therapeutics/mutations/predict", {
      gene,
      hgvs_p,
    }),
  analyzeRewiring: (gene: string, mutation_label: string) =>
    apiClient.post("/api/v1/therapeutics/mutations/rewiring", {
      gene,
      mutation_label,
    }),
};

export interface PlatformContextPayload {
  organism_taxid?: number;
  tissue?: string;
  cell_type?: string;
  disease?: string;
  subcellular_location?: string;
  abundance_a?: number;
  abundance_b?: number;
  ptm_state?: string;
  treatment?: string;
  timepoint_hours?: number;
}

export const platformApi = {
  getTaxonomy: () => apiClient.get("/api/v1/platform/taxonomy"),
  getProteinMultiscale: (gene: string) =>
    apiClient.get(`/api/v1/platform/protein/${encodeURIComponent(gene)}`),
  runPimIntelligence: (
    protein_a: string,
    protein_b: string,
    context?: PlatformContextPayload,
  ) =>
    apiClient.post("/api/v1/platform/interaction/pim-intelligence", {
      protein_a,
      protein_b,
      context,
    }),
  analyzeComplex: (subunits: string[]) =>
    apiClient.post("/api/v1/platform/interaction/complex", { subunits }),
  evaluateKinetics: (payload: {
    protein_a: string;
    protein_b: string;
    kon_per_M_s?: number;
    koff_per_s?: number;
    assay_source?: string;
    from_binary_ppi_score?: boolean;
  }) => apiClient.post("/api/v1/platform/interaction/kinetics", payload),
  evaluateStructureInterface: (payload: {
    protein_a: string;
    protein_b: string;
    pdb_a?: string;
    pdb_b?: string;
  }) => apiClient.post("/api/v1/platform/structure/interface", payload),
  predictContext: (
    protein_a: string,
    protein_b: string,
    context: PlatformContextPayload,
  ) =>
    apiClient.post("/api/v1/platform/context/predict", {
      protein_a,
      protein_b,
      context,
    }),
  computeTemporalTrajectory: (payload: {
    proteins: string[];
    timepoints_hours: number[];
    tissue: string;
    treatment?: string;
  }) => apiClient.post("/api/v1/platform/spatiotemporal/trajectory", payload),
  analyzeSpatialNiche: (
    cell_coordinates: Array<{
      cell_id: string;
      x_um: number;
      y_um: number;
      cell_type: string;
      pathway_score: number;
    }>,
    radius_um: number,
  ) =>
    apiClient.post("/api/v1/platform/spatiotemporal/spatial", {
      cell_coordinates,
      radius_um,
    }),
  runCausalIntervention: (payload: {
    target_protein: string;
    intervention_type: string;
    magnitude: number;
    context?: PlatformContextPayload;
  }) => apiClient.post("/api/v1/platform/causal/intervene", payload),
  runMtieV2: (payload: {
    gene_symbol: string;
    wildtype_aa: string;
    position: number;
    mutant_aa: string;
    context?: PlatformContextPayload;
    candidate_partners?: string[];
  }) => apiClient.post("/api/v1/platform/mutation/mtie-v2", payload),
  rankEdaleExperiments: (
    hypotheses: Array<{
      id: string;
      prior_probability: number;
      mechanism: string;
    }>,
    cost_weight_lambda: number,
  ) =>
    apiClient.post("/api/v1/platform/edale/design", {
      hypotheses,
      cost_weight_lambda,
    }),
  updateEdalePosterior: (
    prior_probabilities: number[],
    likelihood_positive: number[],
    observed_positive: boolean,
  ) =>
    apiClient.post("/api/v1/platform/edale/update", {
      prior_probabilities,
      likelihood_positive,
      observed_positive,
    }),
  runFlagshipDiscovery: (payload: {
    protein_symbol: string;
    partner_symbol: string;
    wildtype_aa: string;
    position: number;
    mutant_aa: string;
    tissue: string;
    cell_type: string;
    treatment: string;
  }) => apiClient.post("/api/v1/platform/discovery/flagship", payload),
  listGovernanceModels: () =>
    apiClient.get("/api/v1/platform/governance/models"),
  listGovernanceAudit: (model_id?: string) =>
    apiClient.get("/api/v1/platform/governance/audit", {
      params: model_id ? { model_id } : undefined,
    }),
  exportGovernanceAudit: () =>
    apiClient.get("/api/v1/platform/governance/audit/export"),
  promoteGovernanceModel: (payload: {
    model_id: string;
    target_level: "L0" | "L1" | "L2" | "L3" | "L4";
    approved_by: string;
    rationale: string;
    evidence_tier?: string;
    dataset_version?: string;
    benchmark_version?: string;
  }) => apiClient.post("/api/v1/platform/governance/promote", payload),
  rollbackGovernanceModel: (payload: {
    model_id: string;
    approved_by: string;
    rationale: string;
  }) => apiClient.post("/api/v1/platform/governance/rollback", payload),
  runMasterBenchmarks: () =>
    apiClient.get("/api/v1/platform/benchmarks/master"),
};
