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
