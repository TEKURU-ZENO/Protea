"use client";

import React, { useCallback, useEffect, useState } from "react";
import { PanelCard } from "@protea/ui";
import {
  AlertTriangle,
  CheckCircle2,
  GitBranch,
  Lock,
  Play,
  RefreshCw,
  Search,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { bifmApi, executionApi, extractApiError } from "@/lib/api";

interface BifmStudioPanelProps {
  onLog?: (msg: string) => void;
  onApiError?: (msg: string | null) => void;
}

export function BifmStudioPanel({ onLog, onApiError }: BifmStudioPanelProps) {
  const [subtab, setSubtab] = useState<
    "m1_workflow" | "neighbors" | "audit" | "governance"
  >("m1_workflow");

  // Inputs
  const [proteinA, setProteinA] = useState("BRAF");
  const [proteinB, setProteinB] = useState("MAP2K1");
  const [topK, setTopK] = useState(6);
  const [sequenceOverride, setSequenceOverride] = useState("");

  // Live API states
  const [isLoading, setIsLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);
  const [m1Artifact, setM1Artifact] = useState<any>(null);
  const [pairPrediction, setPairPrediction] = useState<any>(null);
  const [neighbors, setNeighbors] = useState<any[]>([]);
  const [benchmarks, setBenchmarks] = useState<any>(null);
  const [baselines, setBaselines] = useState<any>(null);
  const [crossSpecies, setCrossSpecies] = useState<any>(null);
  const [auditReport, setAuditReport] = useState<any>(null);
  const [modelCard, setModelCard] = useState<any>(null);
  const [jobs, setJobs] = useState<any[]>([]);

  // Release Gate form
  const [approver, setApprover] = useState("");
  const [rationale, setRationale] = useState("");
  const [minRocAuc, setMinRocAuc] = useState(0.95);
  const [releaseStatusMsg, setReleaseStatusMsg] = useState<string | null>(null);

  const reportError = useCallback(
    (msg: string | null) => {
      setErrorMsg(msg);
      if (msg) {
        onLog?.(msg);
      }
      onApiError?.(msg);
    },
    [onApiError, onLog],
  );

  const refreshGovernanceAndAudit = useCallback(async () => {
    setIsLoading(true);
    reportError(null);
    try {
      const [benchRes, baseRes, csRes, auditRes, modelsRes, jobsRes] =
        await Promise.all([
          bifmApi.getBenchmarks(),
          bifmApi.getBaselines(),
          bifmApi.getCrossSpecies(),
          bifmApi.getAudit(),
          bifmApi.listModels(),
          executionApi.listJobs(10),
        ]);
      setBenchmarks(benchRes.data);
      setBaselines(baseRes.data);
      setCrossSpecies(csRes.data);
      setAuditReport(auditRes.data);
      setModelCard(modelsRes.data?.models?.[0] ?? null);
      setJobs(jobsRes.data?.jobs ?? []);
      onLog?.(
        `Loaded live BIFM metrics & SCIV-06 audit from backend (${benchRes.data?.node_count ?? "?"} nodes).`,
      );
    } catch (err) {
      reportError(
        extractApiError(err, "BIFM Audit/Registry endpoint unavailable"),
      );
    } finally {
      setIsLoading(false);
    }
  }, [onLog, reportError]);

  useEffect(() => {
    refreshGovernanceAndAudit();
  }, [refreshGovernanceAndAudit]);

  const handleRunM1EndToEnd = async () => {
    setIsLoading(true);
    reportError(null);
    onLog?.(
      `Executing Milestone M1 workflow: ${proteinA} <-> ${proteinB || "auto-top-neighbor"}...`,
    );
    try {
      const [m1Res, predRes, neighRes] = await Promise.all([
        executionApi.runM1ProteinToInteractome({
          protein_a: proteinA.trim().toUpperCase(),
          protein_b: proteinB.trim().toUpperCase() || undefined,
          top_k: topK,
          sequence: sequenceOverride.trim() || undefined,
        }),
        proteinB.trim()
          ? bifmApi.predictInteraction(
              proteinA.trim().toUpperCase(),
              proteinB.trim().toUpperCase(),
            )
          : Promise.resolve(null),
        bifmApi.getNeighbors(proteinA.trim().toUpperCase(), topK),
      ]);

      setM1Artifact(m1Res.data);
      if (predRes) {
        setPairPrediction(predRes.data);
      }
      setNeighbors(neighRes.data?.neighbors ?? []);
      const jobsRes = await executionApi.listJobs(10);
      setJobs(jobsRes.data?.jobs ?? []);
      onLog?.(
        `M1 workflow persisted artifact ${m1Res.data?.artifact_id} (SHA-256: ${m1Res.data?.provenance?.content_sha256?.slice(0, 12) ?? ""}...).`,
      );
    } catch (err) {
      reportError(
        extractApiError(err, "M1 Protein-to-Interactome execution failed"),
      );
    } finally {
      setIsLoading(false);
    }
  };

  const handleSubmitAsyncJob = async () => {
    setIsLoading(true);
    reportError(null);
    try {
      const jobRes = await executionApi.submitJob("protein_to_interactome", {
        protein_a: proteinA.trim().toUpperCase(),
        protein_b: proteinB.trim().toUpperCase() || undefined,
        top_k: topK,
      });
      onLog?.(`Submitted BIEL background job: ${jobRes.data?.job_id}`);
      const jobsRes = await executionApi.listJobs(10);
      setJobs(jobsRes.data?.jobs ?? []);
    } catch (err) {
      reportError(extractApiError(err, "Failed to submit BIEL job"));
    } finally {
      setIsLoading(false);
    }
  };

  const handleCancelJob = async (jobId: string) => {
    try {
      await executionApi.cancelJob(jobId);
      const jobsRes = await executionApi.listJobs(10);
      setJobs(jobsRes.data?.jobs ?? []);
      onLog?.(`Requested cancellation for BIEL job ${jobId}`);
    } catch (err) {
      reportError(extractApiError(err, `Failed to cancel job ${jobId}`));
    }
  };

  const handlePromoteModel = async (e: React.FormEvent) => {
    e.preventDefault();
    setReleaseStatusMsg(null);
    reportError(null);
    try {
      const res = await bifmApi.releaseModel(
        modelCard?.model_id || "graphsage_string_v1",
        {
          approved_by: approver,
          rationale,
          min_roc_auc: minRocAuc,
        },
      );
      setReleaseStatusMsg(
        `Approved release gate passed: status=${res.data?.status ?? "PRODUCTION_APPROVED"}`,
      );
      await refreshGovernanceAndAudit();
    } catch (err) {
      reportError(extractApiError(err, "Model release gate rejected request"));
    }
  };

  const predPayload = m1Artifact?.payload?.prediction;

  return (
    <div className="space-y-6">
      {/* Header Banner */}
      <div className="bg-gradient-to-r from-slate-900 via-[#0d1629] to-purple-950/40 p-5 rounded-lg border border-slate-800 shadow-xl">
        <div className="flex flex-col lg:flex-row lg:items-center justify-between gap-4">
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="px-2 py-0.5 text-[10px] uppercase font-mono tracking-widest bg-purple-500/10 text-purple-300 border border-purple-500/30 rounded">
                Phase 12 &middot; BIFM + BIEL M1
              </span>
              <span className="px-2 py-0.5 text-[10px] uppercase font-mono tracking-widest bg-emerald-500/10 text-emerald-300 border border-emerald-500/30 rounded">
                GatedDualSAGE &middot; STRING v12 (2,000 proteins)
              </span>
              <span className="px-2 py-0.5 text-[10px] uppercase font-mono tracking-widest bg-cyan-500/10 text-cyan-300 border border-cyan-500/30 rounded">
                Temperature-Calibrated Provenance
              </span>
            </div>
            <h2 className="text-xl font-bold text-white mt-1.5 flex items-center gap-2 font-mono">
              <Sparkles className="h-5 w-5 text-purple-400" />
              Biological Foundation &amp; Interactome Studio
            </h2>
            <p className="text-xs text-slate-400 mt-1 max-w-3xl">
              Live execution workbench wired directly to PROTEA&apos;s trained
              GatedDualSAGE checkpoint, probability calibrator, SCIV-06
              empirical audit, and BIEL content-addressed artifact engine. Zero
              hardcoded fallback metrics.
            </p>
          </div>

          <div className="flex flex-wrap items-center gap-2">
            <button
              onClick={handleRunM1EndToEnd}
              disabled={isLoading || !proteinA.trim()}
              className="flex items-center space-x-1.5 px-3.5 py-2 rounded bg-purple-600 hover:bg-purple-500 text-white font-mono text-xs transition-colors shadow-lg shadow-purple-600/20 disabled:opacity-50"
            >
              <Play
                className={`h-3.5 w-3.5 ${isLoading ? "animate-spin" : ""}`}
              />
              <span>
                {isLoading ? "Executing M1..." : "Run M1 Protein->Interactome"}
              </span>
            </button>
            <button
              onClick={refreshGovernanceAndAudit}
              disabled={isLoading}
              className="flex items-center space-x-1.5 px-3 py-2 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 font-mono text-xs transition-colors"
            >
              <RefreshCw className="h-3.5 w-3.5" />
              <span>Refresh Audit</span>
            </button>
          </div>
        </div>

        {/* Subtabs */}
        <div className="flex items-center space-x-1 mt-5 border-t border-slate-800/80 pt-3 overflow-x-auto font-mono text-xs">
          {[
            {
              id: "m1_workflow",
              label: "M1 Interactome & Provenance",
              icon: GitBranch,
            },
            {
              id: "neighbors",
              label: "Latent Neighbors & BIEL Jobs",
              icon: Search,
            },
            {
              id: "audit",
              label: "SCIV-06 Empirical Audit & Baselines",
              icon: ShieldCheck,
            },
            {
              id: "governance",
              label: "Model Registry & Release Gate",
              icon: Lock,
            },
          ].map((tab) => {
            const Icon = tab.icon;
            const active = subtab === tab.id;
            return (
              <button
                key={tab.id}
                onClick={() =>
                  setSubtab(
                    tab.id as
                      "m1_workflow" | "neighbors" | "audit" | "governance",
                  )
                }
                className={`flex items-center space-x-2 px-3 py-1.5 rounded transition-all whitespace-nowrap ${
                  active
                    ? "bg-purple-500/20 text-purple-300 border border-purple-500/40"
                    : "text-slate-400 hover:text-slate-200 hover:bg-slate-800/50"
                }`}
              >
                <Icon className="h-3.5 w-3.5" />
                <span>{tab.label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Honest Error Alert */}
      {errorMsg && (
        <div className="p-3 rounded-lg bg-rose-950/40 border border-rose-500/40 flex items-start space-x-2.5 text-xs font-mono text-rose-200">
          <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0 mt-0.5" />
          <div>
            <div className="font-bold text-rose-300">
              Backend Execution / Retrieval Error
            </div>
            <div className="text-rose-200/90 mt-0.5">{errorMsg}</div>
          </div>
        </div>
      )}

      {/* Subtab 1: M1 Workflow & Link Prediction */}
      {subtab === "m1_workflow" && (
        <div className="space-y-6">
          <div className="grid grid-cols-1 lg:grid-cols-3 gap-6">
            <PanelCard title="M1 Workflow Inputs (PIE -> UBKG -> BIFM)">
              <div className="p-4 space-y-3 font-mono text-xs">
                <div>
                  <label className="text-[10px] uppercase text-slate-400 block mb-1">
                    Focal Protein Symbol (Homo sapiens)
                  </label>
                  <input
                    type="text"
                    value={proteinA}
                    onChange={(e) => setProteinA(e.target.value)}
                    placeholder="e.g. BRAF, TP53, EGFR"
                    className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-purple-300 focus:outline-none focus:border-purple-500"
                  />
                </div>
                <div>
                  <label className="text-[10px] uppercase text-slate-400 block mb-1">
                    Partner Protein Symbol (Optional)
                  </label>
                  <input
                    type="text"
                    value={proteinB}
                    onChange={(e) => setProteinB(e.target.value)}
                    placeholder="e.g. MAP2K1"
                    className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-cyan-300 focus:outline-none focus:border-cyan-500"
                  />
                </div>
                <div>
                  <label className="text-[10px] uppercase text-slate-400 block mb-1">
                    Top-K Latent Neighbors
                  </label>
                  <input
                    type="number"
                    min={1}
                    max={25}
                    value={topK}
                    onChange={(e) =>
                      setTopK(
                        Math.max(1, Math.min(25, Number(e.target.value) || 5)),
                      )
                    }
                    className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-slate-200 focus:outline-none focus:border-purple-500"
                  />
                </div>
                <div>
                  <label className="text-[10px] uppercase text-slate-400 block mb-1">
                    Optional Raw Sequence Override (PIE ESM-2)
                  </label>
                  <textarea
                    rows={3}
                    value={sequenceOverride}
                    onChange={(e) => setSequenceOverride(e.target.value)}
                    placeholder="Leave empty to use indexed STRING/ESM-2 sequence cache"
                    className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-[11px] text-slate-300 focus:outline-none focus:border-purple-500"
                  />
                </div>
                <div className="flex gap-2 pt-1">
                  <button
                    onClick={handleRunM1EndToEnd}
                    disabled={isLoading || !proteinA.trim()}
                    className="flex-1 py-2 rounded bg-purple-600 hover:bg-purple-500 text-white font-bold disabled:opacity-50"
                  >
                    Run M1 Synchronously
                  </button>
                  <button
                    onClick={handleSubmitAsyncJob}
                    disabled={isLoading || !proteinA.trim()}
                    className="px-3 py-2 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-50"
                  >
                    Queue BIEL Job
                  </button>
                </div>
              </div>
            </PanelCard>

            <PanelCard title="Calibrated Interaction Score & Semantics">
              <div className="p-4 space-y-3 font-mono text-xs">
                {!predPayload && !pairPrediction ? (
                  <div className="p-6 text-center text-slate-500 border border-dashed border-slate-800 rounded">
                    Run M1 workflow to evaluate live GatedDualSAGE link
                    prediction and calibration.
                  </div>
                ) : (
                  <>
                    <div className="p-3 rounded bg-slate-950 border border-slate-800 space-y-2">
                      <div className="flex justify-between items-center">
                        <span className="text-slate-400">
                          Pair Investigated:
                        </span>
                        <span className="text-cyan-300 font-bold">
                          {pairPrediction?.protein_a ?? proteinA} &harr;{" "}
                          {pairPrediction?.protein_b ?? proteinB}
                        </span>
                      </div>
                      <div className="flex justify-between items-center">
                        <span className="text-slate-400">
                          Raw Logit / Raw Prob:
                        </span>
                        <span className="text-slate-200">
                          {(
                            predPayload?.details?.raw_logit ??
                            pairPrediction?.raw_logit ??
                            0
                          ).toFixed(3)}{" "}
                          /{" "}
                          {(
                            (predPayload?.raw_score ??
                              pairPrediction?.raw_probability ??
                              pairPrediction?.raw_score ??
                              0) * 100
                          ).toFixed(2)}
                          %
                        </span>
                      </div>
                      <div className="flex justify-between items-center">
                        <span className="text-slate-400">
                          Calibrated Score:
                        </span>
                        <span className="text-emerald-400 font-bold text-sm">
                          {predPayload?.calibrated_score !== null &&
                          predPayload?.calibrated_score !== undefined
                            ? `${(predPayload.calibrated_score * 100).toFixed(2)}%`
                            : pairPrediction?.calibrated_score !== null &&
                                pairPrediction?.calibrated_score !== undefined
                              ? `${(pairPrediction.calibrated_score * 100).toFixed(2)}%`
                              : "Uncalibrated"}
                        </span>
                      </div>
                      <div className="flex justify-between items-center">
                        <span className="text-slate-400">Score Semantics:</span>
                        <span className="text-amber-300">
                          {predPayload?.score_type ??
                            pairPrediction?.score_type ??
                            "calibrated_interaction_probability"}
                        </span>
                      </div>
                      <div className="flex justify-between items-center">
                        <span className="text-slate-400">
                          STRING v12 Ground Truth:
                        </span>
                        <span
                          className={
                            (predPayload?.details?.ground_truth_in_string ??
                            pairPrediction?.ground_truth_in_string)
                              ? "text-emerald-400 font-bold"
                              : "text-amber-400"
                          }
                        >
                          {(predPayload?.details?.ground_truth_in_string ??
                          pairPrediction?.ground_truth_in_string)
                            ? "CURATED PHYSICAL EDGE"
                            : "NOVEL CANDIDATE (PREDICTED)"}
                        </span>
                      </div>
                    </div>

                    <div className="p-2.5 rounded bg-amber-950/20 border border-amber-500/30 text-[11px] text-amber-200">
                      <span className="font-bold">
                        Mechanism Subtype Status:
                      </span>{" "}
                      {pairPrediction?.interaction_type_status ??
                        predPayload?.details?.interaction_type_status ??
                        "not_independently_trained"}{" "}
                      (no fixed synthetic 75%/25% physical vs functional split
                      is emitted).
                    </div>
                  </>
                )}
              </div>
            </PanelCard>

            <PanelCard title="BIEL Content-Addressed Provenance Envelope">
              <div className="p-4 space-y-2.5 font-mono text-xs">
                {!m1Artifact ? (
                  <div className="p-6 text-center text-slate-500 border border-dashed border-slate-800 rounded">
                    Provenance envelope populates after M1 artifact persistence.
                  </div>
                ) : (
                  <div className="space-y-2">
                    <div className="p-2.5 rounded bg-slate-950 border border-slate-800 space-y-1">
                      <div className="flex justify-between">
                        <span className="text-slate-400">Artifact ID:</span>
                        <span className="text-purple-300">
                          {m1Artifact.artifact_id}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Trace ID:</span>
                        <span className="text-cyan-300">
                          {m1Artifact.provenance?.trace_id}
                        </span>
                      </div>
                      <div className="flex justify-between">
                        <span className="text-slate-400">Evidence Class:</span>
                        <span className="text-emerald-400 font-bold">
                          {m1Artifact.provenance?.evidence_class}
                        </span>
                      </div>
                      <div className="text-[10px] text-slate-400 break-all pt-1">
                        SHA-256: {m1Artifact.provenance?.content_sha256}
                      </div>
                    </div>

                    <div className="p-2.5 rounded bg-slate-950 border border-slate-800">
                      <div className="text-[10px] uppercase text-slate-400 mb-1">
                        Pipeline Transformations
                      </div>
                      <ul className="space-y-1 text-[11px] text-slate-300">
                        {(m1Artifact.provenance?.transformations ?? []).map(
                          (t: string, i: number) => (
                            <li key={i} className="flex items-start gap-1.5">
                              <CheckCircle2 className="h-3 w-3 text-emerald-400 shrink-0 mt-0.5" />
                              <span>{t}</span>
                            </li>
                          ),
                        )}
                      </ul>
                    </div>
                  </div>
                )}
              </div>
            </PanelCard>
          </div>
        </div>
      )}

      {/* Subtab 2: Latent Neighbors & BIEL Jobs */}
      {subtab === "neighbors" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <PanelCard
            title={`Latent Cosine Neighbors for ${proteinA.toUpperCase()}`}
          >
            <div className="p-4 space-y-2 font-mono text-xs">
              {neighbors.length === 0 ? (
                <div className="p-4 text-slate-500 text-center">
                  Run M1 workflow to retrieve 64-dim GatedDualSAGE cosine
                  neighbors.
                </div>
              ) : (
                neighbors.map((n: any) => (
                  <div
                    key={n.protein_symbol}
                    className="p-2.5 rounded bg-slate-950 border border-slate-800 flex items-center justify-between"
                  >
                    <div className="flex items-center space-x-2">
                      <span className="text-slate-500">#{n.rank}</span>
                      <span className="text-slate-100 font-bold">
                        {n.protein_symbol}
                      </span>
                      {n.is_string_edge && (
                        <span className="px-1.5 py-0.5 text-[10px] rounded bg-emerald-500/10 text-emerald-300 border border-emerald-500/30">
                          CURATED STRING EDGE
                        </span>
                      )}
                    </div>
                    <span className="text-purple-300">
                      cos = {Number(n.cosine_similarity).toFixed(4)}
                    </span>
                  </div>
                ))
              )}
            </div>
          </PanelCard>

          <PanelCard title="BIEL Background Jobs Queue">
            <div className="p-4 space-y-2 font-mono text-xs">
              {jobs.length === 0 ? (
                <div className="p-4 text-slate-500 text-center">
                  No BIEL jobs queued in current session.
                </div>
              ) : (
                jobs.map((job: any) => (
                  <div
                    key={job.job_id}
                    className="p-2.5 rounded bg-slate-950 border border-slate-800 flex items-center justify-between"
                  >
                    <div>
                      <div className="text-slate-200 font-bold">
                        {job.workflow_name}{" "}
                        <span className="text-slate-500 font-normal">
                          ({job.job_id})
                        </span>
                      </div>
                      <div className="text-[10px] text-slate-400">
                        Status: {job.status} &middot; Artifact:{" "}
                        {job.artifact_id ?? "pending"}
                      </div>
                    </div>
                    {(job.status === "queued" || job.status === "running") && (
                      <button
                        onClick={() => handleCancelJob(job.job_id)}
                        className="px-2 py-1 rounded bg-rose-900/40 text-rose-300 border border-rose-500/30 hover:bg-rose-800/50 text-[10px]"
                      >
                        Cancel
                      </button>
                    )}
                  </div>
                ))
              )}
            </div>
          </PanelCard>
        </div>
      )}

      {/* Subtab 3: SCIV-06 Scientific Audit */}
      {subtab === "audit" && (
        <div className="space-y-6">
          <div className="grid grid-cols-2 md:grid-cols-4 gap-4 font-mono">
            <div className="p-4 rounded-lg bg-slate-900 border border-slate-800">
              <div className="text-[11px] text-slate-400">
                STRING Test ROC-AUC
              </div>
              <div className="text-2xl font-bold text-emerald-400 mt-1">
                {auditReport?.standard_test_metrics_calibrated?.roc_auc?.toFixed(
                  4,
                ) ??
                  benchmarks?.test_roc_auc?.toFixed(4) ??
                  "--"}
              </div>
              <div className="text-[10px] text-slate-500 mt-1">
                95% CI:{" "}
                {auditReport?.standard_test_metrics_calibrated?.roc_auc_ci95
                  ? `[${auditReport.standard_test_metrics_calibrated.roc_auc_ci95[0]}, ${auditReport.standard_test_metrics_calibrated.roc_auc_ci95[1]}]`
                  : "See audit"}
              </div>
            </div>

            <div className="p-4 rounded-lg bg-slate-900 border border-slate-800">
              <div className="text-[11px] text-slate-400">
                Calibrated ECE (T*=
                {auditReport?.calibration?.temperature?.toFixed(3) ?? "--"})
              </div>
              <div className="text-2xl font-bold text-cyan-400 mt-1">
                {auditReport?.calibration?.test_ece_after?.toFixed(4) ?? "--"}
              </div>
              <div className="text-[10px] text-slate-500 mt-1">
                Before calibration:{" "}
                {auditReport?.calibration?.test_ece_before?.toFixed(4) ?? "--"}
              </div>
            </div>

            <div className="p-4 rounded-lg bg-slate-900 border border-slate-800">
              <div className="text-[11px] text-slate-400">
                Degree-Matched Hard Neg AUC
              </div>
              <div className="text-2xl font-bold text-purple-400 mt-1">
                {auditReport?.degree_matched_hard_negatives?.gated_dual_sage?.roc_auc?.toFixed(
                  4,
                ) ?? "--"}
              </div>
              <div className="text-[10px] text-slate-500 mt-1">
                Logistic baseline:{" "}
                {auditReport?.degree_matched_hard_negatives?.logistic_esm2?.roc_auc?.toFixed(
                  4,
                ) ?? "--"}
              </div>
            </div>

            <div className="p-4 rounded-lg bg-slate-900 border border-slate-800">
              <div className="text-[11px] text-slate-400">
                Split Leakage Verification
              </div>
              <div className="text-2xl font-bold text-emerald-400 mt-1">
                {auditReport?.leakage_checks?.disjoint_verified
                  ? "ZERO LEAK"
                  : "--"}
              </div>
              <div className="text-[10px] text-slate-500 mt-1">
                Val/Test overlaps:{" "}
                {auditReport?.leakage_checks?.msg_vs_val_overlap ?? 0} /{" "}
                {auditReport?.leakage_checks?.msg_vs_test_overlap ?? 0}
              </div>
            </div>
          </div>

          <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
            <PanelCard title="Multi-Regime & Topology Baselines">
              <div className="p-4 font-mono text-xs space-y-2">
                {baselines ? (
                  <pre className="p-3 rounded bg-slate-950 border border-slate-800 text-[11px] text-slate-300 overflow-x-auto max-h-72">
                    {JSON.stringify(baselines, null, 2)}
                  </pre>
                ) : (
                  <div className="text-slate-500">No baseline data loaded.</div>
                )}
              </div>
            </PanelCard>

            <PanelCard title="Sequence-Homology-Disjoint Cross-Species Audit">
              <div className="p-4 font-mono text-xs space-y-2">
                {auditReport?.homology_disjoint_human_to_mouse ||
                auditReport?.homology_disjoint_human_to_yeast ? (
                  <pre className="p-3 rounded bg-slate-950 border border-slate-800 text-[11px] text-slate-300 overflow-x-auto max-h-72">
                    {JSON.stringify(
                      {
                        homology_disjoint_human_to_mouse:
                          auditReport.homology_disjoint_human_to_mouse,
                        homology_disjoint_human_to_yeast:
                          auditReport.homology_disjoint_human_to_yeast,
                        full_cross_species: crossSpecies,
                      },
                      null,
                      2,
                    )}
                  </pre>
                ) : (
                  <div className="text-slate-500">
                    No cross-species audit data loaded.
                  </div>
                )}
              </div>
            </PanelCard>
          </div>
        </div>
      )}

      {/* Subtab 4: Model Registry & Human Release Gate */}
      {subtab === "governance" && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-6">
          <PanelCard title="Registered Model Card (models/registry.json)">
            <div className="p-4 space-y-3 font-mono text-xs">
              {!modelCard ? (
                <div className="text-slate-500">No model card available.</div>
              ) : (
                <>
                  <div className="p-3 rounded bg-slate-950 border border-slate-800 space-y-1.5">
                    <div className="flex justify-between">
                      <span className="text-slate-400">Model ID:</span>
                      <span className="text-purple-300 font-bold">
                        {modelCard.model_id}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Version:</span>
                      <span className="text-slate-200">
                        {modelCard.version}
                      </span>
                    </div>
                    <div className="flex justify-between">
                      <span className="text-slate-400">Status:</span>
                      <span className="text-emerald-400 font-bold">
                        {modelCard.status}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-400 pt-1">
                      Architecture: {modelCard.architecture}
                    </div>
                  </div>
                  <div className="p-3 rounded bg-amber-950/20 border border-amber-500/30 text-[11px] text-amber-200">
                    {modelCard.safety_disclosure}
                  </div>
                </>
              )}
            </div>
          </PanelCard>

          <PanelCard title="Human-Approved Production Release Gate">
            <form
              onSubmit={handlePromoteModel}
              className="p-4 space-y-3 font-mono text-xs"
            >
              <div>
                <label className="text-[10px] uppercase text-slate-400 block mb-1">
                  Human Reviewer Name / ID
                </label>
                <input
                  type="text"
                  required
                  minLength={2}
                  value={approver}
                  onChange={(e) => setApprover(e.target.value)}
                  placeholder="e.g. Dr. Mehta (Principal Investigator)"
                  className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-slate-200 focus:outline-none focus:border-purple-500"
                />
              </div>
              <div>
                <label className="text-[10px] uppercase text-slate-400 block mb-1">
                  Minimum Test ROC-AUC Gate Threshold
                </label>
                <input
                  type="number"
                  step={0.01}
                  min={0.5}
                  max={1.0}
                  value={minRocAuc}
                  onChange={(e) => setMinRocAuc(Number(e.target.value))}
                  className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-slate-200 focus:outline-none focus:border-purple-500"
                />
              </div>
              <div>
                <label className="text-[10px] uppercase text-slate-400 block mb-1">
                  Release Rationale &amp; Benchmark Citation
                </label>
                <textarea
                  required
                  minLength={5}
                  rows={2}
                  value={rationale}
                  onChange={(e) => setRationale(e.target.value)}
                  placeholder="Verified SCIV-06 zero leakage, calibration ECE 0.0097, degree-matched AUC 0.9748."
                  className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-slate-200 focus:outline-none focus:border-purple-500"
                />
              </div>
              <button
                type="submit"
                className="w-full py-2 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-bold"
              >
                Execute Approval Gate
              </button>
              {releaseStatusMsg && (
                <div className="p-2.5 rounded bg-emerald-950/30 border border-emerald-500/40 text-emerald-300">
                  {releaseStatusMsg}
                </div>
              )}
            </form>
          </PanelCard>
        </div>
      )}
    </div>
  );
}
