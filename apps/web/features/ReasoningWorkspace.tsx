"use client";

import React, { useState } from "react";
import { PanelCard } from "@protea/ui";
import { Compass } from "lucide-react";
import {
  EvidenceBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { extractApiError, platformApi, reasoningApi } from "@/lib/api";
import type { StudioWorkspaceProps } from "@/lib/types";

export function ReasoningWorkspace({
  onLog,
  onApiError,
}: StudioWorkspaceProps) {
  const [question, setQuestion] = useState(
    "Why does EGFR T790M cause bypass resistance through ERBB3/PIK3CA signaling?",
  );
  const [targetGene, setTargetGene] = useState("EGFR");
  const [intervention, setIntervention] = useState("inhibition");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [reasonResult, setReasonResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [cpieResult, setCpieResult] = useState<Record<string, unknown> | null>(
    null,
  );

  const runReasoning = async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const [r1, r2] = await Promise.allSettled([
        reasoningApi.queryMechanism(question),
        platformApi.runCausalIntervention({
          target_protein: targetGene,
          intervention_type: intervention,
          magnitude: 0.85,
          context: { tissue: "Lung", disease: "NSCLC" },
        }),
      ]);
      if (r1.status === "fulfilled") setReasonResult(r1.value.data);
      if (r2.status === "fulfilled") setCpieResult(r2.value.data);
      if (r1.status === "rejected" && r2.status === "rejected") {
        throw r1.reason;
      }
      onLog?.(`[BRE/CPIE] Mechanistic reasoning + do(${targetGene}) executed`);
    } catch (err) {
      const msg = extractApiError(err, "Biological reasoning failed");
      setError(msg);
      onApiError?.(msg);
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center space-x-2">
          <Compass className="h-5 w-5 text-indigo-400" />
          <h2 className="text-lg font-semibold text-white">
            Biological Reasoning & Causal Perturbation (BRE + CPIE-A/B)
          </h2>
        </div>
        <div className="flex space-x-2">
          <EvidenceBadge evidenceClass="mechanistic_inference" />
          <EvidenceBadge evidenceClass="hypothesis" />
        </div>
      </div>

      <PanelCard
        title="Mechanistic Question & Pearl do(X) Surgery"
        subtitle="Separates causal intervention graph surgery (CPIE-A) from direct observational correlation"
      >
        <div className="space-y-3">
          <input
            value={question}
            onChange={(e) => setQuestion(e.target.value)}
            className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
          />
          <div className="flex flex-wrap gap-3">
            <input
              value={targetGene}
              onChange={(e) => setTargetGene(e.target.value)}
              className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100 w-36"
            />
            <select
              value={intervention}
              onChange={(e) => setIntervention(e.target.value)}
              className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
            >
              <option value="inhibition">Inhibition</option>
              <option value="knockout">Knockout</option>
              <option value="overexpression">Overexpression</option>
            </select>
            <button
              onClick={runReasoning}
              disabled={loading}
              className="bg-indigo-600 hover:bg-indigo-500 text-white rounded px-4 py-2 text-xs font-mono font-semibold"
            >
              Evaluate Mechanism & do(X)
            </button>
          </div>
        </div>
      </PanelCard>

      <WorkspaceStateBanner
        loading={loading}
        error={error}
        empty={!reasonResult && !cpieResult}
      />

      {(reasonResult || cpieResult) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {reasonResult && (
            <PanelCard
              title="BRE Hypothesis Synthesis"
              subtitle="Evidence-weighted competing biological hypotheses"
            >
              <pre className="text-[11px] font-mono text-slate-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(reasonResult, null, 2)}
              </pre>
            </PanelCard>
          )}
          {cpieResult && (
            <PanelCard
              title="CPIE Causal Intervention Trace"
              subtitle="Do-calculus downstream deltas & compensatory bypass"
            >
              <pre className="text-[11px] font-mono text-indigo-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(cpieResult, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}
    </div>
  );
}
