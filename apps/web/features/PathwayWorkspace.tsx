"use client";

import React, { useState } from "react";
import { PanelCard } from "@protea/ui";
import { GitBranch } from "lucide-react";
import {
  EvidenceBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { extractApiError, pathwayApi } from "@/lib/api";
import type { StudioWorkspaceProps } from "@/lib/types";

export function PathwayWorkspace({ onLog, onApiError }: StudioWorkspaceProps) {
  const [geneInput, setGeneInput] = useState(
    "EGFR, BRAF, MAP2K1, MAPK1, PIK3CA, AKT1",
  );
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Record<string, unknown> | null>(null);

  const genesList = () =>
    geneInput
      .split(",")
      .map((s) => s.trim().toUpperCase())
      .filter(Boolean);

  const runEnrichment = async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const res = await pathwayApi.enrichment(genesList());
      setResult(res.data);
      onLog?.("[PaIE] Executed pathway enrichment analysis");
    } catch (err) {
      const msg = extractApiError(err, "Pathway enrichment failed");
      setError(msg);
      onApiError?.(msg);
    } finally {
      setLoading(false);
    }
  };

  const runCausalPathway = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await pathwayApi.causalAnalysis(genesList());
      setResult(res.data);
      onLog?.("[PaIE] Executed causal signaling pathway reconstruction");
    } catch (err) {
      setError(extractApiError(err, "Causal pathway analysis failed"));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center space-x-2">
          <GitBranch className="h-5 w-5 text-indigo-400" />
          <h2 className="text-lg font-semibold text-white">
            Pathway Intelligence Engine (PaIE)
          </h2>
        </div>
        <EvidenceBadge evidenceClass="mechanistic_inference" />
      </div>

      <PanelCard
        title="Gene-Set Enrichment & Causal Pathway Topology"
        subtitle="Test over-representation and upstream/downstream regulatory structure"
      >
        <div className="flex flex-wrap gap-3">
          <input
            value={geneInput}
            onChange={(e) => setGeneInput(e.target.value)}
            className="flex-1 bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
          />
          <button
            onClick={runEnrichment}
            disabled={loading}
            className="bg-indigo-600 hover:bg-indigo-500 text-white rounded px-4 py-2 text-xs font-mono font-semibold"
          >
            Run Enrichment
          </button>
          <button
            onClick={runCausalPathway}
            disabled={loading}
            className="bg-slate-800 hover:bg-slate-700 text-slate-100 rounded px-4 py-2 text-xs font-mono"
          >
            Causal Reconstruction
          </button>
        </div>
      </PanelCard>

      <WorkspaceStateBanner loading={loading} error={error} empty={!result} />

      {result && (
        <PanelCard
          title="Pathway Analysis Output"
          subtitle="Enriched terms and graph structure"
        >
          <pre className="text-[11px] font-mono text-indigo-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-80 overflow-auto">
            {JSON.stringify(result, null, 2)}
          </pre>
        </PanelCard>
      )}
    </div>
  );
}
