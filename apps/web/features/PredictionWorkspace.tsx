"use client";

import React, { useState } from "react";
import { PanelCard } from "@protea/ui";
import { Share2 } from "lucide-react";
import {
  EvidenceBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { extractApiError, platformApi, predictionApi } from "@/lib/api";
import type { StudioWorkspaceProps } from "@/lib/types";

export function PredictionWorkspace({
  onLog,
  onApiError,
}: StudioWorkspaceProps) {
  const [source, setSource] = useState("BRAF");
  const [target, setTarget] = useState("MAP2K1");
  const [modelName, setModelName] = useState("graphsage");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [linkResult, setLinkResult] = useState<Record<string, unknown> | null>(
    null,
  );
  const [pimResult, setPimResult] = useState<Record<string, unknown> | null>(
    null,
  );

  const runPrediction = async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const [lRes, pRes] = await Promise.allSettled([
        predictionApi.predictLink(source, target, modelName),
        platformApi.runPimIntelligence(source, target),
      ]);
      if (lRes.status === "fulfilled") setLinkResult(lRes.value.data);
      if (pRes.status === "fulfilled") setPimResult(pRes.value.data);
      if (lRes.status === "rejected" && pRes.status === "rejected") {
        throw lRes.reason;
      }
      onLog?.(
        `[IPE] Predicted interaction ${source} <-> ${target} (${modelName})`,
      );
    } catch (err) {
      const msg = extractApiError(err, "Interaction prediction failed");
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
          <Share2 className="h-5 w-5 text-amber-400" />
          <h2 className="text-lg font-semibold text-white">
            Interaction Prediction & PIM-1..10 Suite
          </h2>
        </div>
        <EvidenceBadge
          evidenceClass="model_prediction"
          suffix="Provisional L2"
        />
      </div>

      <PanelCard
        title="Pairwise PPI Score & Multi-Category Interaction Assessment"
        subtitle="Scores binary physical probability alongside PIM domain, affinity & uncertainty"
      >
        <div className="grid grid-cols-1 md:grid-cols-4 gap-3">
          <input
            value={source}
            onChange={(e) => setSource(e.target.value)}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
            placeholder="Protein A"
          />
          <input
            value={target}
            onChange={(e) => setTarget(e.target.value)}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
            placeholder="Protein B"
          />
          <select
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
          >
            <option value="graphsage">GatedDualSAGE</option>
            <option value="gatv2">GATv2</option>
            <option value="graph_transformer">Graph Transformer</option>
          </select>
          <button
            onClick={runPrediction}
            disabled={loading}
            className="bg-amber-600 hover:bg-amber-500 text-white rounded px-4 py-2 text-xs font-mono font-semibold"
          >
            Predict Interaction
          </button>
        </div>
      </PanelCard>

      <WorkspaceStateBanner
        loading={loading}
        error={error}
        empty={!linkResult && !pimResult}
      />

      {(linkResult || pimResult) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {linkResult && (
            <PanelCard
              title="IPE Calibrated Link Score"
              subtitle="Calibrated score separate from experimental affinity"
            >
              <pre className="text-[11px] font-mono text-amber-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(linkResult, null, 2)}
              </pre>
            </PanelCard>
          )}
          {pimResult && (
            <PanelCard
              title="PIM-1..10 Taxonomy Decomposition"
              subtitle="Sequence, domain, context, and calibration provenance"
            >
              <pre className="text-[11px] font-mono text-slate-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(pimResult, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}
    </div>
  );
}
