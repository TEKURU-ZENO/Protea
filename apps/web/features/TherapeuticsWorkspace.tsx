"use client";

import React, { useState } from "react";
import { PanelCard } from "@protea/ui";
import { FlaskConical } from "lucide-react";
import {
  EvidenceBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { extractApiError, mtieApi, platformApi } from "@/lib/api";
import type { StudioWorkspaceProps } from "@/lib/types";

export function TherapeuticsWorkspace({
  onLog,
  onApiError,
}: StudioWorkspaceProps) {
  const [gene, setGene] = useState("BRAF");
  const [wtAa, setWtAa] = useState("V");
  const [pos, setPos] = useState(600);
  const [mutAa, setMutAa] = useState("E");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mtieData, setMtieData] = useState<Record<string, unknown> | null>(
    null,
  );
  const [benchData, setBenchData] = useState<Record<string, unknown> | null>(
    null,
  );

  const runMutationPipeline = async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const res = await platformApi.runMtieV2({
        gene_symbol: gene,
        wildtype_aa: wtAa,
        position: pos,
        mutant_aa: mutAa,
        candidate_partners: ["MAP2K1", "RAF1", "EGFR"],
      });
      setMtieData(res.data);
      onLog?.(
        `[MTIE] Analyzed ${gene} ${wtAa}${pos}${mutAa} rewiring & targets`,
      );
    } catch (err) {
      const msg = extractApiError(err, "MTIE variant analysis failed");
      setError(msg);
      onApiError?.(msg);
    } finally {
      setLoading(false);
    }
  };

  const runBenchmarks = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await mtieApi.runBenchmarks();
      setBenchData(res.data);
      onLog?.("[MTIE] Loaded SKEMPI 2.0 Hold_out_proteins & DDG evaluation");
    } catch (err) {
      setError(extractApiError(err, "MTIE benchmark run failed"));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center space-x-2">
          <FlaskConical className="h-5 w-5 text-rose-400" />
          <h2 className="text-lg font-semibold text-white">
            Mutation & Therapeutic Intelligence Engine (MTIE 2.0)
          </h2>
        </div>
        <div className="flex space-x-2">
          <EvidenceBadge evidenceClass="model_prediction" suffix="SKEMPI 2.0" />
          <EvidenceBadge
            evidenceClass="hypothesis"
            suffix="Therapeutic Targets"
          />
        </div>
      </div>

      <PanelCard
        title="Variant-to-Network-to-Therapeutic Hypothesis Pipeline"
        subtitle="Evaluates missense effects without overwriting baseline reference states"
      >
        <div className="grid grid-cols-2 md:grid-cols-6 gap-2">
          <input
            value={gene}
            onChange={(e) => setGene(e.target.value.toUpperCase())}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
            placeholder="Gene"
          />
          <input
            value={wtAa}
            onChange={(e) => setWtAa(e.target.value.toUpperCase())}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
            placeholder="WT AA"
          />
          <input
            type="number"
            value={pos}
            onChange={(e) => setPos(Number(e.target.value))}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
            placeholder="Position"
          />
          <input
            value={mutAa}
            onChange={(e) => setMutAa(e.target.value.toUpperCase())}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
            placeholder="Mut AA"
          />
          <button
            onClick={runMutationPipeline}
            disabled={loading}
            className="bg-rose-600 hover:bg-rose-500 text-white rounded px-3 py-2 text-xs font-mono font-semibold"
          >
            Analyze Variant
          </button>
          <button
            onClick={runBenchmarks}
            disabled={loading}
            className="bg-slate-800 hover:bg-slate-700 text-slate-100 rounded px-3 py-2 text-xs font-mono"
          >
            SKEMPI Metrics
          </button>
        </div>
      </PanelCard>

      <WorkspaceStateBanner
        loading={loading}
        error={error}
        empty={!mtieData && !benchData}
      />

      {(mtieData || benchData) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {mtieData && (
            <PanelCard
              title="Variant Branch & Rewiring"
              subtitle="Predicted stability & interactome deltas"
            >
              <pre className="text-[11px] font-mono text-rose-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(mtieData, null, 2)}
              </pre>
            </PanelCard>
          )}
          {benchData && (
            <PanelCard
              title="MTIE Validation Summary"
              subtitle="Empirical affinity & mutational ddG metrics"
            >
              <pre className="text-[11px] font-mono text-slate-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(benchData, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}
    </div>
  );
}
