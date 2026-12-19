"use client";

import React, { useState } from "react";
import { PanelCard } from "@protea/ui";
import { Activity } from "lucide-react";
import {
  EvidenceBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { extractApiError, twinSimApi } from "@/lib/api";
import type { StudioWorkspaceProps } from "@/lib/types";

export function SimulationTwinWorkspace({
  onLog,
  onApiError,
}: StudioWorkspaceProps) {
  const [durationHours, setDurationHours] = useState(24);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [twinsData, setTwinsData] = useState<Record<string, unknown> | null>(
    null,
  );
  const [simData, setSimData] = useState<Record<string, unknown> | null>(null);

  const loadTwins = async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const res = await twinSimApi.listTwins();
      setTwinsData(res.data);
      onLog?.("[DIT] Loaded registered cellular digital twins");
    } catch (err) {
      const msg = extractApiError(err, "Digital twin lookup failed");
      setError(msg);
      onApiError?.(msg);
    } finally {
      setLoading(false);
    }
  };

  const runOdeSimulation = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await twinSimApi.runSimBenchmarks();
      setSimData(res.data);
      onLog?.(
        `[CSE] Ran BioModels MAPK ODE simulation benchmark (${durationHours}h horizon)`,
      );
    } catch (err) {
      const msg = extractApiError(err, "Cellular simulation failed");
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
          <Activity className="h-5 w-5 text-violet-400" />
          <h2 className="text-lg font-semibold text-white">
            Digital Interactome Twin & Cellular Simulation (DIT + CSE)
          </h2>
        </div>
        <div className="flex space-x-2">
          <EvidenceBadge
            evidenceClass="simulation_output"
            suffix="LSODA / RK45"
          />
          <EvidenceBadge evidenceClass="curated_database" suffix="BioModels" />
        </div>
      </div>

      <PanelCard
        title="Non-Destructive Twin Branches & ODE Pathway Solvers"
        subtitle="Mutations branch state snapshots without overwriting WT references"
      >
        <div className="flex flex-wrap gap-3 items-center">
          <button
            onClick={loadTwins}
            disabled={loading}
            className="bg-slate-800 hover:bg-slate-700 text-slate-100 rounded px-4 py-2 text-xs font-mono"
          >
            Inspect Twin Registry
          </button>
          <input
            type="number"
            min={1}
            max={168}
            value={durationHours}
            onChange={(e) => setDurationHours(Number(e.target.value))}
            className="w-24 bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
          />
          <button
            onClick={runOdeSimulation}
            disabled={loading}
            className="bg-violet-600 hover:bg-violet-500 text-white rounded px-4 py-2 text-xs font-mono font-semibold"
          >
            Run ODE Identifiability & Cross-Check
          </button>
        </div>
      </PanelCard>

      <WorkspaceStateBanner
        loading={loading}
        error={error}
        empty={!twinsData && !simData}
      />

      {(twinsData || simData) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {twinsData && (
            <PanelCard
              title="Digital Interactome Twins"
              subtitle="Versioned cellular contexts"
            >
              <pre className="text-[11px] font-mono text-slate-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(twinsData, null, 2)}
              </pre>
            </PanelCard>
          )}
          {simData && (
            <PanelCard
              title="CSE ODE Verification Output"
              subtitle="Numerical simulation trajectory & Fisher bounds"
            >
              <pre className="text-[11px] font-mono text-violet-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(simData, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}
    </div>
  );
}
