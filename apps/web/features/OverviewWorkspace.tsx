"use client";

import React from "react";
import { PanelCard } from "@protea/ui";
import { Activity, Cpu, Database, ShieldCheck } from "lucide-react";
import { EvidenceBadge } from "@/components/EvidenceBadge";
import type { SystemHealthState } from "@/lib/types";

interface OverviewWorkspaceProps {
  systemStatus: SystemHealthState;
  apiOnline: boolean;
  logs: string[];
  onNavigateTab: (tab: string) => void;
}

export function OverviewWorkspace({
  systemStatus,
  apiOnline,
  logs,
  onNavigateTab,
}: OverviewWorkspaceProps) {
  return (
    <div className="space-y-6">
      <div className="p-6 rounded-xl bg-gradient-to-br from-[#0c162d] via-[#091224] to-[#050b18] border border-slate-800 shadow-lg">
        <div className="flex flex-wrap items-center justify-between gap-4">
          <div>
            <p className="text-[11px] font-mono uppercase tracking-widest text-emerald-400">
              PROTEA Computational Biology Platform · v2.0
            </p>
            <h2 className="text-2xl font-bold text-white mt-1">
              Biological Discovery & Verification Studio
            </h2>
            <p className="text-xs text-slate-400 mt-2 max-w-2xl">
              Unified workspace separating empirical observations, curated
              knowledge graphs, calibrated model predictions, mechanistic
              inferences, and numerical simulations.
            </p>
          </div>
          <div className="flex flex-wrap gap-2">
            <EvidenceBadge evidenceClass="observed_experimental" />
            <EvidenceBadge evidenceClass="curated_database" />
            <EvidenceBadge evidenceClass="model_prediction" />
            <EvidenceBadge evidenceClass="mechanistic_inference" />
            <EvidenceBadge evidenceClass="simulation_output" />
          </div>
        </div>
        <div className="grid grid-cols-1 sm:grid-cols-4 gap-3 mt-6">
          <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
            <div className="flex items-center justify-between text-xs text-slate-400 font-mono">
              <span>API Gateway</span>
              <Activity className="h-4 w-4 text-emerald-400" />
            </div>
            <p className="text-sm font-bold font-mono text-slate-100 mt-1">
              {apiOnline ? "ONLINE" : "DEGRADED / OFFLINE"}
            </p>
          </div>
          <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
            <div className="flex items-center justify-between text-xs text-slate-400 font-mono">
              <span>Registry State</span>
              <ShieldCheck className="h-4 w-4 text-amber-400" />
            </div>
            <p className="text-sm font-bold font-mono text-amber-300 mt-1">
              Canonical L0-L2 Provisional
            </p>
          </div>
          <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
            <div className="flex items-center justify-between text-xs text-slate-400 font-mono">
              <span>Connected Services</span>
              <Database className="h-4 w-4 text-indigo-400" />
            </div>
            <p className="text-sm font-bold font-mono text-slate-100 mt-1">
              {
                Object.values(systemStatus.services).filter(
                  (v) => v === "online",
                ).length
              }{" "}
              / {Object.keys(systemStatus.services).length} online
            </p>
          </div>
          <div className="p-3 rounded-lg bg-slate-950/60 border border-slate-800/80">
            <div className="flex items-center justify-between text-xs text-slate-400 font-mono">
              <span>Execution Layer</span>
              <Cpu className="h-4 w-4 text-cyan-400" />
            </div>
            <button
              onClick={() => onNavigateTab("governance")}
              className="text-sm font-bold font-mono text-cyan-300 hover:underline mt-1 text-left"
            >
              Inspect BIEL & Governance →
            </button>
          </div>
        </div>
      </div>

      <PanelCard
        title="System Telemetry & Execution Console"
        subtitle="Live client-side request logs and API connectivity traces"
      >
        <div className="bg-slate-950 border border-slate-800 rounded p-3 h-48 overflow-y-auto font-mono text-[11px] space-y-1 text-slate-300">
          {logs.map((ln, idx) => (
            <div key={idx} className="leading-relaxed">
              {ln}
            </div>
          ))}
        </div>
      </PanelCard>
    </div>
  );
}
