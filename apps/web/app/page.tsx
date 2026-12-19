"use client";

import React, { useCallback, useEffect, useState } from "react";
import {
  Activity,
  AlertTriangle,
  Compass,
  Dna,
  FlaskConical,
  GitBranch,
  Layers,
  Network,
  Share2,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { AiScientistStudioPanel } from "@/components/AiScientistStudioPanel";
import { BifmStudioPanel } from "@/components/BifmStudioPanel";
import { MasterDiscoveryWorkbench } from "@/components/MasterDiscoveryWorkbench";
import { GovernanceAuditWorkspace } from "@/features/GovernanceAuditWorkspace";
import { GraphWorkspace } from "@/features/GraphWorkspace";
import { MoeieWorkspace } from "@/features/MoeieWorkspace";
import { OverviewWorkspace } from "@/features/OverviewWorkspace";
import { PathwayWorkspace } from "@/features/PathwayWorkspace";
import { PredictionWorkspace } from "@/features/PredictionWorkspace";
import { ProteinWorkspace } from "@/features/ProteinWorkspace";
import { ReasoningWorkspace } from "@/features/ReasoningWorkspace";
import { SimulationTwinWorkspace } from "@/features/SimulationTwinWorkspace";
import { TherapeuticsWorkspace } from "@/features/TherapeuticsWorkspace";
import { apiClient, extractApiError } from "@/lib/api";
import type { DiscoveryTabId, SystemHealthState } from "@/lib/types";

interface StudioTabItem {
  id: DiscoveryTabId;
  name: string;
  icon: React.ComponentType<{ className?: string }>;
}

const STUDIO_TABS: StudioTabItem[] = [
  { id: "overview", name: "Platform Overview", icon: Compass },
  { id: "protein", name: "Protein Intelligence", icon: Dna },
  { id: "graph", name: "Knowledge Graph", icon: Network },
  { id: "prediction", name: "Interaction Prediction", icon: Share2 },
  { id: "pathway", name: "Pathway Intelligence", icon: GitBranch },
  { id: "reasoning", name: "Reasoning & CPIE", icon: Compass },
  { id: "simulation", name: "Twins & Simulation", icon: Activity },
  { id: "therapeutics", name: "Mutation & MTIE", icon: FlaskConical },
  { id: "moeie", name: "Multi-Omics & Evolution", icon: Layers },
  { id: "ai_scientist", name: "AI Scientist Studio", icon: Sparkles },
  { id: "bifm", name: "BIFM Foundation", icon: Sparkles },
  { id: "workbench", name: "Master Workbench", icon: Compass },
  { id: "governance", name: "Governance & BIEL", icon: ShieldCheck },
];

export default function BiologicalDiscoveryStudio() {
  const [activeTab, setActiveTab] = useState<DiscoveryTabId>("overview");
  const [apiOnline, setApiOnline] = useState(false);
  const [apiError, setApiError] = useState<string | null>(null);
  const [systemStatus, setSystemStatus] = useState<SystemHealthState>({
    status: "checking",
    uptime: 0,
    services: {
      postgres: "checking",
      neo4j: "checking",
      redis: "checking",
      qdrant: "checking",
      minio: "checking",
    },
  });
  const [researchQuestionInput, setResearchQuestionInput] = useState(
    "Can compensatory ERBB3/PIK3CA signaling explain resistance to EGFR inhibition in lung adenocarcinoma?",
  );
  const [activeInvestigation, setActiveInvestigation] = useState<unknown>(null);
  const [logs, setLogs] = useState<string[]>([
    "[SYSTEM] PROTEA Modular Biological Discovery Studio initialized.",
  ]);

  const appendLog = useCallback((msg: string) => {
    const ts = new Date().toISOString().split("T")[1]?.slice(0, 8) ?? "";
    setLogs((prev) => [`[${ts}] ${msg}`, ...prev].slice(0, 60));
  }, []);

  useEffect(() => {
    let active = true;
    const pollHealth = async () => {
      try {
        const [hRes, rRes] = await Promise.allSettled([
          apiClient.get("/health"),
          apiClient.get("/readiness"),
        ]);
        if (!active) return;
        const ok = hRes.status === "fulfilled";
        setApiOnline(ok);
        if (rRes.status === "fulfilled") {
          const svcs = rRes.value.data?.services ?? {};
          const mapped: Record<string, string> = {};
          for (const [k, v] of Object.entries(svcs)) {
            mapped[k] = v ? "online" : "offline";
          }
          setSystemStatus((prev) => ({
            status: rRes.value.data?.status ?? "degraded",
            uptime: prev.uptime + 15,
            services: mapped,
          }));
        }
      } catch (err) {
        if (active) {
          setApiOnline(false);
          appendLog(extractApiError(err, "Health probe warning"));
        }
      }
    };
    pollHealth();
    const timer = setInterval(pollHealth, 15000);
    return () => {
      active = false;
      clearInterval(timer);
    };
  }, [appendLog]);

  return (
    <div className="flex h-screen bg-[#030712] font-sans text-slate-100 overflow-hidden">
      <aside className="w-64 bg-[#080f1e] border-r border-slate-800 flex flex-col justify-between shrink-0">
        <div>
          <div className="p-4 border-b border-slate-800 flex items-center space-x-3">
            <div className="h-8 w-8 rounded bg-gradient-to-tr from-emerald-500 to-indigo-600 flex items-center justify-center shadow-lg shadow-emerald-500/20">
              <span className="font-bold text-white font-mono text-sm">P</span>
            </div>
            <div>
              <h1 className="text-md font-bold tracking-wider font-mono bg-gradient-to-r from-emerald-400 to-indigo-400 bg-clip-text text-transparent">
                PROTEA
              </h1>
              <p className="text-[10px] text-slate-500 uppercase tracking-widest font-mono">
                v2.0 Discovery Studio
              </p>
            </div>
          </div>

          <nav className="p-2 space-y-1 overflow-y-auto max-h-[calc(100vh-140px)]">
            {STUDIO_TABS.map((tab) => {
              const Icon = tab.icon;
              return (
                <button
                  key={tab.id}
                  onClick={() => setActiveTab(tab.id)}
                  className={`w-full flex items-center space-x-3 px-3 py-2 rounded text-xs font-mono transition-all text-left ${
                    activeTab === tab.id
                      ? "bg-gradient-to-r from-slate-800 to-slate-900 border-l-2 border-emerald-400 text-slate-100"
                      : "text-slate-400 hover:bg-slate-900/50 hover:text-slate-200"
                  }`}
                >
                  <Icon
                    className={`h-4 w-4 ${activeTab === tab.id ? "text-emerald-400" : "text-slate-500"}`}
                  />
                  <span>{tab.name}</span>
                </button>
              );
            })}
          </nav>
        </div>

        <div className="p-4 border-t border-slate-800 bg-[#060b16] text-[11px] font-mono text-slate-500 space-y-1">
          <div className="flex justify-between items-center">
            <span>Uptime:</span>
            <span className="text-slate-300">{systemStatus.uptime}s</span>
          </div>
          <div className="flex justify-between items-center">
            <span>Gateway API:</span>
            <span
              className={
                apiOnline ? "text-emerald-400 font-semibold" : "text-amber-400"
              }
            >
              {apiOnline ? "ONLINE" : "OFFLINE"}
            </span>
          </div>
        </div>
      </aside>

      <main className="flex-1 flex flex-col overflow-hidden">
        <header className="h-14 border-b border-slate-800 bg-[#080f1e]/80 backdrop-blur flex items-center justify-between px-6 z-10 shrink-0">
          <div className="flex items-center space-x-4">
            <span className="text-xs font-semibold uppercase tracking-wider font-mono text-slate-400">
              Modular Biological Discovery Studio
            </span>
            <div className="h-4 w-px bg-slate-800" />
            <span className="text-xs font-mono text-emerald-400">
              {systemStatus.status.toUpperCase()}
            </span>
          </div>
          <div className="flex items-center space-x-2 text-[10px] font-mono">
            {Object.entries(systemStatus.services).map(([k, v]) => (
              <div
                key={k}
                className="flex items-center space-x-1 bg-slate-950 px-1.5 py-0.5 rounded border border-slate-800"
              >
                <span className="capitalize text-slate-400">{k}:</span>
                <span
                  className={`h-1.5 w-1.5 rounded-full ${v === "online" ? "bg-emerald-500" : "bg-amber-500"}`}
                />
              </div>
            ))}
          </div>
        </header>

        <div className="flex-1 overflow-y-auto p-6 space-y-6">
          {apiError && (
            <div className="p-3 rounded-lg bg-rose-950/40 border border-rose-500/40 flex items-center justify-between text-xs font-mono text-rose-200">
              <div className="flex items-center space-x-2">
                <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0" />
                <span>{apiError}</span>
              </div>
              <button
                onClick={() => setApiError(null)}
                className="px-2 py-0.5 rounded bg-rose-900/50 hover:bg-rose-800/60 text-rose-200"
              >
                Dismiss
              </button>
            </div>
          )}

          {activeTab === "overview" && (
            <OverviewWorkspace
              systemStatus={systemStatus}
              apiOnline={apiOnline}
              logs={logs}
              onNavigateTab={(t) => setActiveTab(t as DiscoveryTabId)}
            />
          )}
          {activeTab === "protein" && (
            <ProteinWorkspace onLog={appendLog} onApiError={setApiError} />
          )}
          {activeTab === "graph" && (
            <GraphWorkspace onLog={appendLog} onApiError={setApiError} />
          )}
          {activeTab === "prediction" && (
            <PredictionWorkspace onLog={appendLog} onApiError={setApiError} />
          )}
          {activeTab === "pathway" && (
            <PathwayWorkspace onLog={appendLog} onApiError={setApiError} />
          )}
          {activeTab === "reasoning" && (
            <ReasoningWorkspace onLog={appendLog} onApiError={setApiError} />
          )}
          {activeTab === "simulation" && (
            <SimulationTwinWorkspace
              onLog={appendLog}
              onApiError={setApiError}
            />
          )}
          {activeTab === "therapeutics" && (
            <TherapeuticsWorkspace onLog={appendLog} onApiError={setApiError} />
          )}
          {activeTab === "moeie" && (
            <MoeieWorkspace onLog={appendLog} onApiError={setApiError} />
          )}
          {activeTab === "ai_scientist" && (
            <AiScientistStudioPanel
              researchQuestionInput={researchQuestionInput}
              onChangeQuestion={setResearchQuestionInput}
              activeInvestigation={activeInvestigation}
              onUpdateInvestigation={setActiveInvestigation}
              onLog={appendLog}
            />
          )}
          {activeTab === "bifm" && (
            <BifmStudioPanel onLog={appendLog} onApiError={setApiError} />
          )}
          {activeTab === "workbench" && (
            <MasterDiscoveryWorkbench
              onLog={appendLog}
              onApiError={setApiError}
            />
          )}
          {activeTab === "governance" && (
            <GovernanceAuditWorkspace
              onLog={appendLog}
              onApiError={setApiError}
            />
          )}
        </div>
      </main>
    </div>
  );
}
