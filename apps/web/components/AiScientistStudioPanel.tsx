"use client";

import React, { useState } from "react";
import { AlertTriangle, Play, RefreshCw, Search, Sparkles } from "lucide-react";
import { extractApiError, researchApi } from "@/lib/api";

interface AiScientistStudioPanelProps {
  researchQuestionInput: string;
  onChangeQuestion: (q: string) => void;
  activeInvestigation: any;
  onUpdateInvestigation: (inv: any) => void;
  onLog?: (msg: string) => void;
}

export function AiScientistStudioPanel({
  researchQuestionInput,
  onChangeQuestion,
  activeInvestigation,
  onUpdateInvestigation,
  onLog,
}: AiScientistStudioPanelProps) {
  const [isRunning, setIsRunning] = useState(false);
  const [isStepping, setIsStepping] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  const ensureInvestigationId = async (): Promise<string> => {
    if (
      activeInvestigation?.investigation_id &&
      activeInvestigation.investigation_id !== "INV-DEFAULT"
    ) {
      return activeInvestigation.investigation_id;
    }
    const created = await researchApi.createInvestigation(
      researchQuestionInput,
    );
    const inv = created.data;
    onUpdateInvestigation(inv);
    onLog?.(
      `Created Phase 9 investigation ${inv?.investigation_id ?? "(unknown)"} in backend.`,
    );
    return inv.investigation_id;
  };

  const handleRunAutonomousInvestigation = async () => {
    setIsRunning(true);
    setErrorMsg(null);
    onLog?.(
      `Starting real Phase 9 investigation: "${researchQuestionInput.slice(0, 60)}..."`,
    );
    try {
      const invId = await ensureInvestigationId();
      const runRes = await researchApi.runFullInvestigation(
        researchQuestionInput,
      );
      if (runRes.data) {
        onUpdateInvestigation((prev: any) => ({
          ...prev,
          investigation_id:
            runRes.data.investigation_id ?? prev?.investigation_id,
          research_question: researchQuestionInput,
          state: runRes.data.final_state ?? "HUMAN_APPROVAL_PENDING",
        }));
      }
      onLog?.(
        `Phase 9 investigation ${runRes.data?.investigation_id ?? invId} paused at state: ${runRes.data?.final_state ?? "HUMAN_APPROVAL_PENDING"} (awaiting explicit simulation approval).`,
      );
    } catch (err) {
      const msg = extractApiError(err, "AI Scientist workflow failed");
      setErrorMsg(msg);
      onLog?.(msg);
    } finally {
      setIsRunning(false);
    }
  };

  const handleStepStateForward = async () => {
    setIsStepping(true);
    setErrorMsg(null);
    try {
      const invId = await ensureInvestigationId();
      const res = await researchApi.stepInvestigation(invId, true);
      if (res.data) {
        onUpdateInvestigation((prev: any) => ({
          ...prev,
          state: res.data.new_state ?? res.data.state ?? prev?.state,
        }));
        onLog?.(
          `Stepped investigation ${invId} -> ${res.data.new_state ?? res.data.state ?? "next stage"}.`,
        );
      }
    } catch (err) {
      const msg = extractApiError(err, "Step investigation failed");
      setErrorMsg(msg);
      onLog?.(msg);
    } finally {
      setIsStepping(false);
    }
  };

  return (
    <div className="bg-gradient-to-r from-slate-900 via-[#0d1629] to-indigo-950/50 p-5 rounded-lg border border-slate-800 shadow-xl">
      <div className="flex flex-col md:flex-row md:items-center justify-between gap-4">
        <div>
          <div className="flex items-center space-x-2">
            <span className="px-2 py-0.5 text-[10px] uppercase font-mono tracking-widest bg-emerald-500/10 text-emerald-400 border border-emerald-500/30 rounded">
              Phase 9: AI Scientist
            </span>
            <span className="px-2 py-0.5 text-[10px] uppercase font-mono tracking-widest bg-indigo-500/10 text-indigo-400 border border-indigo-500/30 rounded">
              Autonomous Biological Discovery
            </span>
            <span className="px-2 py-0.5 text-[10px] uppercase font-mono tracking-widest bg-amber-500/10 text-amber-400 border border-amber-500/30 rounded">
              Live Backend Orchestration
            </span>
          </div>
          <h2 className="text-xl font-bold font-mono text-slate-100 mt-1 flex items-center gap-2">
            <Sparkles className="h-5 w-5 text-emerald-400" />
            Autonomous Biological Discovery Studio
          </h2>
          <p className="text-xs text-slate-400 mt-1 max-w-2xl leading-relaxed">
            Connected to{" "}
            <code className="text-emerald-300">/api/v1/research/*</code> and{" "}
            <code className="text-emerald-300">/api/v1/agents/orchestrate</code>
            : create typed investigations, advance states step-by-step, and
            inspect literature, hypotheses, and critic outputs without simulated
            timers.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <button
            onClick={handleRunAutonomousInvestigation}
            disabled={isRunning || isStepping || !researchQuestionInput.trim()}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-emerald-600 hover:bg-emerald-500 text-white font-mono text-xs transition-colors shadow-lg shadow-emerald-600/20 disabled:opacity-50"
          >
            <Play
              className={`h-3.5 w-3.5 ${isRunning ? "animate-spin" : ""}`}
            />
            <span>
              {isRunning
                ? "Executing Pipeline..."
                : "Run Autonomous Investigation"}
            </span>
          </button>

          <button
            onClick={handleStepStateForward}
            disabled={isRunning || isStepping || !researchQuestionInput.trim()}
            className="flex items-center space-x-1.5 px-3 py-1.5 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 font-mono text-xs transition-colors disabled:opacity-50"
          >
            <RefreshCw
              className={`h-3.5 w-3.5 ${isStepping ? "animate-spin" : ""}`}
            />
            <span>Step State Forward</span>
          </button>
        </div>
      </div>

      {/* Research Question Input and Presets */}
      <div className="mt-4 pt-4 border-t border-slate-800/80 grid grid-cols-1 md:grid-cols-4 gap-3 items-center">
        <div className="md:col-span-3">
          <label className="text-[10px] font-mono uppercase text-slate-400 block mb-1">
            Scientific Research Question (Natural Language Inquiry):
          </label>
          <div className="relative">
            <Search className="h-4 w-4 text-slate-500 absolute left-3 top-2.5" />
            <input
              type="text"
              value={researchQuestionInput}
              onChange={(e) => onChangeQuestion(e.target.value)}
              className="w-full bg-slate-950/80 border border-slate-750 pl-9 pr-3 py-2 rounded text-xs font-mono text-slate-200 focus:outline-none focus:border-emerald-500"
              placeholder="Enter biological research question..."
            />
          </div>
        </div>

        <div>
          <label className="text-[10px] font-mono uppercase text-slate-400 block mb-1">
            Load Verified Presets:
          </label>
          <select
            onChange={(e) => onChangeQuestion(e.target.value)}
            className="w-full bg-slate-950/80 border border-slate-750 px-3 py-2 rounded text-xs font-mono text-slate-300 focus:outline-none focus:border-emerald-500"
          >
            <option value="Does EGFR phosphorylation directly regulate STAT3 nuclear translocation under targeted kinase inhibition?">
              EGFR-STAT3 Feedback Axis (Oncology)
            </option>
            <option value="Does MAP3K8 (COT) bypass flux drive sustained resistance during pharmacological RAF inhibition?">
              MAP3K8 Bypass Mechanism (Melanoma)
            </option>
            <option value="What are the temporal dynamics separating transient tolerance from stable resistance?">
              Longitudinal Epigenetic Rewiring
            </option>
          </select>
        </div>
      </div>

      {activeInvestigation?.state === "HUMAN_APPROVAL_PENDING" && (
        <div className="mt-3 p-3 rounded bg-amber-950/40 border border-amber-500/40 flex flex-col sm:flex-row sm:items-center justify-between gap-2 text-xs font-mono text-amber-200">
          <div className="flex items-center space-x-2">
            <AlertTriangle className="h-4 w-4 text-amber-400 shrink-0" />
            <span>
              <strong>Explicit Human Approval Required:</strong> Investigation{" "}
              <code>{activeInvestigation.investigation_id}</code> reached{" "}
              <code>HUMAN_APPROVAL_PENDING</code>. Approve simulation execution
              explicitly before running compute.
            </span>
          </div>
          <div className="flex items-center space-x-2 shrink-0">
            <button
              onClick={handleStepStateForward}
              disabled={isRunning || isStepping}
              className="px-3 py-1 rounded bg-amber-500 hover:bg-amber-400 text-slate-950 font-bold disabled:opacity-50"
            >
              Approve &amp; Execute Simulation
            </button>
            <button
              onClick={async () => {
                setIsStepping(true);
                try {
                  const invId = await ensureInvestigationId();
                  const res = await researchApi.stepInvestigation(invId, false);
                  onUpdateInvestigation((prev: any) => ({
                    ...prev,
                    state:
                      res.data?.current_state ??
                      res.data?.state ??
                      "HUMAN_APPROVAL_PENDING",
                  }));
                  onLog?.(
                    `Human approval withheld for ${invId}; execution halted.`,
                  );
                } catch (err) {
                  setErrorMsg(
                    extractApiError(err, "Failed to record gate hold"),
                  );
                } finally {
                  setIsStepping(false);
                }
              }}
              disabled={isRunning || isStepping}
              className="px-3 py-1 rounded bg-slate-800 hover:bg-slate-700 text-slate-200 border border-slate-700 disabled:opacity-50"
            >
              Withhold Approval
            </button>
          </div>
        </div>
      )}

      {errorMsg && (
        <div className="mt-3 p-3 rounded bg-rose-950/40 border border-rose-500/40 flex items-center space-x-2 text-xs font-mono text-rose-200">
          <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0" />
          <span>{errorMsg}</span>
        </div>
      )}
    </div>
  );
}
