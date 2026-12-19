"use client";

import React from "react";
import { AlertTriangle, CheckCircle2, Info, Loader2 } from "lucide-react";
import type { EvidenceClass, MaturityLevel } from "@/lib/types";

const EVIDENCE_STYLES: Record<
  EvidenceClass,
  { label: string; badgeClass: string; desc: string }
> = {
  observed_experimental: {
    label: "Observed Experimental",
    badgeClass: "bg-emerald-500/15 text-emerald-300 border-emerald-500/40",
    desc: "Direct empirical observation from biological experiments or clinical assays.",
  },
  curated_database: {
    label: "Curated Database",
    badgeClass: "bg-cyan-500/15 text-cyan-300 border-cyan-500/40",
    desc: "Structured record retrieved from UniProt, STRING, SKEMPI 2.0, SIGNOR, HPA, or BioPlex.",
  },
  model_prediction: {
    label: "Model Prediction",
    badgeClass: "bg-amber-500/15 text-amber-300 border-amber-500/40",
    desc: "Calibrated computational estimate from a trained neural or statistical model.",
  },
  mechanistic_inference: {
    label: "Mechanistic Inference",
    badgeClass: "bg-indigo-500/15 text-indigo-300 border-indigo-500/40",
    desc: "Causal or knowledge-graph deduction conditional on structural assumptions.",
  },
  simulation_output: {
    label: "Simulation Output",
    badgeClass: "bg-violet-500/15 text-violet-300 border-violet-500/40",
    desc: "Numerical ODE or stochastic trajectory generated under defined kinetic priors.",
  },
  hypothesis: {
    label: "Research Hypothesis",
    badgeClass: "bg-rose-500/15 text-rose-300 border-rose-500/40",
    desc: "Falsifiable scientific proposal requiring downstream experimental validation.",
  },
};

export function EvidenceBadge({
  evidenceClass,
  suffix,
}: {
  evidenceClass: EvidenceClass;
  suffix?: string;
}) {
  const meta = EVIDENCE_STYLES[evidenceClass] ?? EVIDENCE_STYLES.hypothesis;
  return (
    <span
      title={meta.desc}
      className={`inline-flex items-center px-2 py-0.5 rounded border text-[10px] font-mono uppercase tracking-wider ${meta.badgeClass}`}
    >
      {meta.label}
      {suffix ? ` · ${suffix}` : ""}
    </span>
  );
}

export function MaturityBadge({
  level,
  releaseApproved,
}: {
  level: MaturityLevel;
  releaseApproved: boolean;
}) {
  const cls = releaseApproved
    ? "bg-emerald-500/20 text-emerald-300 border-emerald-500/50"
    : level === "L2"
      ? "bg-amber-500/15 text-amber-300 border-amber-500/40"
      : "bg-slate-800 text-slate-300 border-slate-700";
  return (
    <span
      className={`inline-flex items-center space-x-1 px-2 py-0.5 rounded border text-[10px] font-mono ${cls}`}
    >
      {releaseApproved ? (
        <CheckCircle2 className="h-3 w-3" />
      ) : (
        <Info className="h-3 w-3" />
      )}
      <span>
        {level} · {releaseApproved ? "Approved" : "Provisional"}
      </span>
    </span>
  );
}

export function WorkspaceStateBanner({
  loading,
  error,
  empty,
  emptyText = "No records yet. Submit a biological query above to run analysis.",
}: {
  loading?: boolean;
  error?: string | null;
  empty?: boolean;
  emptyText?: string;
}) {
  if (loading) {
    return (
      <div className="p-4 rounded-lg border border-slate-800 bg-slate-900/50 flex items-center space-x-2 text-xs font-mono text-emerald-300">
        <Loader2 className="h-4 w-4 animate-spin" />
        <span>Executing biological computation via PROTEA API...</span>
      </div>
    );
  }
  if (error) {
    return (
      <div className="p-3 rounded-lg border border-rose-500/40 bg-rose-950/30 flex items-center space-x-2 text-xs font-mono text-rose-200">
        <AlertTriangle className="h-4 w-4 text-rose-400 shrink-0" />
        <span>{error}</span>
      </div>
    );
  }
  if (empty) {
    return (
      <div className="p-4 rounded-lg border border-dashed border-slate-800 bg-slate-950/40 text-xs font-mono text-slate-400">
        {emptyText}
      </div>
    );
  }
  return null;
}
