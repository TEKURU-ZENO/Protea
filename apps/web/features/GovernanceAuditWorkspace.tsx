"use client";

import React, { useCallback, useEffect, useState } from "react";
import { PanelCard } from "@protea/ui";
import { RefreshCw, ShieldCheck } from "lucide-react";
import {
  EvidenceBadge,
  MaturityBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { executionApi, extractApiError, platformApi } from "@/lib/api";
import type {
  BielJobRecord,
  GovernanceAuditEvent,
  GovernanceModelCard,
  StudioWorkspaceProps,
} from "@/lib/types";

export function GovernanceAuditWorkspace({
  onLog,
  onApiError,
}: StudioWorkspaceProps) {
  const [cards, setCards] = useState<GovernanceModelCard[]>([]);
  const [events, setEvents] = useState<GovernanceAuditEvent[]>([]);
  const [jobs, setJobs] = useState<BielJobRecord[]>([]);
  const [dlqJobs, setDlqJobs] = useState<Array<Record<string, unknown>>>([]);
  const [ledgerExport, setLedgerExport] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const [mRes, aRes, jRes, dRes] = await Promise.allSettled([
        platformApi.listGovernanceModels(),
        platformApi.listGovernanceAudit(),
        executionApi.listJobs(15),
        executionApi.listDeadLetterJobs(15),
      ]);
      if (mRes.status === "fulfilled") setCards(mRes.value.data?.models ?? []);
      if (aRes.status === "fulfilled") setEvents(aRes.value.data?.events ?? []);
      if (jRes.status === "fulfilled") setJobs(jRes.value.data?.jobs ?? []);
      if (dRes.status === "fulfilled")
        setDlqJobs(dRes.value.data?.dead_letter_jobs ?? []);
      onLog?.(
        "[GOVERNANCE] Refreshed canonical registry cards & BIEL job queues",
      );
    } catch (err) {
      const msg = extractApiError(err, "Governance registry load failed");
      setError(msg);
      onApiError?.(msg);
    } finally {
      setLoading(false);
    }
  }, [onApiError, onLog]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  const handleExportLedger = async () => {
    try {
      const res = await platformApi.exportGovernanceAudit();
      setLedgerExport(res.data);
      onLog?.("[GOVERNANCE] Verified & exported immutable JSONL audit ledger");
    } catch (err) {
      setError(extractApiError(err, "Audit ledger export failed"));
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center space-x-2">
          <ShieldCheck className="h-5 w-5 text-emerald-400" />
          <h2 className="text-lg font-semibold text-white">
            Canonical L0-L4 Governance, Audit Ledger & BIEL Execution Monitor
          </h2>
        </div>
        <div className="flex items-center space-x-2">
          <EvidenceBadge
            evidenceClass="observed_experimental"
            suffix="Hash-Chained Audit"
          />
          <button
            onClick={refresh}
            className="bg-slate-800 hover:bg-slate-700 text-slate-200 px-3 py-1.5 rounded text-xs font-mono flex items-center space-x-1"
          >
            <RefreshCw className="h-3.5 w-3.5" />
            <span>Refresh</span>
          </button>
          <button
            onClick={handleExportLedger}
            className="bg-emerald-700 hover:bg-emerald-600 text-white px-3 py-1.5 rounded text-xs font-mono"
          >
            Verify JSONL Anchor
          </button>
        </div>
      </div>

      <WorkspaceStateBanner loading={loading} error={error} />

      {ledgerExport && (
        <PanelCard
          title="Immutable JSONL Audit Anchor"
          subtitle="Cryptographic chain verification"
        >
          <pre className="text-[11px] font-mono text-emerald-200 bg-slate-950 p-3 rounded border border-slate-800">
            {JSON.stringify(ledgerExport, null, 2)}
          </pre>
        </PanelCard>
      )}

      <PanelCard
        title="Canonical Model Registry (L0-L4)"
        subtitle="Unified status across models/registry.json, model_cards, and SQLite governance"
      >
        <div className="grid grid-cols-1 md:grid-cols-2 gap-3">
          {cards.map((c) => (
            <div
              key={c.model_id}
              className="p-3 rounded-lg bg-slate-950 border border-slate-800 space-y-1.5"
            >
              <div className="flex items-center justify-between">
                <span className="text-xs font-bold font-mono text-white">
                  {c.model_id}
                </span>
                <MaturityBadge
                  level={c.maturity_level}
                  releaseApproved={c.release_approved}
                />
              </div>
              <p className="text-[11px] text-slate-400">{c.permitted_use}</p>
              <p className="text-[10px] font-mono text-slate-500 truncate">
                SHA-256: {c.checkpoint_sha256}
              </p>
            </div>
          ))}
        </div>
      </PanelCard>

      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <PanelCard
          title={`Governance Hash-Chained Events (${events.length})`}
          subtitle="Two-person L3->L4 separation enforced server-side"
        >
          <div className="space-y-2 max-h-64 overflow-y-auto">
            {events.length === 0 ? (
              <p className="text-xs font-mono text-slate-500">
                No promotion events recorded yet; all checkpoints stand at
                baseline L0-L2.
              </p>
            ) : (
              events.map((ev) => (
                <div
                  key={ev.event_id}
                  className="p-2 rounded bg-slate-950 border border-slate-800 text-[11px] font-mono"
                >
                  <div className="flex justify-between text-emerald-300">
                    <span>
                      {ev.model_id} · {ev.action} ({ev.previous_level} →{" "}
                      {ev.new_level})
                    </span>
                    <span>{ev.approved_by}</span>
                  </div>
                  <p className="text-slate-400 mt-0.5">{ev.rationale}</p>
                </div>
              ))
            )}
          </div>
        </PanelCard>

        <PanelCard
          title={`BIEL Durable Jobs (${jobs.length}) · DLQ (${dlqJobs.length})`}
          subtitle="Visibility lease tracking, automatic retries & dead-letter isolation"
        >
          <div className="space-y-2 max-h-64 overflow-y-auto">
            {jobs.length === 0 ? (
              <p className="text-xs font-mono text-slate-500">
                No background workflow jobs submitted yet.
              </p>
            ) : (
              jobs.map((j) => (
                <div
                  key={j.job_id}
                  className="p-2 rounded bg-slate-950 border border-slate-800 text-[11px] font-mono flex justify-between"
                >
                  <span className="text-slate-200">
                    {j.workflow_name} ({j.job_id})
                  </span>
                  <span className="text-amber-300">
                    {j.status} · {Math.round(j.progress * 100)}%
                  </span>
                </div>
              ))
            )}
          </div>
        </PanelCard>
      </div>
    </div>
  );
}
