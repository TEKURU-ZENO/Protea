"use client";

import React, { useState } from "react";
import { PanelCard } from "@protea/ui";
import { Layers } from "lucide-react";
import {
  EvidenceBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { extractApiError, moeieApi } from "@/lib/api";
import type { StudioWorkspaceProps } from "@/lib/types";

export function MoeieWorkspace({ onLog, onApiError }: StudioWorkspaceProps) {
  const [gene, setGene] = useState("TP53");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [orthology, setOrthology] = useState<Record<string, unknown> | null>(
    null,
  );
  const [conservation, setConservation] = useState<Record<
    string,
    unknown
  > | null>(null);

  const inspectEvolution = async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const [oRes, cRes] = await Promise.allSettled([
        moeieApi.getOrthology(gene),
        moeieApi.getConservation(gene),
      ]);
      if (oRes.status === "fulfilled") setOrthology(oRes.value.data);
      if (cRes.status === "fulfilled") setConservation(cRes.value.data);
      if (oRes.status === "rejected" && cRes.status === "rejected") {
        throw oRes.reason;
      }
      onLog?.(
        `[MOEIE] Retrieved evolutionary orthology & conservation for ${gene}`,
      );
    } catch (err) {
      const msg = extractApiError(err, "MOEIE query failed");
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
          <Layers className="h-5 w-5 text-emerald-400" />
          <h2 className="text-lg font-semibold text-white">
            Multi-Omics & Evolution Intelligence (MOEIE)
          </h2>
        </div>
        <div className="flex space-x-2">
          <EvidenceBadge
            evidenceClass="curated_database"
            suffix="Human · Mouse · Yeast"
          />
        </div>
      </div>

      <PanelCard
        title="Cross-Species Orthology & Residue Conservation"
        subtitle="Inspect multi-organism evolutionary constraints and STRING cross-species interactomes"
      >
        <div className="flex gap-3">
          <input
            value={gene}
            onChange={(e) => setGene(e.target.value.toUpperCase())}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100 w-48"
            placeholder="Gene symbol (e.g. TP53)"
          />
          <button
            onClick={inspectEvolution}
            disabled={loading}
            className="bg-emerald-600 hover:bg-emerald-500 text-white rounded px-4 py-2 text-xs font-mono font-semibold"
          >
            Inspect Orthology & Conservation
          </button>
        </div>
      </PanelCard>

      <WorkspaceStateBanner
        loading={loading}
        error={error}
        empty={!orthology && !conservation}
      />

      {(orthology || conservation) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {orthology && (
            <PanelCard
              title="Cross-Species Ortholog Mapping"
              subtitle="Human / Mouse / Yeast alignment"
            >
              <pre className="text-[11px] font-mono text-emerald-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(orthology, null, 2)}
              </pre>
            </PanelCard>
          )}
          {conservation && (
            <PanelCard
              title="Evolutionary Conservation Profile"
              subtitle="Conserved residues & pathway anchors"
            >
              <pre className="text-[11px] font-mono text-slate-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-72 overflow-auto">
                {JSON.stringify(conservation, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}
    </div>
  );
}
