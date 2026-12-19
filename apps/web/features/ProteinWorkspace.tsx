"use client";

import React, { useState } from "react";
import { PanelCard } from "@protea/ui";
import { Dna, Search } from "lucide-react";
import {
  EvidenceBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { extractApiError, platformApi, proteinApi } from "@/lib/api";
import type { StudioWorkspaceProps } from "@/lib/types";

export function ProteinWorkspace({ onLog, onApiError }: StudioWorkspaceProps) {
  const [uniprotId, setUniprotId] = useState("BRAF");
  const [sequence, setSequence] = useState("MALSGGGGGGGGGGGGAEDELQLLIKNLLKQW");
  const [modelName, setModelName] = useState("esm2");
  const [searchQuery, setSearchQuery] = useState("BRAF");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [embedResult, setEmbedResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [multiscaleData, setMultiscaleData] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [searchResult, setSearchResult] = useState<Record<
    string,
    unknown
  > | null>(null);

  const runEmbedAndProfile = async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const [embRes, profRes] = await Promise.allSettled([
        proteinApi.embed(sequence, uniprotId, modelName),
        platformApi.getProteinMultiscale(uniprotId),
      ]);
      if (embRes.status === "fulfilled") {
        setEmbedResult(embRes.value.data);
      }
      if (profRes.status === "fulfilled") {
        setMultiscaleData(profRes.value.data);
      }
      if (embRes.status === "rejected" && profRes.status === "rejected") {
        throw embRes.reason;
      }
      onLog?.(`[PIE] Computed embedding & multiscale profile for ${uniprotId}`);
    } catch (err) {
      const msg = extractApiError(err, "Protein Intelligence Engine failed");
      setError(msg);
      onApiError?.(msg);
    } finally {
      setLoading(false);
    }
  };

  const runSearch = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await proteinApi.search(searchQuery);
      setSearchResult(res.data);
      onLog?.(`[PIE] Protein search completed for '${searchQuery}'`);
    } catch (err) {
      setError(extractApiError(err, "Protein search failed"));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center space-x-2">
          <Dna className="h-5 w-5 text-emerald-400" />
          <h2 className="text-lg font-semibold text-white">
            Protein Intelligence Engine (PIE 2.0)
          </h2>
        </div>
        <div className="flex space-x-2">
          <EvidenceBadge evidenceClass="curated_database" />
          <EvidenceBadge evidenceClass="model_prediction" suffix="ESM-2" />
        </div>
      </div>

      <PanelCard
        title="Sequence Representation & Domain/SLiM Annotation"
        subtitle="Query UniProtKB multiscale metadata and compute sequence representations"
      >
        <div className="grid grid-cols-1 md:grid-cols-3 gap-3 mb-3">
          <input
            value={uniprotId}
            onChange={(e) => setUniprotId(e.target.value)}
            placeholder="Gene / UniProt symbol (e.g. BRAF)"
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
          />
          <select
            value={modelName}
            onChange={(e) => setModelName(e.target.value)}
            className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
          >
            <option value="esm2">ESM-2 (150M / 640-d)</option>
            <option value="protbert">ProtBERT</option>
          </select>
          <button
            onClick={runEmbedAndProfile}
            disabled={loading}
            className="bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white rounded px-4 py-2 text-xs font-mono font-semibold"
          >
            Compute Profile & Embedding
          </button>
        </div>
        <textarea
          rows={3}
          value={sequence}
          onChange={(e) => setSequence(e.target.value)}
          className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-200 mb-3"
        />
        <div className="flex gap-2">
          <input
            value={searchQuery}
            onChange={(e) => setSearchQuery(e.target.value)}
            placeholder="Search indexed proteins..."
            className="flex-1 bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
          />
          <button
            onClick={runSearch}
            disabled={loading}
            className="bg-slate-800 hover:bg-slate-700 text-slate-100 rounded px-3 py-2 text-xs font-mono flex items-center space-x-1"
          >
            <Search className="h-3.5 w-3.5" />
            <span>Search</span>
          </button>
        </div>
      </PanelCard>

      <WorkspaceStateBanner
        loading={loading}
        error={error}
        empty={!embedResult && !multiscaleData && !searchResult}
      />

      {(multiscaleData || embedResult || searchResult) && (
        <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
          {multiscaleData && (
            <PanelCard
              title="Multiscale Curated Annotation"
              subtitle="Pfam, InterPro, HPA subcellular & tissue provenance"
            >
              <pre className="text-[11px] font-mono text-cyan-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-64 overflow-auto">
                {JSON.stringify(multiscaleData, null, 2)}
              </pre>
            </PanelCard>
          )}
          {(embedResult || searchResult) && (
            <PanelCard
              title="Sequence Vector / Search Output"
              subtitle="Live PIE embedding & search response"
            >
              <pre className="text-[11px] font-mono text-emerald-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-64 overflow-auto">
                {JSON.stringify(embedResult ?? searchResult, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}
    </div>
  );
}
