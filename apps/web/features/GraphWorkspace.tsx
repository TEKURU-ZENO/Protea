"use client";

import React, { useState } from "react";
import { PanelCard } from "@protea/ui";
import { Network } from "lucide-react";
import {
  EvidenceBadge,
  WorkspaceStateBanner,
} from "@/components/EvidenceBadge";
import { extractApiError, graphApi } from "@/lib/api";
import type { StudioWorkspaceProps } from "@/lib/types";

export function GraphWorkspace({ onLog, onApiError }: StudioWorkspaceProps) {
  const [cypher, setCypher] = useState(
    "MATCH (p:Protein)-[:PARTICIPATES_IN]->(i:Interaction) RETURN p, i LIMIT 5;",
  );
  const [source, setSource] = useState("BRAF");
  const [target, setTarget] = useState("MAPK1");
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [result, setResult] = useState<Record<string, unknown> | null>(null);

  const runQuery = async () => {
    setLoading(true);
    setError(null);
    onApiError?.(null);
    try {
      const res = await graphApi.queryCypher(cypher);
      setResult(res.data);
      onLog?.("[UBKG] Executed Cypher knowledge graph query");
    } catch (err) {
      const msg = extractApiError(err, "Graph query failed");
      setError(msg);
      onApiError?.(msg);
    } finally {
      setLoading(false);
    }
  };

  const runPathSearch = async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await graphApi.findPaths(source, target);
      setResult(res.data);
      onLog?.(`[UBKG] Path trace ${source} -> ${target}`);
    } catch (err) {
      setError(extractApiError(err, "Graph path lookup failed"));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center space-x-2">
          <Network className="h-5 w-5 text-cyan-400" />
          <h2 className="text-lg font-semibold text-white">
            Universal Biological Knowledge Graph (UBKG 2.0)
          </h2>
        </div>
        <EvidenceBadge
          evidenceClass="curated_database"
          suffix="Neo4j + SIGNOR"
        />
      </div>

      <PanelCard
        title="Knowledge Graph Query & Mechanistic Path Traversal"
        subtitle="Explore multi-relational interactions across proteins, complexes, and diseases"
      >
        <div className="space-y-3">
          <textarea
            rows={2}
            value={cypher}
            onChange={(e) => setCypher(e.target.value)}
            className="w-full bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100"
          />
          <div className="flex flex-wrap gap-2 items-center">
            <button
              onClick={runQuery}
              disabled={loading}
              className="bg-cyan-600 hover:bg-cyan-500 text-white rounded px-4 py-2 text-xs font-mono font-semibold"
            >
              Execute Cypher
            </button>
            <input
              value={source}
              onChange={(e) => setSource(e.target.value)}
              className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100 w-32"
              placeholder="Source"
            />
            <input
              value={target}
              onChange={(e) => setTarget(e.target.value)}
              className="bg-slate-950 border border-slate-800 rounded px-3 py-2 text-xs font-mono text-slate-100 w-32"
              placeholder="Target"
            />
            <button
              onClick={runPathSearch}
              disabled={loading}
              className="bg-slate-800 hover:bg-slate-700 text-slate-100 rounded px-4 py-2 text-xs font-mono"
            >
              Trace Paths
            </button>
          </div>
        </div>
      </PanelCard>

      <WorkspaceStateBanner loading={loading} error={error} empty={!result} />

      {result && (
        <PanelCard
          title="Knowledge Graph Output"
          subtitle="Returned entities and edges"
        >
          <pre className="text-[11px] font-mono text-cyan-200 bg-slate-950 p-3 rounded border border-slate-800 max-h-80 overflow-auto">
            {JSON.stringify(result, null, 2)}
          </pre>
        </PanelCard>
      )}
    </div>
  );
}
