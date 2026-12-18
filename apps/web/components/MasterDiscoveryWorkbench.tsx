"use client";

import React, { useCallback, useEffect, useState } from "react";
import { PanelCard } from "@protea/ui";
import {
  Activity,
  AlertTriangle,
  CheckCircle2,
  Clock,
  Compass,
  Dna,
  FlaskConical,
  GitBranch,
  Layers,
  Lock,
  Network,
  Play,
  RefreshCw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import { extractApiError, platformApi } from "@/lib/api";

interface MasterDiscoveryWorkbenchProps {
  onLog?: (msg: string) => void;
  onApiError?: (msg: string | null) => void;
}

type WorkspaceTab =
  | "interactome"
  | "structure"
  | "causality"
  | "spatiotemporal"
  | "twin"
  | "experimental"
  | "copilot";

const WORKSPACE_TABS: Array<{
  id: WorkspaceTab;
  label: string;
  subtitle: string;
}> = [
  {
    id: "interactome",
    label: "1. Interactome Explorer",
    subtitle: "12-Category Taxonomy, PIM-1..10 & Context Conditioning",
  },
  {
    id: "structure",
    label: "2. Structural Studio",
    subtitle: "SAII Domains, Interfaces & Confidence Separation",
  },
  {
    id: "causality",
    label: "3. Causality Workbench",
    subtitle: "CPIE Pearl do(X) Surgery & ERBB3 Bypass",
  },
  {
    id: "spatiotemporal",
    label: "4. Spatiotemporal Studio",
    subtitle: "Temporal Trajectory G_t & Spatial Moran's I",
  },
  {
    id: "twin",
    label: "5. Biological Twin",
    subtitle: "MTIE 2.0 Non-Destructive Variant Branch & Targets",
  },
  {
    id: "experimental",
    label: "6. Experimental Studio",
    subtitle: "EDALE EIG - Cost Active Learning & Bayes Update",
  },
  {
    id: "copilot",
    label: "7. Research Copilot",
    subtitle: "Flagship ABDE 2.0 Investigation, BIEL & L0-L4 Gate",
  },
];

export function MasterDiscoveryWorkbench({
  onLog,
  onApiError,
}: MasterDiscoveryWorkbenchProps) {
  const [workspace, setWorkspace] = useState<WorkspaceTab>("copilot");
  const [loading, setLoading] = useState(false);
  const [errorMsg, setErrorMsg] = useState<string | null>(null);

  // Shared biological context inputs
  const [proteinA, setProteinA] = useState("EGFR");
  const [proteinB, setProteinB] = useState("GRB2");
  const [wildtypeAa, setWildtypeAa] = useState("T");
  const [position, setPosition] = useState(790);
  const [mutantAa, setMutantAa] = useState("M");
  const [tissue, setTissue] = useState("Lung");
  const [cellType, setCellType] = useState("epithelial");
  const [treatment, setTreatment] = useState("Osimertinib");
  const [ptmState, setPtmState] = useState("phosphorylated");

  // Workspace results (strictly live backend payloads, zero mocks)
  const [taxonomyData, setTaxonomyData] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [pimResult, setPimResult] = useState<Record<string, unknown> | null>(
    null,
  );
  const [complexResult, setComplexResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [kineticsResult, setKineticsResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [kineticsError, setKineticsError] = useState<string | null>(null);
  const [structureResult, setStructureResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [causalResult, setCausalResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [trajectoryResult, setTrajectoryResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [spatialResult, setSpatialResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [mtieResult, setMtieResult] = useState<Record<string, unknown> | null>(
    null,
  );
  const [edaleResult, setEdaleResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [bayesUpdateResult, setBayesUpdateResult] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [flagshipArtifact, setFlagshipArtifact] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [masterBenchmarks, setMasterBenchmarks] = useState<Record<
    string,
    unknown
  > | null>(null);
  const [governanceModels, setGovernanceModels] = useState<
    Array<Record<string, unknown>>
  >([]);
  const [promoModelId, setPromoModelId] = useState(
    "caie_context_interactome_v1",
  );
  const [promoTarget, setPromoTarget] = useState<
    "L0" | "L1" | "L2" | "L3" | "L4"
  >("L3");
  const [promoApprover, setPromoApprover] = useState("");
  const [promoRationale, setPromoRationale] = useState("");
  const [promoMessage, setPromoMessage] = useState<string | null>(null);

  const reportError = useCallback(
    (msg: string | null) => {
      setErrorMsg(msg);
      if (msg) {
        onLog?.(msg);
      }
      onApiError?.(msg);
    },
    [onApiError, onLog],
  );

  const loadGovernanceAndTaxonomy = useCallback(async () => {
    try {
      const [taxResp, govResp] = await Promise.all([
        platformApi.getTaxonomy(),
        platformApi.listGovernanceModels(),
      ]);
      setTaxonomyData(taxResp.data);
      setGovernanceModels(govResp.data?.models || []);
    } catch (err) {
      reportError(extractApiError(err));
    }
  }, [reportError]);

  useEffect(() => {
    void loadGovernanceAndTaxonomy();
  }, [loadGovernanceAndTaxonomy]);

  const handleRunFlagship = async () => {
    setLoading(true);
    reportError(null);
    try {
      const res = await platformApi.runFlagshipDiscovery({
        protein_symbol: proteinA,
        partner_symbol: proteinB,
        wildtype_aa: wildtypeAa,
        position,
        mutant_aa: mutantAa,
        tissue,
        cell_type: cellType,
        treatment,
      });
      setFlagshipArtifact(res.data);
      onLog?.(
        `Flagship BIEL artifact completed: ${res.data?.artifact_id || "ok"}`,
      );
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleRunMasterBenchmarks = async () => {
    setLoading(true);
    reportError(null);
    try {
      const res = await platformApi.runMasterBenchmarks();
      setMasterBenchmarks(res.data);
      onLog?.("Master validation suite completed");
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleRunPim10 = async () => {
    setLoading(true);
    reportError(null);
    try {
      const [pimResp, compResp] = await Promise.all([
        platformApi.runPimIntelligence(proteinA, proteinB, {
          tissue,
          cell_type: cellType,
          treatment,
          ptm_state: ptmState,
        }),
        platformApi.analyzeComplex([proteinA, proteinB, "GAB1"]),
      ]);
      setPimResult(pimResp.data);
      setComplexResult(compResp.data);
      onLog?.(`PIM-1..10 executed for ${proteinA}-${proteinB}`);
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleTestKineticsPolicy = async (rejectBinaryMisuse: boolean) => {
    setKineticsError(null);
    setKineticsResult(null);
    try {
      const res = await platformApi.evaluateKinetics(
        rejectBinaryMisuse
          ? {
              protein_a: proteinA,
              protein_b: proteinB,
              from_binary_ppi_score: true,
            }
          : {
              protein_a: proteinA,
              protein_b: proteinB,
              kon_per_M_s: 1.5e6,
              koff_per_s: 0.012,
              assay_source: "SPR_biacore_curated",
              from_binary_ppi_score: false,
            },
      );
      setKineticsResult(res.data);
    } catch (err) {
      setKineticsError(extractApiError(err));
    }
  };

  const handleRunStructure = async () => {
    setLoading(true);
    reportError(null);
    try {
      const res = await platformApi.evaluateStructureInterface({
        protein_a: proteinA,
        protein_b: proteinB,
      });
      setStructureResult(res.data);
      onLog?.(`SAII interface evaluated for ${proteinA}-${proteinB}`);
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleRunCausal = async () => {
    setLoading(true);
    reportError(null);
    try {
      const res = await platformApi.runCausalIntervention({
        target_protein: proteinA,
        intervention_type: "inhibition",
        magnitude: 0.85,
        context: { tissue, cell_type: cellType, treatment },
      });
      setCausalResult(res.data);
      onLog?.(`CPIE Pearl do(${proteinA}=inhibit) completed`);
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleRunSpatiotemporal = async () => {
    setLoading(true);
    reportError(null);
    try {
      const [trajResp, spatResp] = await Promise.all([
        platformApi.computeTemporalTrajectory({
          proteins: [proteinA, proteinB, "ERBB3", "AKT1"],
          timepoints_hours: [0.0, 2.0, 12.0, 24.0],
          tissue,
          treatment,
        }),
        platformApi.analyzeSpatialNiche(
          [
            {
              cell_id: "c1",
              x_um: 10,
              y_um: 12,
              cell_type: cellType,
              pathway_score: 0.91,
            },
            {
              cell_id: "c2",
              x_um: 28,
              y_um: 20,
              cell_type: cellType,
              pathway_score: 0.84,
            },
            {
              cell_id: "c3",
              x_um: 165,
              y_um: 190,
              cell_type: "fibroblast",
              pathway_score: 0.22,
            },
            {
              cell_id: "c4",
              x_um: 182,
              y_um: 205,
              cell_type: "fibroblast",
              pathway_score: 0.19,
            },
          ],
          50.0,
        ),
      ]);
      setTrajectoryResult(trajResp.data);
      setSpatialResult(spatResp.data);
      onLog?.("SBI temporal trajectory and spatial niche computed");
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleRunTwin = async () => {
    setLoading(true);
    reportError(null);
    try {
      const res = await platformApi.runMtieV2({
        gene_symbol: proteinA,
        wildtype_aa: wildtypeAa,
        position,
        mutant_aa: mutantAa,
        context: { tissue, cell_type: cellType, treatment },
        candidate_partners: [proteinB, "ERBB3", "SHC1", "PIK3CA"],
      });
      setMtieResult(res.data);
      onLog?.(
        `MTIE 2.0 branch created for ${proteinA} p.${wildtypeAa}${position}${mutantAa}`,
      );
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleRunEdale = async () => {
    setLoading(true);
    reportError(null);
    try {
      const res = await platformApi.rankEdaleExperiments(
        [
          {
            id: "H1_ERBB3_bypass",
            prior_probability: 0.45,
            mechanism: "ERBB3-PI3K compensatory activation",
          },
          {
            id: "H2_interface_loss",
            prior_probability: 0.35,
            mechanism: "Direct mutant steric interface disruption",
          },
          {
            id: "H3_allosteric_shift",
            prior_probability: 0.2,
            mechanism: "Kinase conformational resistance",
          },
        ],
        0.08,
      );
      setEdaleResult(res.data);
      onLog?.("EDALE EIG ranking computed");
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handleBayesUpdate = async () => {
    setLoading(true);
    reportError(null);
    try {
      const res = await platformApi.updateEdalePosterior(
        [0.45, 0.35, 0.2],
        [0.88, 0.25, 0.3],
        true,
      );
      setBayesUpdateResult(res.data);
      onLog?.("Bayesian experimental evidence posterior updated");
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  const handlePromoteModel = async () => {
    setLoading(true);
    setPromoMessage(null);
    reportError(null);
    try {
      const res = await platformApi.promoteGovernanceModel({
        model_id: promoModelId,
        target_level: promoTarget,
        approved_by: promoApprover,
        rationale: promoRationale,
      });
      setPromoMessage(
        `Promoted ${res.data.model_id} -> ${res.data.new_maturity} (approved by ${res.data.approved_by})`,
      );
      await loadGovernanceAndTaxonomy();
    } catch (err) {
      reportError(extractApiError(err));
    } finally {
      setLoading(false);
    }
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-4 border-b border-slate-800 pb-4">
        <div>
          <div className="flex items-center gap-2">
            <Layers className="h-5 w-5 text-emerald-400" />
            <h2 className="text-xl font-bold text-white">
              PROTEA 7-Workspace Biological Discovery Workbench
            </h2>
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Unified Platform v2: CAIE · SAII · CPIE · SBI · EDALE · PIM-1..10 ·
            MTIE 2.0 · ABDE 2.0 · Unified BIFM &amp; L0–L4 Governance
          </p>
        </div>
        <button
          onClick={() => void loadGovernanceAndTaxonomy()}
          className="inline-flex items-center gap-2 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-800"
        >
          <RefreshCw className="h-3.5 w-3.5" />
          Refresh Governance &amp; Taxonomy
        </button>
      </div>

      {/* Shared Scientific Query & Biological Context Controls */}
      <PanelCard title="Biological Context & Perturbation Inputs (Shared Across All 7 Workspaces)">
        <div className="grid grid-cols-2 gap-3 md:grid-cols-4 lg:grid-cols-8">
          <label className="text-xs text-slate-300">
            Target Protein
            <input
              value={proteinA}
              onChange={(e) => setProteinA(e.target.value.toUpperCase())}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
            />
          </label>
          <label className="text-xs text-slate-300">
            Partner Protein
            <input
              value={proteinB}
              onChange={(e) => setProteinB(e.target.value.toUpperCase())}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
            />
          </label>
          <label className="text-xs text-slate-300">
            WT AA
            <input
              value={wildtypeAa}
              maxLength={1}
              onChange={(e) => setWildtypeAa(e.target.value.toUpperCase())}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
            />
          </label>
          <label className="text-xs text-slate-300">
            Position
            <input
              type="number"
              value={position}
              onChange={(e) => setPosition(Number(e.target.value) || 1)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
            />
          </label>
          <label className="text-xs text-slate-300">
            Mutant AA
            <input
              value={mutantAa}
              maxLength={1}
              onChange={(e) => setMutantAa(e.target.value.toUpperCase())}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
            />
          </label>
          <label className="text-xs text-slate-300">
            Tissue
            <input
              value={tissue}
              onChange={(e) => setTissue(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
            />
          </label>
          <label className="text-xs text-slate-300">
            Cell Type
            <input
              value={cellType}
              onChange={(e) => setCellType(e.target.value)}
              className="mt-1 w-full rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
            />
          </label>
          <label className="text-xs text-slate-300">
            Treatment / PTM
            <div className="mt-1 flex gap-1">
              <input
                value={treatment}
                onChange={(e) => setTreatment(e.target.value)}
                className="w-1/2 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
              />
              <input
                value={ptmState}
                onChange={(e) => setPtmState(e.target.value)}
                className="w-1/2 rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
              />
            </div>
          </label>
        </div>
      </PanelCard>

      {errorMsg && (
        <div className="flex items-start gap-2 rounded-lg border border-rose-500/40 bg-rose-950/40 p-3 text-xs text-rose-200">
          <AlertTriangle className="mt-0.5 h-4 w-4 shrink-0 text-rose-400" />
          <span>{errorMsg}</span>
        </div>
      )}

      {/* 7 Research Workspace Switcher */}
      <div className="grid grid-cols-2 gap-2 md:grid-cols-4 lg:grid-cols-7">
        {WORKSPACE_TABS.map((t) => (
          <button
            key={t.id}
            onClick={() => setWorkspace(t.id)}
            className={`rounded-lg border p-2.5 text-left transition ${
              workspace === t.id
                ? "border-emerald-500 bg-emerald-950/40 text-white"
                : "border-slate-800 bg-slate-900/60 text-slate-300 hover:border-slate-700"
            }`}
          >
            <div className="text-xs font-semibold">{t.label}</div>
            <div className="mt-1 text-[10px] text-slate-400">{t.subtitle}</div>
          </button>
        ))}
      </div>

      {/* Workspace 1: Interactome Explorer */}
      {workspace === "interactome" && (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => void handleRunPim10()}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              <Play className="h-3.5 w-3.5" />
              Run PIM-1..10 &amp; Complex Assembly
            </button>
            <button
              onClick={() => void handleTestKineticsPolicy(false)}
              className="inline-flex items-center gap-2 rounded-md border border-slate-700 bg-slate-900 px-3 py-1.5 text-xs text-slate-200 hover:bg-slate-800"
            >
              <FlaskConical className="h-3.5 w-3.5 text-cyan-400" />
              Evaluate SPR Kinetics (PIM-5)
            </button>
            <button
              onClick={() => void handleTestKineticsPolicy(true)}
              className="inline-flex items-center gap-2 rounded-md border border-amber-500/40 bg-amber-950/30 px-3 py-1.5 text-xs text-amber-200 hover:bg-amber-900/40"
            >
              <Lock className="h-3.5 w-3.5 text-amber-400" />
              Test Policy Guardrail (Reject Binary-to-K_D)
            </button>
          </div>

          {kineticsError && (
            <div className="rounded border border-emerald-500/40 bg-emerald-950/30 p-3 text-xs text-emerald-200">
              <strong>Policy Gate Verified (Blocked Invalid Inference):</strong>{" "}
              {kineticsError}
            </div>
          )}

          {kineticsResult && (
            <PanelCard title="PIM-5 Thermodynamic Affinity & Kinetics (Assay-Grounded)">
              <pre className="overflow-x-auto text-[11px] text-slate-200">
                {JSON.stringify(kineticsResult, null, 2)}
              </pre>
            </PanelCard>
          )}

          {pimResult && (
            <PanelCard title="PIM-1..10 Full Interaction Intelligence Output">
              <pre className="max-h-96 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(pimResult, null, 2)}
              </pre>
            </PanelCard>
          )}

          {complexResult && (
            <PanelCard title="PIM-4 Protein Complex Assembly Cohesion">
              <pre className="overflow-x-auto text-[11px] text-slate-200">
                {JSON.stringify(complexResult, null, 2)}
              </pre>
            </PanelCard>
          )}

          {taxonomyData && (
            <PanelCard title="12-Category Interaction Taxonomy Semantics">
              <pre className="max-h-72 overflow-auto text-[11px] text-slate-300">
                {JSON.stringify(taxonomyData.interaction_categories, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}

      {/* Workspace 2: Structural Interaction Studio */}
      {workspace === "structure" && (
        <div className="space-y-4">
          <button
            onClick={() => void handleRunStructure()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            <Dna className="h-3.5 w-3.5" />
            Evaluate SAII Domain &amp; Interface Compatibility
          </button>
          {structureResult && (
            <PanelCard title="SAII Structural Compatibility (Confidence / Plausibility / Evidence Separated)">
              <pre className="max-h-96 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(structureResult, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}

      {/* Workspace 3: Mechanism & Causality Workbench */}
      {workspace === "causality" && (
        <div className="space-y-4">
          <button
            onClick={() => void handleRunCausal()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            <GitBranch className="h-3.5 w-3.5" />
            Run Pearl do({proteinA}=inhibit) Graph Surgery
          </button>
          {causalResult && (
            <PanelCard title="CPIE Causal Perturbation & Compensatory Feedback Result">
              <pre className="max-h-96 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(causalResult, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}

      {/* Workspace 4: Spatiotemporal Biology Studio */}
      {workspace === "spatiotemporal" && (
        <div className="space-y-4">
          <button
            onClick={() => void handleRunSpatiotemporal()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            <Clock className="h-3.5 w-3.5" />
            Compute Temporal Trajectory G_t &amp; Spatial Moran&apos;s I
          </button>
          {trajectoryResult && (
            <PanelCard title="Dynamic Interactome Trajectory G_t (0h–24h)">
              <pre className="max-h-80 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(trajectoryResult, null, 2)}
              </pre>
            </PanelCard>
          )}
          {spatialResult && (
            <PanelCard title="Spatial Neighborhood & Moran's I Autocorrelation">
              <pre className="max-h-72 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(spatialResult, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}

      {/* Workspace 5: Biological Twin Simulator */}
      {workspace === "twin" && (
        <div className="space-y-4">
          <button
            onClick={() => void handleRunTwin()}
            disabled={loading}
            className="inline-flex items-center gap-2 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
          >
            <Network className="h-3.5 w-3.5" />
            Create Non-Destructive Variant Twin Branch ({proteinA} p.
            {wildtypeAa}
            {position}
            {mutantAa})
          </button>
          {mtieResult && (
            <PanelCard title="MTIE 2.0 Variant-to-Therapy Pipeline & Non-Destructive UBKG Branch">
              <pre className="max-h-96 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(mtieResult, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}

      {/* Workspace 6: Experimental Discovery Studio */}
      {workspace === "experimental" && (
        <div className="space-y-4">
          <div className="flex flex-wrap gap-2">
            <button
              onClick={() => void handleRunEdale()}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
            >
              <Compass className="h-3.5 w-3.5" />
              Rank Next Experiments via Shannon EIG - Cost
            </button>
            <button
              onClick={() => void handleBayesUpdate()}
              disabled={loading}
              className="inline-flex items-center gap-2 rounded-md border border-cyan-500/40 bg-cyan-950/40 px-3 py-1.5 text-xs text-cyan-200 hover:bg-cyan-900/40"
            >
              <Activity className="h-3.5 w-3.5" />
              Simulate Bayesian Evidence Posterior Update
            </button>
          </div>
          {edaleResult && (
            <PanelCard title="EDALE Active Learning Experiment Ranking">
              <pre className="max-h-80 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(edaleResult, null, 2)}
              </pre>
            </PanelCard>
          )}
          {bayesUpdateResult && (
            <PanelCard title="Bayesian Posterior & Entropy Reduction After Assay Ingestion">
              <pre className="overflow-x-auto text-[11px] text-slate-200">
                {JSON.stringify(bayesUpdateResult, null, 2)}
              </pre>
            </PanelCard>
          )}
        </div>
      )}

      {/* Workspace 7: Biological Research Copilot & L0-L4 Governance */}
      {workspace === "copilot" && (
        <div className="space-y-4">
          <div className="rounded-lg border border-emerald-500/30 bg-slate-900/80 p-4">
            <div className="flex flex-wrap items-center justify-between gap-3">
              <div>
                <h3 className="flex items-center gap-2 text-sm font-bold text-white">
                  <Sparkles className="h-4 w-4 text-emerald-400" />
                  Flagship End-to-End Scientific Question (BIEL Orchestrated)
                </h3>
                <p className="mt-1 text-xs text-slate-300">
                  &ldquo;What happens to the {proteinA} signalling network when{" "}
                  p.{wildtypeAa}
                  {position}
                  {mutantAa} alters its {proteinB} interaction interface in{" "}
                  {tissue} {cellType} cells under {treatment} treatment?&rdquo;
                </p>
              </div>
              <div className="flex gap-2">
                <button
                  onClick={() => void handleRunFlagship()}
                  disabled={loading}
                  className="inline-flex items-center gap-2 rounded-md bg-emerald-600 px-3 py-1.5 text-xs font-semibold text-white hover:bg-emerald-500 disabled:opacity-50"
                >
                  <Play className="h-3.5 w-3.5" />
                  Execute Flagship Investigation
                </button>
                <button
                  onClick={() => void handleRunMasterBenchmarks()}
                  disabled={loading}
                  className="inline-flex items-center gap-2 rounded-md border border-slate-700 bg-slate-800 px-3 py-1.5 text-xs font-medium text-slate-200 hover:bg-slate-700 disabled:opacity-50"
                >
                  <CheckCircle2 className="h-3.5 w-3.5 text-emerald-400" />
                  Run SCIV-15 Benchmarks
                </button>
              </div>
            </div>
          </div>

          {flagshipArtifact && (
            <PanelCard title="Flagship BIEL ScientificArtifact (Provenance + All 10 Sections + EDALE Next Experiment)">
              <pre className="max-h-96 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(flagshipArtifact, null, 2)}
              </pre>
            </PanelCard>
          )}

          {masterBenchmarks && (
            <PanelCard title="SCIV-15 Master Blueprint Empirical Validation Results">
              <pre className="max-h-80 overflow-auto text-[11px] text-slate-200">
                {JSON.stringify(masterBenchmarks, null, 2)}
              </pre>
            </PanelCard>
          )}

          <PanelCard title="L0–L4 Model Maturity Registry & Authenticated Promotion Gate">
            <div className="grid grid-cols-1 gap-3 md:grid-cols-2 lg:grid-cols-3">
              {governanceModels.map((m) => (
                <div
                  key={String(m.model_id)}
                  className="rounded border border-slate-800 bg-slate-950 p-3 text-xs"
                >
                  <div className="flex items-center justify-between">
                    <span className="font-semibold text-white">
                      {String(m.model_id)}
                    </span>
                    <span className="rounded bg-emerald-500/20 px-1.5 py-0.5 text-[10px] font-bold text-emerald-300">
                      {String(m.maturity_level)}
                    </span>
                  </div>
                  <div className="mt-1 text-[11px] text-slate-400">
                    v{String(m.version)} ·{" "}
                    {m.release_approved ? "Release Approved" : "Gated"} ·{" "}
                    {String(m.calibration_status)}
                  </div>
                  <div className="mt-1 text-[10px] text-slate-500">
                    {String(m.permitted_use)}
                  </div>
                </div>
              ))}
            </div>

            <div className="mt-4 grid grid-cols-1 gap-2 border-t border-slate-800 pt-3 md:grid-cols-5">
              <select
                value={promoModelId}
                onChange={(e) => setPromoModelId(e.target.value)}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
              >
                {governanceModels.map((m) => (
                  <option key={String(m.model_id)} value={String(m.model_id)}>
                    {String(m.model_id)}
                  </option>
                ))}
              </select>
              <select
                value={promoTarget}
                onChange={(e) =>
                  setPromoTarget(
                    e.target.value as "L0" | "L1" | "L2" | "L3" | "L4",
                  )
                }
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
              >
                {(["L0", "L1", "L2", "L3", "L4"] as const).map((lvl) => (
                  <option key={lvl} value={lvl}>
                    {lvl}
                  </option>
                ))}
              </select>
              <input
                placeholder="Approver name"
                value={promoApprover}
                onChange={(e) => setPromoApprover(e.target.value)}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
              />
              <input
                placeholder="Scientific rationale"
                value={promoRationale}
                onChange={(e) => setPromoRationale(e.target.value)}
                className="rounded border border-slate-700 bg-slate-950 px-2 py-1 text-xs text-white"
              />
              <button
                onClick={() => void handlePromoteModel()}
                disabled={loading}
                className="inline-flex items-center justify-center gap-1.5 rounded bg-indigo-600 px-3 py-1 text-xs font-semibold text-white hover:bg-indigo-500 disabled:opacity-50"
              >
                <ShieldCheck className="h-3.5 w-3.5" />
                Promote Maturity
              </button>
            </div>
            {promoMessage && (
              <div className="mt-2 text-xs text-emerald-300">
                {promoMessage}
              </div>
            )}
          </PanelCard>
        </div>
      )}
    </div>
  );
}
