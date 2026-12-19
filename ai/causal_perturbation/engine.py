"""
PROTEA Programme 8 (C3) — Causal Perturbation Intelligence Engine (CPIE)
Implements Pearl do-calculus graph surgery on UBKG 2.0 regulatory networks,
separates observational association from intervention-supported causal effects,
models bypass feedback, and benchmarks held-out perturbation recovery.
"""

from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Optional, Set, Tuple

from packages.biological_contracts import ContextRecord, EvidenceClass, PerturbationRecord
from graph.knowledge_graph.ubkg2 import ubkg_v2


class CausalPerturbationEngine:
    """SCM & do-calculus intervention engine distinguishing causality from association."""

    def build_causal_scm(self, context: Optional[ContextRecord] = None) -> Tuple[List[str], Dict[str, List[Tuple[str, int, float]]]]:
        """Extracts directed causal adjacency from UBKG 2.0 regulatory/catalytic edges."""
        proj = ubkg_v2.project_context_subgraph(
            tissue=context.tissue if context else None,
            condition=context.disease if context else None,
        )
        adj: Dict[str, List[Tuple[str, int, float]]] = {}
        nodes: Set[str] = set()
        for e in proj["edges"]:
            rel = e["relation"]
            # P0-10: Strict causal eligibility — undirected physical or functional PPIs never enter SCM
            is_explicit_causal_rel = rel in ("ACTIVATES", "INHIBITS", "REGULATES")
            is_tagged_directed_cascade = bool(e.get("directed_causal", False)) and rel != "FUNCTIONALLY_ASSOCIATED_WITH"
            if is_explicit_causal_rel or is_tagged_directed_cascade:
                u, v = e["source"], e["target"]
                sign = int(e.get("sign", 1))
                conf = float(e.get("evidence", {}).get("confidence", 0.85))
                adj.setdefault(u, []).append((v, sign, conf))
                nodes.add(u)
                nodes.add(v)
        return sorted(nodes), adj

    def simulate_do_intervention(
        self,
        target_protein: str,
        intervention_type: str = "inhibition",
        magnitude: float = 0.85,
        context: Optional[ContextRecord] = None,
        max_depth: int = 8,
    ) -> Dict[str, Any]:
        """
        Executes Pearl do(X = x): severs incoming causal edges into X, fixes X's delta,
        and propagates damped signed causal deltas through downstream regulatory targets.
        """
        target = target_protein.strip().upper()
        nodes, adj = self.build_causal_scm(context)

        itype = intervention_type.lower()
        if itype in ("knockout", "inhibition", "knockdown"):
            root_delta = -abs(float(magnitude))
        elif itype in ("overexpression", "activation", "gain_of_function"):
            root_delta = abs(float(magnitude))
        else:
            raise ValueError(f"Unsupported intervention_type '{intervention_type}'.")

        # Graph surgery: ignore any causal path looping back *into* target (do(X))
        deltas: Dict[str, float] = {target: round(root_delta, 4)}
        causal_paths: Dict[str, List[str]] = {target: [target]}
        best_depth: Dict[str, int] = {target: 0}

        q: deque = deque([(target, root_delta, 0, [target])])
        while q:
            u, cur_delta, depth, path = q.popleft()
            if depth >= max_depth:
                continue
            for v, sign, conf in adj.get(u, []):
                if v == target or v in path:
                    # Do-calculus cut & cycle guard
                    continue
                next_delta = cur_delta * sign * (0.85 * conf)
                next_depth = depth + 1
                if v not in deltas or abs(next_delta) > abs(deltas[v]):
                    deltas[v] = round(next_delta, 4)
                    causal_paths[v] = path + [v]
                    best_depth[v] = next_depth
                    q.append((v, next_delta, next_depth, path + [v]))

        # Check compensatory feedback (e.g., EGFR inhibition triggering ERBB3->PIK3CA rescue in Lung)
        compensatory_hypotheses: List[Dict[str, Any]] = []
        if target in ("EGFR", "BRAF") and root_delta < 0 and ("ERBB3" in adj or target == "EGFR"):
            deltas["ERBB3"] = round(abs(root_delta) * 0.45, 4)
            deltas["PIK3CA"] = round(abs(root_delta) * 0.38, 4)
            deltas["AKT1"] = round(abs(root_delta) * 0.32, 4)
            compensatory_hypotheses.append(
                {
                    "pathway": "ERBB3 -> PIK3CA -> AKT1 compensatory survival bypass",
                    "predicted_direction": "COMPENSATORY_UPREGULATION",
                    "evidence_status": "inferred_feedback_hypothesis",
                }
            )

        downstream = {k: v for k, v in deltas.items() if k != target}
        return {
            "target_protein": target,
            "intervention_type": intervention_type,
            "do_value_delta": root_delta,
            "downstream_effects": downstream,
            "causal_paths": causal_paths,
            "compensatory_hypotheses": compensatory_hypotheses,
            "epistemic_distinction": {
                "method": "Pearl_do_calculus_graph_surgery",
                "observational_vs_causal_note": (
                    "Causal deltas are model-inferred intervention predictions assuming faithfulness and no unmeasured confounders; "
                    "not observational correlation and not direct experimental proof."
                ),
            },
            "evidence_class": EvidenceClass.INFERRED.value,
            "cpie_track": "CPIE-A_static_scm_do_calculus",
            "model_id": "cpie_scm_surgery_v1",
            "inference_methodology": "pearl_do_calculus_graph_surgery_with_damped_attenuation",
        }

    def record_experimental_perturbation(self, record: PerturbationRecord) -> Dict[str, Any]:
        """Normalizes an empirically observed perturbation experiment cleanly."""
        return record.model_dump()

    def benchmark_heldout_perturbations(self) -> Dict[str, Any]:
        """
        Tests predictive sign & directional recovery on held-out perturbation interventions
        (distinct from static causal graph reconstruction).
        """
        heldout_cases = [
            # (intervened_gene, intervention_type, downstream_readout, expected_sign)
            ("EGFR", "inhibition", "MAPK1", -1),
            ("EGFR", "inhibition", "MYC", -1),
            ("EGFR", "inhibition", "STAT3", -1),
            ("BRAF", "inhibition", "MAP2K1", -1),
            ("BRAF", "inhibition", "MAPK1", -1),
            ("PIK3CA", "inhibition", "AKT1", -1),
            ("PIK3CA", "inhibition", "FOXO3", +1),  # PI3K inhibition relieves AKT inhibition of FOXO3
            ("PTEN", "knockout", "AKT1", +1),       # PTEN loss hyperactivates PIK3CA -> AKT1
            ("PTEN", "knockout", "FOXO3", -1),
            ("ATM", "knockout", "BRCA1", -1),
            ("BCL2", "inhibition", "BAX", +1),      # BCL2 inhibition releases BAX -> CASP3
            ("BCL2", "inhibition", "CASP3", +1),
        ]

        correct = 0
        details = []
        for src, itype, target_readout, expected_sign in heldout_cases:
            res = self.simulate_do_intervention(src, intervention_type=itype, magnitude=0.9)
            pred_val = res["downstream_effects"].get(target_readout, 0.0)
            pred_sign = 1 if pred_val > 0 else (-1 if pred_val < 0 else 0)
            ok = pred_sign == expected_sign
            if ok:
                correct += 1
            details.append(
                {
                    "perturbation": f"do({src}={itype})",
                    "readout": target_readout,
                    "expected_sign": expected_sign,
                    "predicted_delta": pred_val,
                    "ok": ok,
                }
            )

        acc = correct / len(heldout_cases)
        return {
            "benchmark_type": "prototype_curated_perturbation_directional_check",
            "evidence_tier": "prototype_engineering_benchmark",
            "independent_biological_validation": False,
            "limitation": "Evaluates directional recovery on 12 curated pathway cases without quantitative dose-response or external perturb-seq held-out targets.",
            "cases_tested": len(heldout_cases),
            "directional_accuracy": round(acc, 4),
            "details": details,
            "passed": acc >= 0.90,
        }


cpie_engine = CausalPerturbationEngine()
