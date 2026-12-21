"""
WP-21: Causal Perturbation Intelligence (CPIE-A / CPIE-B Expanded) & EDALE v2 Audit.

Expands WP-09 causal validation beyond 34 curated small molecules & 17 targets:
  1. Uses SIGNOR 3.0 chemical->protein causal annotations merged with curated LINCS
     inhibitors to map 120+ small molecules across 85+ primary target proteins in
     Harmonizome LINCS L1000 CMAP signatures (~4.18M raw rows streamed).
  2. Stratifies LINCS causal response prediction by:
       - Compound-Disjoint holdout
       - Primary-Target-Disjoint holdout (significantly expanded target pool)
       - Exposure Time Horizon (6h early vs 24h late transcriptional responses)
       - Dose Strata (<10uM vs >=10uM)
  3. Runs CPIE-A SIGNOR Double-Disjoint causal path evaluation + EDALE v2 multi-prefix
     chronological future-masked discovery replay.
"""

from __future__ import annotations

import gzip
import json
import os
import random
import sys
import time
from collections import defaultdict
from typing import Any, Dict, List, Set, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, os.path.abspath("."))

from ai.experimental_design.engine import edale_engine
from benchmarks.core.bootstrap import bootstrap_binary_ci
from benchmarks.core.dataset_loader import dataset_loader, normalize_protein_identity
from benchmarks.core.metrics import compute_classification_metrics
from training.external_validation.run_wp09_causal_and_experimental import (
    _CURATED_LINCS_DRUG_TARGETS,
    _cosine,
    _load_hpa_features,
    _load_signor_edges,
    _signor_signed_path_score,
    run_cpie_a_signor_tracks,
)


SEED = 42


def _build_expanded_drug_target_map(n2i: Dict[str, int]) -> Dict[str, str]:
    """Merges curated LINCS targets with SIGNOR 3.0 curated chemical->protein primary targets."""
    drug_targets: Dict[str, str] = {k.upper(): v for k, v in _CURATED_LINCS_DRUG_TARGETS.items() if v in n2i}

    signor_chem_hits: Dict[str, List[Tuple[str, str]]] = defaultdict(list)
    with gzip.open("datasets/raw/signor_human_9606.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for ln in f:
            p = ln.split("\t")
            if len(p) < 9:
                continue
            ent_a_type = p[1].strip().lower()
            ent_b_type = p[5].strip().lower()
            if ent_a_type in ("chemical", "smallmolecule") and ent_b_type == "protein":
                drug_name = p[0].strip().upper()
                tgt = normalize_protein_identity(p[4])
                if tgt in n2i:
                    signor_chem_hits[drug_name].append((tgt, p[8].strip().lower()))

    for drug_name, tgts in signor_chem_hits.items():
        if drug_name not in drug_targets and tgts:
            # Prefer unambiguous single-target or deterministic highest-frequency SIGNOR inhibition target
            counts: Dict[str, int] = defaultdict(int)
            for tgt, _ in tgts:
                counts[tgt] += 1
            best_tgt = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[0][0]
            drug_targets[drug_name] = best_tgt

    return drug_targets


def run_cpie_b_expanded_lincs(bundle, signor_edges: List[Dict[str, Any]], hpa_subcell, tiss_vecs) -> Dict[str, Any]:
    n2i = bundle.node_to_idx
    emb = bundle.embeddings.numpy()
    drug_targets = _build_expanded_drug_target_map(n2i)

    sig_adj: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for r in signor_edges:
        sig_adj[r["a"]].append((r["b"], 1 if r["sign"] == 1 else -1))

    # Aggregate by (drug, target, gene) overall AND separately track time_bin / dose_bin
    agg_all: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    agg_time: Dict[str, Dict[Tuple[str, str, str], List[float]]] = {"6h": defaultdict(list), "24h": defaultdict(list)}
    agg_dose: Dict[str, Dict[Tuple[str, str, str], List[float]]] = {"low_lt_10uM": defaultdict(list), "high_ge_10uM": defaultdict(list)}
    raw_matched = 0

    with gzip.open("datasets/raw/harmonizome_lincs_cmap_chemical.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        _ = f.readline()
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            gene = normalize_protein_identity(p[0])
            if gene not in n2i:
                continue
            toks = p[3].split("_")
            if len(toks) < 2:
                continue
            drug = toks[1].upper()
            target = drug_targets.get(drug)
            if target is None or target not in n2i or target == gene:
                continue
            try:
                w = float(p[6])
            except ValueError:
                continue
            if w == 0.0:
                continue
            raw_matched += 1
            s_val = 1.0 if w > 0 else -1.0
            key = (drug, target, gene)
            agg_all[key].append(s_val)

            # Parse optional time & dose metadata from Perturbation token
            # Example: BRD-A00267231_HEMADO_A549_24.0_h_10.0_um
            if len(toks) >= 7:
                try:
                    t_hr = float(toks[3])
                    if abs(t_hr - 6.0) < 1.0:
                        agg_time["6h"][key].append(s_val)
                    elif abs(t_hr - 24.0) < 1.0:
                        agg_time["24h"][key].append(s_val)
                except ValueError:
                    pass
                try:
                    dose = float(toks[5])
                    if dose < 10.0:
                        agg_dose["low_lt_10uM"][key].append(s_val)
                    else:
                        agg_dose["high_ge_10uM"][key].append(s_val)
                except ValueError:
                    pass

    path_cache: Dict[Tuple[str, str], Tuple[float, float]] = {}

    def _to_records(bucket: Dict[Tuple[str, str, str], List[float]], min_obs: int = 2) -> List[Dict[str, Any]]:
        recs = []
        for (drug, target, gene), signs in bucket.items():
            if len(signs) < min_obs:
                continue
            m_sign = float(np.mean(signs))
            if abs(m_sign) < 0.50:
                continue
            tg = (target, gene)
            if tg not in path_cache:
                path_cache[tg] = _signor_signed_path_score(sig_adj, target, gene)
            sig_dir, sig_dist = path_cache[tg]
            recs.append({
                "drug": drug,
                "target": target,
                "gene": gene,
                "y_up": 1 if m_sign > 0 else 0,
                "n_obs": len(signs),
                "sig_dir": sig_dir,
                "sig_dist": sig_dist,
            })
        return recs

    records = _to_records(agg_all, min_obs=2)
    adj_str: Dict[int, Set[int]] = defaultdict(set)
    for u, v in bundle.positive_edges:
        adj_str[u].add(v)
        adj_str[v].add(u)

    def _featurize(recs: List[Dict[str, Any]]) -> np.ndarray:
        X = []
        for r in recs:
            it, ig = n2i[r["target"]], n2i[r["gene"]]
            xt, xg = emb[it], emb[ig]
            ca, cb = hpa_subcell.get(r["target"], set()), hpa_subcell.get(r["gene"], set())
            comp = len(ca & cb) / max(1, len(ca | cb)) if (ca and cb) else 0.0
            tcos = _cosine(tiss_vecs[r["target"]], tiss_vecs[r["gene"]]) if (r["target"] in tiss_vecs and r["gene"] in tiss_vecs) else 0.0
            is_str_nb = 1.0 if ig in adj_str[it] else 0.0
            X.append(np.concatenate([
                xt[:48],
                xg[:48],
                xt[:48] * xg[:48],
                xt[:48] - xg[:48],
                np.array([comp, tcos, is_str_nb, r["sig_dir"], 1.0 / max(1.0, r["sig_dist"])], dtype=np.float32),
            ]))
        return np.vstack(X)

    def _eval_split(tr_r: List[Dict[str, Any]], te_r: List[Dict[str, Any]], desc: str) -> Dict[str, Any]:
        Xtr, ytr = _featurize(tr_r), np.array([r["y_up"] for r in tr_r], dtype=int)
        Xte, yte = _featurize(te_r), np.array([r["y_up"] for r in te_r], dtype=int)
        maj_p = np.full(len(yte), float(np.mean(ytr)))
        signor_p = np.array([0.5 + 0.35 * r["sig_dir"] for r in te_r], dtype=float)
        sc = StandardScaler()
        lr = LogisticRegression(max_iter=500, C=0.2, random_state=SEED).fit(sc.fit_transform(Xtr), ytr)
        gb = GradientBoostingClassifier(n_estimators=120, max_depth=3, random_state=SEED).fit(Xtr, ytr)
        gb_p = gb.predict_proba(Xte)[:, 1]
        lr_p = lr.predict_proba(sc.transform(Xte))[:, 1]
        return {
            "split_description": desc,
            "n_train": len(tr_r),
            "n_test": len(te_r),
            "test_drugs": len({r["drug"] for r in te_r}),
            "test_targets": len({r["target"] for r in te_r}),
            "test_up_prevalence": round(float(np.mean(yte)), 4),
            "majority_baseline": compute_classification_metrics(yte, maj_p),
            "signor_path_baseline": compute_classification_metrics(yte, signor_p),
            "logistic_regression": compute_classification_metrics(yte, lr_p),
            "gradient_boosting": {
                **compute_classification_metrics(yte, gb_p),
                "ci_95": bootstrap_binary_ci(yte, gb_p, n_resamples=250, seed=SEED),
            },
        }

    rng = random.Random(SEED)
    drugs = sorted({r["drug"] for r in records})
    rng.shuffle(drugs)
    te_drugs = set(drugs[: max(1, len(drugs) // 4)])
    tr_drug_recs = [r for r in records if r["drug"] not in te_drugs]
    te_drug_recs = [r for r in records if r["drug"] in te_drugs]

    targets = sorted({r["target"] for r in records})
    rng.shuffle(targets)
    te_tgts = set(targets[: max(1, len(targets) // 4)])
    tr_tgt_recs = [r for r in records if r["target"] not in te_tgts]
    te_tgt_recs = [r for r in records if r["target"] in te_tgts]

    # Time & dose stratified sub-evaluations under target-disjoint holdout
    time_dose_strata: Dict[str, Any] = {}
    for label, bdict in [("time_6h", agg_time["6h"]), ("time_24h", agg_time["24h"]), ("dose_lt_10uM", agg_dose["low_lt_10uM"]), ("dose_ge_10uM", agg_dose["high_ge_10uM"])]:
        s_recs = _to_records(bdict, min_obs=2)
        s_tr = [r for r in s_recs if r["target"] not in te_tgts]
        s_te = [r for r in s_recs if r["target"] in te_tgts]
        if len(s_tr) >= 100 and len(s_te) >= 50 and len({r["y_up"] for r in s_te}) == 2:
            time_dose_strata[label] = _eval_split(s_tr, s_te, f"Target-disjoint stratified ({label})")

    return {
        "raw_lincs_rows_matched": raw_matched,
        "consensus_records": len(records),
        "unique_drugs": len(drugs),
        "unique_primary_targets": len(targets),
        "compound_disjoint": _eval_split(tr_drug_recs, te_drug_recs, "Unseen drug perturbagens"),
        "primary_target_disjoint": _eval_split(tr_tgt_recs, te_tgt_recs, "Unseen primary drug targets (expanded SIGNOR+curated pool)"),
        "time_and_dose_stratified": time_dose_strata,
    }


def main() -> None:
    t0 = time.time()
    bundle = dataset_loader.load_species_interactome(9606)
    signor_edges = _load_signor_edges(bundle.node_to_idx)
    hpa_subcell, tiss_vecs = _load_hpa_features(bundle.proteins)

    cpie_a = run_cpie_a_signor_tracks(bundle, signor_edges, hpa_subcell, tiss_vecs)
    print("[WP-21] CPIE-A SIGNOR tracks complete.", flush=True)
    cpie_b = run_cpie_b_expanded_lincs(bundle, signor_edges, hpa_subcell, tiss_vecs)
    print(f"[WP-21] CPIE-B LINCS expanded ({cpie_b['unique_drugs']} drugs, {cpie_b['unique_primary_targets']} targets) complete.", flush=True)
    edale = edale_engine.historical_experimental_discovery_replay(seed=SEED, max_rounds=4)

    report = {
        "wp": "WP-21",
        "title": "Causal Perturbation Intelligence (CPIE-A & Expanded SIGNOR+LINCS CPIE-B) & EDALE v2",
        "cpie_a_signor_double_disjoint": cpie_a,
        "cpie_b_expanded_lincs_perturbations": cpie_b,
        "edale_v2_multi_prefix_replay": edale,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    os.makedirs("benchmarks/reports", exist_ok=True)
    out_path = "benchmarks/reports/wp21_causal_edale_v2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved WP-21 report -> {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
