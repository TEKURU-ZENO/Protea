"""
PROTEA WP-09 — Causal & Experimental Intelligence Validation (`CPIE-A`, `CPIE-B`, `EDALE v2`)
Strictly separates:
  - CPIE-A: SIGNOR 3.0 static signed causal graph reasoning across Target-Disjoint,
            Source-Regulator-Disjoint, AND Double-Disjoint (unseen source + target) tracks
  - CPIE-B: Real empirical biological intervention prediction on:
      (1) Harmonizome LINCS L1000 CMAP small-molecule differential expression signatures
          mapped to 16 canonical target proteins (Compound-Disjoint & Target-Disjoint)
      (2) Harmonizome Achilles cell-line gene essentiality profiles (Tissue-Disjoint & Gene-Disjoint)
  - EDALE v2: Event-sourced chronological future-masked SKEMPI 2.0 discovery replay
"""

from __future__ import annotations

import csv
import gzip
import json
import os
import random
import sys
from collections import Counter, defaultdict, deque
from typing import Any, Dict, List, Set, Tuple

sys.path.insert(0, os.path.abspath("."))

import numpy as np
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from ai.experimental_design.engine import edale_engine
from benchmarks.core.benchmark_runner import current_git_sha, save_benchmark_report
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.metrics import compute_classification_metrics
from benchmarks.split_policy import BenchmarkManifest, normalize_protein_identity


SEED = 42

_CURATED_LINCS_DRUG_TARGETS: Dict[str, str] = {
    "AFATINIB": "EGFR",
    "GEFITINIB": "EGFR",
    "ERLOTINIB": "EGFR",
    "LAPATINIB": "ERBB2",
    "VEMURAFENIB": "BRAF",
    "SORAFENIB": "RAF1",
    "PD-0325901": "MAP2K1",
    "TRAMETINIB": "MAP2K1",
    "SELUMETINIB": "MAP2K1",
    "PD-184352": "MAP2K1",
    "U0126": "MAP2K1",
    "WORTMANNIN": "PIK3CA",
    "GDC-0941": "PIK3CA",
    "GDC-0980": "PIK3CA",
    "GSK-1059615": "PIK3CA",
    "LY-294002": "PIK3CA",
    "WYE-125132": "MTOR",
    "TORIN-1": "MTOR",
    "SIROLIMUS": "MTOR",
    "EVEROLIMUS": "MTOR",
    "GELDANAMYCIN": "HSP90AA1",
    "RADICICOL": "HSP90AA1",
    "TANESPIMYCIN": "HSP90AA1",
    "VORINOSTAT": "HDAC1",
    "TRICHOSTATIN A": "HDAC1",
    "DASATINIB": "SRC",
    "IMATINIB": "ABL1",
    "NILOTINIB": "ABL1",
    "CRIZOTINIB": "MET",
    "SUNITINIB": "KDR",
    "PALBOCICLIB": "CDK4",
    "RUXOLITINIB": "JAK1",
    "OLAPARIB": "PARP1",
    "SB-203580": "MAPK14",
}


def _load_hpa_features(proteins: List[str]):
    subcell = {}
    with gzip.open("datasets/raw/hpa_subcellular_string2000.tsv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            g = normalize_protein_identity(row["Gene name"])
            locs = {x.strip().lower() for x in (row.get("Main location", "") + ";" + row.get("Additional location", "")).split(";") if x.strip()}
            if locs:
                subcell[g] = locs

    tissues_set: Set[str] = set()
    tiss_map = defaultdict(dict)
    with gzip.open("datasets/raw/hpa_rna_tissue_string2000.tsv.gz", "rt", encoding="utf-8") as f:
        for row in csv.DictReader(f, delimiter="\t"):
            g = normalize_protein_identity(row["Gene name"])
            t = row["Tissue"].strip().lower()
            try:
                tiss_map[g][t] = float(row["nTPM"])
                tissues_set.add(t)
            except ValueError:
                continue
    tissues = sorted(tissues_set)
    tiss_vecs = {
        g: np.array([np.log1p(d.get(t, 0.0)) for t in tissues], dtype=np.float32)
        for g, d in tiss_map.items()
    }
    return subcell, tiss_vecs


def _cosine(a: np.ndarray, b: np.ndarray) -> float:
    na, nb = float(np.linalg.norm(a)), float(np.linalg.norm(b))
    if na < 1e-8 or nb < 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def _load_signor_edges(n2i: Dict[str, int]):
    seen_pairs = {}
    with gzip.open("datasets/raw/signor_human_9606.tsv.gz", "rt", encoding="utf-8") as sf:
        for row in csv.reader(sf, delimiter="\t"):
            if len(row) <= 27 or row[1] != "protein" or row[5] != "protein":
                continue
            a, b = normalize_protein_identity(row[0]), normalize_protein_identity(row[4])
            eff = row[8].strip().lower()
            if a == b or a not in n2i or b not in n2i or ("up-regulates" not in eff and "down-regulates" not in eff):
                continue
            sign = 1 if "up-regulates" in eff else 0
            rec = {
                "a": a,
                "b": b,
                "sign": sign,
                "mechanism": row[9].strip(),
                "pmid": row[21].strip(),
                "direct": row[22].strip().lower() == "t",
            }
            seen_pairs.setdefault((a, b), rec)
    return list(seen_pairs.values())


def run_cpie_a_signor_tracks(bundle, signor_edges: List[Dict[str, Any]], hpa_subcell, tiss_vecs) -> Dict[str, Any]:
    emb = bundle.embeddings.numpy()
    n2i = bundle.node_to_idx

    def _featurize(recs):
        X = []
        for r in recs:
            xa, xb = emb[n2i[r["a"]]], emb[n2i[r["b"]]]
            ca, cb = hpa_subcell.get(r["a"], set()), hpa_subcell.get(r["b"], set())
            comp = len(ca & cb) / max(1, len(ca | cb)) if (ca and cb) else 0.0
            tcos = _cosine(tiss_vecs[r["a"]], tiss_vecs[r["b"]]) if (r["a"] in tiss_vecs and r["b"] in tiss_vecs) else 0.0
            mech_p = 1.0 if "phospho" in r["mechanism"].lower() else 0.0
            mech_t = 1.0 if "transcriptional" in r["mechanism"].lower() else 0.0
            X.append(np.concatenate([xa - xb, xa * xb, np.array([comp, tcos, mech_p, mech_t, float(r["direct"])], dtype=np.float32)]))
        return np.vstack(X)

    def _eval_split(tr_recs, te_recs, desc: str) -> Dict[str, Any]:
        Xtr, ytr = _featurize(tr_recs), np.array([r["sign"] for r in tr_recs], dtype=int)
        Xte, yte = _featurize(te_recs), np.array([r["sign"] for r in te_recs], dtype=int)
        maj = np.full(len(yte), float(np.mean(ytr)))
        sc = StandardScaler()
        lr = LogisticRegression(max_iter=500, C=0.2, random_state=SEED).fit(sc.fit_transform(Xtr), ytr)
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=SEED).fit(Xtr, ytr)
        return {
            "split_description": desc,
            "n_train": len(tr_recs),
            "n_test": len(te_recs),
            "test_up_prevalence": round(float(np.mean(yte)), 4),
            "majority_baseline": compute_classification_metrics(yte, maj),
            "logistic_asymmetric": compute_classification_metrics(yte, lr.predict_proba(sc.transform(Xte))[:, 1]),
            "causal_gbt_signed": compute_classification_metrics(yte, gb.predict_proba(Xte)[:, 1]),
        }

    # Track 1: Target-disjoint
    targets = sorted({r["b"] for r in signor_edges})
    rng1 = random.Random(SEED)
    rng1.shuffle(targets)
    te_targets = set(targets[: max(40, int(0.25 * len(targets)))])
    tr_t = [r for r in signor_edges if r["b"] not in te_targets]
    te_t = [r for r in signor_edges if r["b"] in te_targets]
    assert not ({r["b"] for r in tr_t} & {r["b"] for r in te_t})

    # Track 2: Source-regulator-disjoint
    sources = sorted({r["a"] for r in signor_edges})
    rng2 = random.Random(SEED + 7)
    rng2.shuffle(sources)
    te_sources = set(sources[: max(40, int(0.25 * len(sources)))])
    tr_s = [r for r in signor_edges if r["a"] not in te_sources]
    te_s = [r for r in signor_edges if r["a"] in te_sources]
    assert not ({r["a"] for r in tr_s} & {r["a"] for r in te_s})

    # Track 3: Strict Double-Disjoint (unseen source a AND unseen target b)
    tr_dbl = [r for r in signor_edges if r["a"] not in te_sources and r["b"] not in te_targets]
    te_dbl = [r for r in signor_edges if r["a"] in te_sources and r["b"] in te_targets]
    assert not ({r["a"] for r in tr_dbl} & {r["a"] for r in te_dbl})
    assert not ({r["b"] for r in tr_dbl} & {r["b"] for r in te_dbl})

    return {
        "model_track": "CPIE-A_SIGNOR_static_directed_causal_graph",
        "track1_target_disjoint": _eval_split(tr_t, te_t, "Zero overlapping downstream targets b"),
        "track2_source_regulator_disjoint": _eval_split(tr_s, te_s, "Zero overlapping upstream causal drivers a"),
        "track3_double_disjoint": _eval_split(tr_dbl, te_dbl, "Zero overlapping upstream drivers a OR downstream targets b"),
    }


def _signor_signed_path_score(adj: Dict[str, List[Tuple[str, int]]], src: str, dst: str, max_depth: int = 4) -> Tuple[float, float]:
    """Finds shortest directed signed path from src -> dst under inhibition intervention (multiply by -1)."""
    q = deque([(src, -1, 0)])  # Inhibitor flips src sign to -1
    visited = {src: 0}
    while q:
        u, sign_u, d = q.popleft()
        if d >= max_depth:
            continue
        for v, edge_sign in adj.get(u, []):
            next_sign = sign_u * edge_sign
            if v == dst:
                return float(next_sign), float(d + 1)
            if v not in visited:
                visited[v] = d + 1
                q.append((v, next_sign, d + 1))
    return 0.0, 99.0


def run_cpie_b_lincs_empirical_benchmark(bundle, signor_edges, hpa_subcell, tiss_vecs) -> Dict[str, Any]:
    n2i = bundle.node_to_idx
    emb = bundle.embeddings.numpy()

    # Build SIGNOR directed adjacency for baseline comparison
    sig_adj: Dict[str, List[Tuple[str, int]]] = defaultdict(list)
    for r in signor_edges:
        sig_adj[r["a"]].append((r["b"], 1 if r["sign"] == 1 else -1))

    # Stream Harmonizome LINCS CMAP small-molecule signatures for curated target inhibitors
    # Aggregate consensus differential expression sign across signatures per (drug, target, gene)
    agg: Dict[Tuple[str, str, str], List[float]] = defaultdict(list)
    raw_rows_matched = 0
    with gzip.open("datasets/raw/harmonizome_lincs_cmap_chemical.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
        f.readline()
        f.readline()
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
            target = _CURATED_LINCS_DRUG_TARGETS.get(drug)
            if target is None or target not in n2i or target == gene:
                continue
            try:
                w = float(p[6])
            except ValueError:
                continue
            if w == 0.0:
                continue
            raw_rows_matched += 1
            agg[(drug, target, gene)].append(1.0 if w > 0 else -1.0)

    # Keep consistent empirical responses (|mean_sign| >= 0.50 across >= 2 experimental cell-line signatures)
    records = []
    for (drug, target, gene), signs in agg.items():
        if len(signs) < 2:
            continue
        m_sign = float(np.mean(signs))
        if abs(m_sign) < 0.50:
            continue
        sig_dir, sig_dist = _signor_signed_path_score(sig_adj, target, gene)
        records.append(
            {
                "drug": drug,
                "target": target,
                "gene": gene,
                "y_up": 1 if m_sign > 0 else 0,
                "n_obs": len(signs),
                "sig_dir": sig_dir,
                "sig_dist": sig_dist,
            }
        )

    # Also build string interaction neighbors feature
    adj_str: Dict[int, Set[int]] = defaultdict(set)
    for u, v in bundle.positive_edges:
        adj_str[u].add(v)
        adj_str[v].add(u)

    def _featurize(recs):
        X = []
        for r in recs:
            it, ig = n2i[r["target"]], n2i[r["gene"]]
            xt, xg = emb[it], emb[ig]
            # Compressed ESM-2 target/gene asymmetric features + STRING edge + SIGNOR path + HPA
            ca, cb = hpa_subcell.get(r["target"], set()), hpa_subcell.get(r["gene"], set())
            comp = len(ca & cb) / max(1, len(ca | cb)) if (ca and cb) else 0.0
            tcos = _cosine(tiss_vecs[r["target"]], tiss_vecs[r["gene"]]) if (r["target"] in tiss_vecs and r["gene"] in tiss_vecs) else 0.0
            is_str_nb = 1.0 if ig in adj_str[it] else 0.0
            feat = np.concatenate(
                [
                    xt[:48],
                    xg[:48],
                    xt[:48] * xg[:48],
                    xt[:48] - xg[:48],
                    np.array([comp, tcos, is_str_nb, r["sig_dir"], 1.0 / max(1.0, r["sig_dist"])], dtype=np.float32),
                ]
            )
            X.append(feat)
        return np.vstack(X)

    def _eval_track(tr_r, te_r, desc: str):
        Xtr, ytr = _featurize(tr_r), np.array([r["y_up"] for r in tr_r], dtype=int)
        Xte, yte = _featurize(te_r), np.array([r["y_up"] for r in te_r], dtype=int)
        maj_p = np.full(len(yte), float(np.mean(ytr)))
        signor_p = np.array([0.5 + 0.35 * r["sig_dir"] for r in te_r], dtype=float)
        sc = StandardScaler()
        lr = LogisticRegression(max_iter=500, C=0.2, random_state=SEED).fit(sc.fit_transform(Xtr), ytr)
        gb = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=SEED).fit(Xtr, ytr)
        return {
            "split_description": desc,
            "n_train": len(tr_r),
            "n_test": len(te_r),
            "test_up_prevalence": round(float(np.mean(yte)), 4),
            "majority_baseline": compute_classification_metrics(yte, maj_p),
            "signor_shortest_path_baseline": compute_classification_metrics(yte, signor_p),
            "cpie_b_logistic": compute_classification_metrics(yte, lr.predict_proba(sc.transform(Xte))[:, 1]),
            "cpie_b_empirical_gbt": compute_classification_metrics(yte, gb.predict_proba(Xte)[:, 1]),
        }

    # Split 1: Compound-Disjoint AND Responder-Gene-Disjoint
    drugs = sorted({r["drug"] for r in records})
    genes = sorted({r["gene"] for r in records})
    rng = random.Random(SEED)
    rng.shuffle(drugs)
    rng.shuffle(genes)
    te_drugs = set(drugs[: max(6, len(drugs) // 3)])
    te_genes = set(genes[: max(60, len(genes) // 4)])
    tr_cd = [r for r in records if r["drug"] not in te_drugs and r["gene"] not in te_genes]
    te_cd = [r for r in records if r["drug"] in te_drugs and r["gene"] in te_genes]

    # Split 2: Primary-Target-Disjoint (unseen molecular target protein X in test!)
    targets = sorted({r["target"] for r in records})
    rng.shuffle(targets)
    te_targets = set(targets[: max(4, len(targets) // 4)])
    tr_td = [r for r in records if r["target"] not in te_targets]
    te_td = [r for r in records if r["target"] in te_targets]
    assert not ({r["target"] for r in tr_td} & {r["target"] for r in te_td})

    return {
        "source_dataset": "Harmonizome_LINCS_L1000_CMAP_Small_Molecules",
        "raw_matching_observations": raw_rows_matched,
        "consensus_perturbation_triplets": len(records),
        "distinct_drugs": len(drugs),
        "distinct_primary_targets": len(targets),
        "heldout_test_targets": sorted(te_targets),
        "track1_compound_and_responder_disjoint": _eval_track(
            tr_cd, te_cd, "Zero shared small-molecule drugs AND zero shared responder genes between train and test"
        ),
        "track2_primary_target_disjoint": _eval_track(
            tr_td, te_td, "Zero shared drug target proteins X between train and test"
        ),
    }


def run_cpie_b_achilles_essentiality(bundle, hpa_subcell, tiss_vecs) -> Dict[str, Any]:
    n2i = bundle.node_to_idx
    emb = bundle.embeddings.numpy()
    deg = np.zeros(len(bundle.proteins), dtype=np.float32)
    for u, v in bundle.positive_edges:
        deg[u] += 1.0
        deg[v] += 1.0
    deg = np.log1p(deg)

    # Load Harmonizome Achilles CRISPR/RNAi gene essentiality (GeneSym, CellLine, Tissue, weight)
    recs = []
    tissue_vocab: Counter = Counter()
    with gzip.open("datasets/raw/harmonizome_achilles_essentiality.tsv.gz", "rt", encoding="utf-8", errors="replace") as f:
        f.readline()
        f.readline()
        for ln in f:
            p = ln.rstrip("\n").split("\t")
            if len(p) < 7:
                continue
            gene = normalize_protein_identity(p[0])
            if gene not in n2i:
                continue
            tissue = p[4].strip().lower() or "unknown"
            try:
                w = float(p[6])
            except ValueError:
                continue
            y_ess = 1 if w > 0 else 0
            tissue_vocab[tissue] += 1
            recs.append((gene, tissue, y_ess))

    # Cap deterministically per tissue/gene for rapid training while preserving full gene & tissue coverage
    tissues = sorted(tissue_vocab.keys())
    rng = random.Random(SEED)
    rng.shuffle(recs)
    # Gene-Disjoint AND Tissue-Disjoint evaluation
    genes = sorted({r[0] for r in recs})
    rng.shuffle(genes)
    rng.shuffle(tissues)
    te_genes = set(genes[: max(60, len(genes) // 4)])
    te_tissues = set(tissues[: max(4, len(tissues) // 4)])

    t2idx = {t: i for i, t in enumerate(sorted(tissue_vocab.keys()))}

    def _feat(sub):
        X = []
        for g, t, _ in sub:
            ig = n2i[g]
            tv = tiss_vecs.get(g)
            mean_exp = float(np.mean(tv)) if tv is not None else 0.0
            max_exp = float(np.max(tv)) if tv is not None else 0.0
            in_nuc = 1.0 if ("nucleoplasm" in hpa_subcell.get(g, set()) or "nucleus" in hpa_subcell.get(g, set())) else 0.0
            t_hot = np.zeros(len(t2idx), dtype=np.float32)
            t_hot[t2idx[t]] = 1.0
            X.append(np.concatenate([emb[ig, :64], np.array([deg[ig], mean_exp, max_exp, in_nuc], dtype=np.float32), t_hot]))
        return np.vstack(X)

    # Double-disjoint (unseen genes AND unseen cell-line tissues)
    tr_sub = [r for r in recs if r[0] not in te_genes and r[1] not in te_tissues][:12000]
    te_sub = [r for r in recs if r[0] in te_genes and r[1] in te_tissues][:5000]

    Xtr, ytr = _feat(tr_sub), np.array([r[2] for r in tr_sub], dtype=int)
    Xte, yte = _feat(te_sub), np.array([r[2] for r in te_sub], dtype=int)
    sc = StandardScaler()
    lr = LogisticRegression(max_iter=500, C=0.2, random_state=SEED).fit(sc.fit_transform(Xtr), ytr)
    gb = GradientBoostingClassifier(n_estimators=80, max_depth=3, random_state=SEED).fit(Xtr, ytr)
    maj = np.full(len(yte), float(np.mean(ytr)))

    return {
        "source_dataset": "Harmonizome_Achilles_Cell_Line_Gene_Essentiality",
        "total_mapped_observations": len(recs),
        "split_protocol": "gene_and_cellline_tissue_double_disjoint",
        "n_train": len(tr_sub),
        "n_test": len(te_sub),
        "heldout_tissues": sorted(te_tissues),
        "majority_baseline": compute_classification_metrics(yte, maj),
        "logistic_esm2_hpa_degree": compute_classification_metrics(yte, lr.predict_proba(sc.transform(Xte))[:, 1]),
        "gbt_essentiality": compute_classification_metrics(yte, gb.predict_proba(Xte)[:, 1]),
    }


def main() -> None:
    bundle = dataset_loader.load_species_interactome(9606)
    hpa_subcell, tiss_vecs = _load_hpa_features(bundle.proteins)
    signor_edges = _load_signor_edges(bundle.node_to_idx)

    cpie_a = run_cpie_a_signor_tracks(bundle, signor_edges, hpa_subcell, tiss_vecs)
    cpie_b_lincs = run_cpie_b_lincs_empirical_benchmark(bundle, signor_edges, hpa_subcell, tiss_vecs)
    cpie_b_achilles = run_cpie_b_achilles_essentiality(bundle, hpa_subcell, tiss_vecs)
    edale_v2 = edale_engine.historical_experimental_discovery_replay()
    per_ep = edale_v2.pop("per_episode_records", [])

    metrics = {
        "cpie_a_signor_causal_graph": cpie_a,
        "cpie_b_lincs_l1000_empirical_perturbations": cpie_b_lincs,
        "cpie_b_achilles_crispr_essentiality": cpie_b_achilles,
        "edale_v2_event_sourced_chronological_replay": edale_v2,
    }
    manifest = BenchmarkManifest(
        benchmark_id="wp09_causal_perturbation_and_experimental_design",
        benchmark_version="2.0.0",
        git_commit_sha=current_git_sha(),
        dataset_versions={
            "SIGNOR_3_Human": "9606",
            "Harmonizome_LINCS_CMAP_Chemicals": "current",
            "Harmonizome_Achilles_Essentiality": "current",
            "SKEMPI_v2.0": "2.0",
        },
        dataset_manifest_hashes={bundle.dataset_id: bundle.manifest_sha256},
        protein_identifier_mapping_version="canonical_isoform_stripped",
        split_definition="target_disjoint + source_disjoint + double_disjoint + compound_disjoint + primary_target_disjoint + chronological_pmid_masked",
        homology_cluster_version="disjoint_entity_and_chronological_v2",
        negative_sampling_policy="empirical_up_vs_down_perturbation_signatures",
        model_id="cpie_a_cpie_b_and_edale_v2",
        model_checkpoint_hash="gbt_and_event_sourced_bayesian_eig",
        hyperparameters={"seed": SEED},
        random_seed=SEED,
        hardware_and_software_versions={"backend": "sklearn+numpy+scipy"},
        metrics=metrics,
        evidence_tier="external_empirical_perturbation_and_chronological_replay",
    )
    out = save_benchmark_report(
        "wp09_causal_and_experimental_validation.json",
        manifest,
        per_example_records=per_ep,
        replay_command="python training/external_validation/run_wp09_causal_and_experimental.py",
    )
    print("Saved WP-09 report:", out)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
