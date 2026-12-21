"""
WP-17: Evolutionary & Cross-Species Intelligence Audit.

Performs:
  1. Real WSL2 MMseqs2 (`easy-search -s 7.5`) homology search from Human (9606)
     frozen training proteins to Mouse (10090) and Yeast (4932) proteins, recording
     exact per-protein max sequence identity, alignment coverage, E-value, and bitscore.
  2. Cross-species UniProt family / orthogroup overlap audit.
  3. Strict Orthogroup- & Homology-Disjoint Cross-Species Test Sets (removing any
     protein with >= 30% sequence identity or shared UniProt family/ortholog symbol with
     Human training proteins) + sequence-identity stratified evaluation bins.
  4. Quantitative comparison of PIM-1 v1, PIM-1 v2, UnifiedBIFM v3 (sequence-only path),
     and Evolutionary Conservation-Augmented scoring across all bins.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from typing import Any, Dict, List, Set, Tuple

import numpy as np
import torch

sys.path.insert(0, os.path.abspath("."))

from ai.protein_interaction.pim1_models import CrossAttentionPairNet, SiamesePairESM2
from ai.protein_intelligence.representation import pie_v2
from benchmarks.core.bootstrap import bootstrap_binary_ci
from benchmarks.core.calibration import apply_temperature_scaling
from benchmarks.core.dataset_loader import dataset_loader
from benchmarks.core.frozen_splits import (
    build_or_load_frozen_cross_species_eval,
    build_or_load_frozen_human_split,
)
from benchmarks.core.metrics import compute_classification_metrics
from benchmarks.core.split_policy import _sanitize_protein_seq
from training.bifm.train_unified_bifm import UnifiedBIFMv2Net
from training.ppi.train_pim1_v2 import PIM1BilinearSwiGLUNet, _build_sequence_features


def _to_wsl_path(p: str) -> str:
    drive, rest = os.path.splitdrive(os.path.abspath(p))
    return f"/mnt/{drive[0].lower()}{rest.replace(os.sep, '/')}"


def run_mmseqs_cross_species_search(
    human_train_proteins: List[str],
    human_sequences: Dict[str, str],
    target_proteins: List[str],
    target_sequences: Dict[str, str],
) -> Dict[str, Any]:
    """
    Runs MMseqs2 `easy-search` (sensitivity 7.5) finding maximum sequence identity &
    alignment coverage of every target species protein against the Human training partition.
    """
    wsl_bin = shutil.which("wsl")
    mm_bin = "/root/.local/bin/mmseqs"
    best_hits: Dict[str, Dict[str, float]] = {}
    tool_used = "unavailable"
    tool_ver = "unknown"

    if wsl_bin:
        ver_p = subprocess.run([wsl_bin, "-e", mm_bin, "version"], capture_output=True, text=True, check=False)
        if ver_p.returncode == 0 and ver_p.stdout.strip():
            tool_used = "mmseqs2_easy_search"
            tool_ver = ver_p.stdout.strip().splitlines()[-1].strip()
            with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp:
                q_fa = os.path.join(tmp, "query_target_species.fa")
                t_fa = os.path.join(tmp, "db_human_train.fa")
                out_tsv = os.path.join(tmp, "hits.tsv")
                with open(q_fa, "w", encoding="utf-8", newline="\n") as qf:
                    for p in target_proteins:
                        s = _sanitize_protein_seq(target_sequences.get(p, ""))
                        if s:
                            qf.write(f">{p}\n{s}\n")
                with open(t_fa, "w", encoding="utf-8", newline="\n") as tf:
                    for p in human_train_proteins:
                        s = _sanitize_protein_seq(human_sequences.get(p, ""))
                        if s:
                            tf.write(f">{p}\n{s}\n")
                wsl_tmp = f"/tmp/protea_wp17_mm_{os.getpid()}"
                cmd = [
                    wsl_bin,
                    "-e",
                    mm_bin,
                    "easy-search",
                    _to_wsl_path(q_fa),
                    _to_wsl_path(t_fa),
                    _to_wsl_path(out_tsv),
                    wsl_tmp,
                    "--format-output",
                    "query,target,fident,qcov,tcov,evalue,bits",
                    "-s",
                    "7.5",
                    "-c",
                    "0.30",
                    "--cov-mode",
                    "0",
                    "-e",
                    "1e-3",
                    "--max-seqs",
                    "20",
                    "--remove-tmp-files",
                    "1",
                ]
                proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
                subprocess.run([wsl_bin, "-e", "rm", "-rf", wsl_tmp], capture_output=True, check=False)
                if proc.returncode == 0 and os.path.exists(out_tsv):
                    with open(out_tsv, "r", encoding="utf-8") as rf:
                        for line in rf:
                            parts = line.strip().split("\t")
                            if len(parts) < 7:
                                continue
                            q, _t, fident_s, qcov_s, tcov_s, eval_s, bits_s = parts[:7]
                            fident_pct = float(fident_s) * 100.0
                            qcov_val = float(qcov_s)
                            tcov_val = float(tcov_s)
                            evalue_val = float(eval_s)
                            bits_val = float(bits_s)
                            prev = best_hits.get(q)
                            if prev is None or fident_pct > prev["max_seq_id_pct"]:
                                best_hits[q] = {
                                    "max_seq_id_pct": round(fident_pct, 2),
                                    "qcov": round(qcov_val, 4),
                                    "tcov": round(tcov_val, 4),
                                    "evalue": evalue_val,
                                    "bitscore": round(bits_val, 2),
                                }

    return {
        "tool": tool_used,
        "version": tool_ver,
        "best_hits": best_hits,
    }


def _safe_auc(y: List[int], probs: np.ndarray) -> Dict[str, Any]:
    if len(y) < 10 or len(set(y)) < 2:
        return {"n": len(y), "n_pos": int(sum(y)), "n_neg": int(len(y) - sum(y)), "insufficient_class_balance": True}
    return {"n": len(y), "n_pos": int(sum(y)), "n_neg": int(len(y) - sum(y)), **compute_classification_metrics(y, probs)}


def main() -> None:
    t0 = time.time()
    frozen_h = build_or_load_frozen_human_split(seed=42)
    cs_frozen = build_or_load_frozen_cross_species_eval(sample_pos=3000, seed=42)
    h_bundle = dataset_loader.load_species_interactome(9606)
    family_map = dataset_loader.load_uniprot_family_map()

    tr_node_list = frozen_h["train_nodes"]
    human_train_proteins = [h_bundle.proteins[i] for i in tr_node_list]
    human_train_upper = {p.upper() for p in human_train_proteins}
    human_train_families: Set[str] = set()
    for p in human_train_proteins:
        human_train_families |= set(family_map.get(p, []))

    # Load models for fair comparison
    pim1_v1_ckpt = torch.load("models/checkpoints/pim1_siamese_esm2_v1.pt", map_location="cpu", weights_only=True)
    m_v1 = SiamesePairESM2(in_dim=int(pim1_v1_ckpt.get("in_dim", 640)), proj_dim=int(pim1_v1_ckpt.get("proj_dim", 128)))
    m_v1.load_state_dict(pim1_v1_ckpt["model_state_dict"])
    m_v1.eval()
    t_v1 = float(pim1_v1_ckpt.get("temperature", 1.0))

    has_v2 = os.path.exists("models/checkpoints/pim1_v2_ensemble.pt")
    m_swi, t_swi = None, 1.0
    if has_v2:
        v2_ckpt = torch.load("models/checkpoints/pim1_v2_ensemble.pt", map_location="cpu", weights_only=True)
        m_swi = PIM1BilinearSwiGLUNet(in_dim=int(v2_ckpt.get("in_dim", 670)), proj_dim=int(v2_ckpt.get("proj_dim", 192)))
        m_swi.load_state_dict(v2_ckpt["swiglu_state_dict"])
        m_swi.eval()
        t_swi = float(v2_ckpt.get("swiglu_temperature", 1.0))

    bifm_ckpt = torch.load("models/checkpoints/unified_bifm_v3.pt", map_location="cpu", weights_only=True)
    m_bifm = UnifiedBIFMv2Net(
        seq_dim=int(bifm_ckpt.get("seq_dim", 664)),
        net_dim=int(bifm_ckpt.get("net_dim", 64)),
        dom_dim=int(bifm_ckpt.get("dom_dim", 80)),
        ctx_dim=int(bifm_ckpt.get("ctx_dim", 64)),
    )
    m_bifm.load_state_dict(bifm_ckpt["model_state_dict"])
    m_bifm.eval()
    t_bifm = float(bifm_ckpt.get("temperature", 1.0))

    species_reports: Dict[str, Any] = {}
    for taxid, sp_name in [(10090, "mouse_10090"), (4932, "yeast_4932")]:
        sp_b = dataset_loader.load_species_interactome(taxid)
        mm_audit = run_mmseqs_cross_species_search(
            human_train_proteins, h_bundle.sequences, sp_b.proteins, sp_b.sequences
        )
        hits = mm_audit["best_hits"]

        # Sequence identity distribution & orthogroup overlap audit
        id_vals = [hits[p]["max_seq_id_pct"] if p in hits else 0.0 for p in sp_b.proteins]
        homolog_ge30 = {p for p in sp_b.proteins if hits.get(p, {}).get("max_seq_id_pct", 0.0) >= 30.0}
        same_symbol = {p for p in sp_b.proteins if p.upper() in human_train_upper}
        shared_fam = {p for p in sp_b.proteins if (set(family_map.get(p, [])) & human_train_families)}
        excluded_homologs = homolog_ge30 | same_symbol | shared_fam

        sp_rec = cs_frozen["species"][sp_name]
        pos_e = [tuple(e) for e in sp_rec["positive_edges"]]
        neg_e = [tuple(e) for e in sp_rec["negative_edges"]]
        all_pairs = pos_e + neg_e
        all_y = [1] * len(pos_e) + [0] * len(neg_e)

        sp_seq_t, sp_bio, _ = _build_sequence_features(sp_b.proteins, sp_b.sequences, sp_b.embeddings)
        sp_seq_664 = torch.cat([sp_b.embeddings.float(), torch.tensor(sp_bio)], dim=-1)
        u_idx = torch.tensor([a for a, _ in all_pairs], dtype=torch.long)
        v_idx = torch.tensor([b for _, b in all_pairs], dtype=torch.long)

        with torch.no_grad():
            prob_v1 = apply_temperature_scaling(m_v1(sp_b.embeddings[u_idx], sp_b.embeddings[v_idx]).numpy(), t_v1)
            zeros_net = torch.zeros((len(sp_b.proteins), int(bifm_ckpt.get("net_dim", 64))))
            zeros_dom = torch.zeros((len(sp_b.proteins), int(bifm_ckpt.get("dom_dim", 80))))
            zeros_ctx = torch.zeros((len(sp_b.proteins), int(bifm_ckpt.get("ctx_dim", 64))))
            log_bifm = m_bifm.predict_pair_logits(
                sp_seq_664[u_idx], zeros_net[u_idx], zeros_dom[u_idx], zeros_ctx[u_idx],
                sp_seq_664[v_idx], zeros_net[v_idx], zeros_dom[v_idx], zeros_ctx[v_idx],
                drop_net=True, drop_dom=True, drop_ctx=True,
            ).numpy()
            prob_bifm = apply_temperature_scaling(log_bifm, t_bifm)
            prob_swi = (
                apply_temperature_scaling(m_swi(sp_seq_t[u_idx], sp_seq_t[v_idx]).numpy(), t_swi)
                if m_swi is not None
                else None
            )

        # Pair conservation feature: min conservation identity to human train * cosine compatibility blend
        esm_norm = sp_b.embeddings.numpy()
        esm_norm = esm_norm / (np.linalg.norm(esm_norm, axis=1, keepdims=True) + 1e-8)
        pair_cos = 0.5 * (np.sum(esm_norm[u_idx.numpy()] * esm_norm[v_idx.numpy()], axis=1) + 1.0)
        pair_cons = np.array(
            [0.5 * (id_vals[a] / 100.0 + id_vals[b] / 100.0) for a, b in all_pairs],
            dtype=np.float64,
        )
        base_seq = prob_swi if prob_swi is not None else prob_v1
        prob_evo_blend = np.clip(0.85 * base_seq + 0.15 * (0.6 * pair_cos + 0.4 * pair_cons), 1e-4, 1.0 - 1e-4)

        # Build masks for Strict Orthogroup-Disjoint and Stratified Identity Bins
        ortho_disjoint_mask = [
            i for i, (a, b) in enumerate(all_pairs)
            if sp_b.proteins[a] not in excluded_homologs and sp_b.proteins[b] not in excluded_homologs
        ]
        low_id_mask = [
            i for i, (a, b) in enumerate(all_pairs)
            if max(id_vals[a], id_vals[b]) < 30.0
        ]
        mid_id_mask = [
            i for i, (a, b) in enumerate(all_pairs)
            if 30.0 <= max(id_vals[a], id_vals[b]) < 70.0
        ]
        high_id_mask = [
            i for i, (a, b) in enumerate(all_pairs)
            if max(id_vals[a], id_vals[b]) >= 70.0
        ]

        def _eval_mask(mask: List[int]) -> Dict[str, Any]:
            if not mask:
                return {"n": 0}
            ym = [all_y[i] for i in mask]
            res = {
                "pim1_v1_siamese": _safe_auc(ym, prob_v1[mask]),
                "unified_bifm_v3_seq_only": _safe_auc(ym, prob_bifm[mask]),
                "evo_conservation_blend": _safe_auc(ym, prob_evo_blend[mask]),
            }
            if prob_swi is not None:
                res["pim1_v2_bilinear_swiglu"] = _safe_auc(ym, prob_swi[mask])
            return res

        full_eval = {
            "pim1_v1_siamese": {
                **compute_classification_metrics(all_y, prob_v1),
                "ci_95": bootstrap_binary_ci(all_y, prob_v1, n_resamples=250, seed=42),
            },
            "unified_bifm_v3_seq_only": {
                **compute_classification_metrics(all_y, prob_bifm),
                "ci_95": bootstrap_binary_ci(all_y, prob_bifm, n_resamples=250, seed=42),
            },
            "evo_conservation_blend": compute_classification_metrics(all_y, prob_evo_blend),
        }
        if prob_swi is not None:
            full_eval["pim1_v2_bilinear_swiglu"] = {
                **compute_classification_metrics(all_y, prob_swi),
                "ci_95": bootstrap_binary_ci(all_y, prob_swi, n_resamples=250, seed=42),
            }

        species_reports[sp_name] = {
            "eval_sha256": cs_frozen["eval_sha256"],
            "mmseqs2_tool": mm_audit["tool"],
            "mmseqs2_version": mm_audit["version"],
            "total_species_proteins": len(sp_b.proteins),
            "homology_overlap_with_human_train": {
                "proteins_ge_30pct_seq_id": len(homolog_ge30),
                "proteins_sharing_symbol": len(same_symbol),
                "proteins_sharing_uniprot_family": len(shared_fam),
                "total_excluded_non_disjoint_proteins": len(excluded_homologs),
                "strict_remote_disjoint_proteins": len(sp_b.proteins) - len(excluded_homologs),
                "mean_max_seq_id_pct": round(float(np.mean(id_vals)), 2),
                "median_max_seq_id_pct": round(float(np.median(id_vals)), 2),
            },
            "full_frozen_sequence_only_transfer": full_eval,
            "strict_orthogroup_and_homology_disjoint_subset": _eval_mask(ortho_disjoint_mask),
            "identity_stratified_subsets": {
                "both_lt_30pct_seq_id": _eval_mask(low_id_mask),
                "max_30_to_70pct_seq_id": _eval_mask(mid_id_mask),
                "max_ge_70pct_seq_id": _eval_mask(high_id_mask),
            },
        }
        print(
            f"[WP-17] {sp_name}: mean_id={species_reports[sp_name]['homology_overlap_with_human_train']['mean_max_seq_id_pct']}%, "
            f"strict_remote_pairs={len(ortho_disjoint_mask)}",
            flush=True,
        )

    report = {
        "wp": "WP-17",
        "title": "Evolutionary & Cross-Species MMseqs2 Homology, Orthogroup-Disjoint & Stratified Audit",
        "frozen_human_split_sha256": frozen_h["split_sha256"],
        "frozen_cross_species_sha256": cs_frozen["eval_sha256"],
        "species": species_reports,
        "elapsed_seconds": round(time.time() - t0, 2),
    }
    os.makedirs("benchmarks/reports", exist_ok=True)
    out_path = "benchmarks/reports/wp17_cross_species_orthology_audit.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    print(f"Saved WP-17 report -> {out_path} in {report['elapsed_seconds']}s", flush=True)


if __name__ == "__main__":
    main()
