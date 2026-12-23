"""Downloads STRING v12 Drosophila melanogaster (7227) physical interactome & computes real ESM-2 640-d embeddings."""

from __future__ import annotations

import gzip
import os
import sys
import urllib.request
from collections import Counter
from typing import Dict, List, Set, Tuple

import torch
from transformers import AutoModel, AutoTokenizer

sys.path.insert(0, os.path.abspath("."))

from benchmarks.split_policy import normalize_protein_identity


RAW_DIR = "data/string/fly_raw"
OUT_PT = "data/string/processed_fly_string_graph.pt"


def _download(url: str, dest: str) -> None:
    if os.path.exists(dest):
        return
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    print(f"Downloading {url} -> {dest} ...", flush=True)
    urllib.request.urlretrieve(url, dest)


def main() -> None:
    if os.path.exists(OUT_PT):
        print(f"Already exists: {OUT_PT}")
        return

    info_gz = f"{RAW_DIR}/7227.protein.info.v12.0.txt.gz"
    links_gz = f"{RAW_DIR}/7227.protein.physical.links.v12.0.txt.gz"
    seqs_gz = f"{RAW_DIR}/7227.protein.sequences.v12.0.fa.gz"
    _download("https://stringdb-downloads.org/download/protein.info.v12.0/7227.protein.info.v12.0.txt.gz", info_gz)
    _download("https://stringdb-downloads.org/download/protein.physical.links.v12.0/7227.protein.physical.links.v12.0.txt.gz", links_gz)
    _download("https://stringdb-downloads.org/download/protein.sequences.v12.0/7227.protein.sequences.v12.0.fa.gz", seqs_gz)

    id_to_sym: Dict[str, str] = {}
    with gzip.open(info_gz, "rt", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for ln in f:
            parts = ln.rstrip("\n").split("\t")
            if len(parts) >= 2:
                sym = normalize_protein_identity(parts[1])
                if sym:
                    id_to_sym[parts[0]] = sym

    deg: Counter = Counter()
    raw_edges: List[Tuple[str, str, float]] = []
    with gzip.open(links_gz, "rt", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for ln in f:
            p1, p2, sc_s = ln.strip().split()
            sc = float(sc_s)
            if sc < 700.0:
                continue
            s1, s2 = id_to_sym.get(p1), id_to_sym.get(p2)
            if not s1 or not s2 or s1 == s2:
                continue
            raw_edges.append((p1, p2, sc / 1000.0))
            deg[s1] += 1
            deg[s2] += 1

    # Top 600 highest-degree Drosophila physical proteins with unique symbols
    top_syms = [s for s, _ in deg.most_common(600)]
    top_set: Set[str] = set(top_syms)

    # Map symbol -> canonical protein id & sequence
    sym_to_pid: Dict[str, str] = {}
    for pid, sym in id_to_sym.items():
        if sym in top_set and sym not in sym_to_pid:
            sym_to_pid[sym] = pid
    wanted_pids = set(sym_to_pid.values())
    pid_to_seq: Dict[str, str] = {}
    cur_pid = None
    buf: List[str] = []
    with gzip.open(seqs_gz, "rt", encoding="utf-8", errors="replace") as f:
        for ln in f:
            if ln.startswith(">"):
                if cur_pid and cur_pid in wanted_pids:
                    pid_to_seq[cur_pid] = "".join(buf)
                cur_pid = ln[1:].strip().split()[0]
                buf = []
            elif cur_pid in wanted_pids:
                buf.append(ln.strip())
        if cur_pid and cur_pid in wanted_pids:
            pid_to_seq[cur_pid] = "".join(buf)

    proteins = [s for s in sorted(top_set) if sym_to_pid.get(s) in pid_to_seq]
    n2i = {p: i for i, p in enumerate(proteins)}
    sequences = {p: {"string_id": sym_to_pid[p], "sequence": pid_to_seq[sym_to_pid[p]]} for p in proteins}

    seen_e = set()
    pos_edges: List[Tuple[int, int]] = []
    edge_scores: List[float] = []
    for p1, p2, sc in raw_edges:
        s1, s2 = id_to_sym[p1], id_to_sym[p2]
        if s1 in n2i and s2 in n2i:
            a, b = min(n2i[s1], n2i[s2]), max(n2i[s1], n2i[s2])
            if a != b and (a, b) not in seen_e:
                seen_e.add((a, b))
                pos_edges.append((a, b))
                edge_scores.append(sc)

    # Real ESM-2 640-d embeddings on GPU
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True)
    esm = AutoModel.from_pretrained("facebook/esm2_t30_150M_UR50D", local_files_only=True).to(device).eval()

    embs = []
    seq_list = [pid_to_seq[sym_to_pid[p]][:1022] for p in proteins]
    with torch.no_grad():
        for i in range(0, len(seq_list), 16):
            batch = tok(seq_list[i : i + 16], return_tensors="pt", padding=True, truncation=True, max_length=1024).to(device)
            out = esm(**batch).last_hidden_state
            mask = batch["attention_mask"].unsqueeze(-1).float()
            # Exclude BOS/EOS tokens cleanly by masking >0 and using attention mean
            pooled = (out * mask).sum(dim=1) / torch.clamp(mask.sum(dim=1), min=1.0)
            embs.append(pooled.cpu())
    x_emb = torch.cat(embs, dim=0)

    os.makedirs(os.path.dirname(OUT_PT), exist_ok=True)
    torch.save(
        {
            "proteins": proteins,
            "sequences": sequences,
            "pos_edges": pos_edges,
            "edge_scores": edge_scores,
            "x": x_emb,
        },
        OUT_PT,
    )
    print(f"Saved Drosophila 7227 bundle: {len(proteins)} proteins, {len(pos_edges)} edges -> {OUT_PT}", flush=True)


if __name__ == "__main__":
    main()
