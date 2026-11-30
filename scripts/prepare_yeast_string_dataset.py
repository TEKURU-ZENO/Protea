# scripts/prepare_yeast_string_dataset.py
"""
Yeast (Saccharomyces cerevisiae - 4932) STRING v12 Subgraph Preparation & ESM-2 Embedding Extraction
Extracts a 1,000-protein Yeast interactome subgraph from official STRING v12 physical links
and computes 640-dimensional ESM-2 (150M) protein sequence embeddings on GPU.
"""
import os
import sys
sys.path.insert(0, os.path.abspath("."))

import gzip
import json
import time
from collections import Counter
import torch
from ai.protein_foundation.model_manager import model_manager


def load_yeast_metadata_and_sequences():
    print("Loading Yeast (S. cerevisiae - 4932) STRING v12 metadata and sequences...")
    id_to_name = {}
    name_to_id = {}
    with gzip.open("data/string/yeast_raw/4932.protein.info.v12.0.txt.gz", "rt", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            parts = line.strip().split("\t")
            if len(parts) >= 2:
                pid = parts[0]
                name = parts[1]
                id_to_name[pid] = name
                if name not in name_to_id:
                    name_to_id[name] = pid

    sequences_by_id = {}
    with gzip.open("data/string/yeast_raw/4932.protein.sequences.v12.0.fa.gz", "rt", encoding="utf-8") as f:
        curr_id = None
        chunks = []
        for line in f:
            line = line.strip()
            if line.startswith(">"):
                if curr_id and chunks:
                    sequences_by_id[curr_id] = "".join(chunks)
                curr_id = line[1:].split()[0]
                chunks = []
            else:
                chunks.append(line)
        if curr_id and chunks:
            sequences_by_id[curr_id] = "".join(chunks)

    print(f"Loaded {len(id_to_name)} Yeast protein mappings and {len(sequences_by_id)} sequences.")
    return id_to_name, name_to_id, sequences_by_id


def select_yeast_subgraph(target_nodes=1000, min_score=700):
    id_to_name, name_to_id, sequences_by_id = load_yeast_metadata_and_sequences()

    print(f"Reading Yeast physical links (min score {min_score})...")
    edges_raw = []
    degrees = Counter()
    with gzip.open("data/string/yeast_raw/4932.protein.physical.links.v12.0.txt.gz", "rt", encoding="utf-8") as f:
        _ = f.readline()
        for line in f:
            p1, p2, score = line.strip().split()
            score = int(score)
            if score >= min_score and p1 < p2:
                name1 = id_to_name.get(p1)
                name2 = id_to_name.get(p2)
                if name1 and name2 and p1 in sequences_by_id and p2 in sequences_by_id:
                    degrees[name1] += 1
                    degrees[name2] += 1
                    edges_raw.append((name1, name2, score))

    print(f"Total candidate Yeast physical edges: {len(edges_raw)}")
    top_proteins = [p for p, _ in degrees.most_common(target_nodes)]
    selected_list = sorted(top_proteins)
    selected_set = set(selected_list)
    print(f"Selected top {len(selected_list)} Yeast proteins.")

    subgraph_edges = []
    for u, v, s in edges_raw:
        if u in selected_set and v in selected_set:
            subgraph_edges.append((u, v, s))

    print(
        f"Induced Yeast subgraph has {len(subgraph_edges)} unique physical edges "
        f"(avg degree: {2 * len(subgraph_edges) / len(selected_list):.1f})."
    )

    protein_sequences = {}
    for p in selected_list:
        pid = name_to_id.get(p)
        seq = sequences_by_id.get(pid, "")
        protein_sequences[p] = {
            "string_id": pid,
            "sequence": seq
        }

    return selected_list, subgraph_edges, protein_sequences


def compute_yeast_esm2_embeddings(proteins, protein_sequences, batch_size=16):
    emb_file = "data/string/yeast_esm2_embeddings.pt"
    existing_embs = {}
    if os.path.exists(emb_file):
        existing_embs = torch.load(emb_file, map_location="cpu")
        print(f"Loaded {len(existing_embs)} existing Yeast ESM-2 embeddings.")

    missing = [p for p in proteins if p not in existing_embs]
    print(f"Missing Yeast embeddings to compute: {len(missing)} (cached: {len(proteins) - len(missing)})")

    if missing:
        print("Initializing ESM-2 model (facebook/esm2_t30_150M_UR50D) on GPU/Device...")
        model, tokenizer = model_manager.get_model_and_tokenizer("esm2")
        device = model_manager.device
        model.eval()

        t0 = time.time()
        for idx in range(0, len(missing), batch_size):
            batch_proteins = missing[idx:idx + batch_size]
            batch_seqs = [protein_sequences[p]["sequence"][:1022] for p in batch_proteins]

            inputs = tokenizer(batch_seqs, return_tensors="pt", padding=True, truncation=True, max_length=1024)
            inputs = {k: v.to(device) for k, v in inputs.items()}

            with torch.no_grad():
                outputs = model(**inputs)
                attention_mask = inputs["attention_mask"].unsqueeze(-1)
                hidden = outputs.last_hidden_state
                masked_hidden = hidden * attention_mask
                sum_hidden = masked_hidden.sum(dim=1)
                counts = attention_mask.sum(dim=1).clamp(min=1)
                pooled = sum_hidden / counts
                pooled_cpu = pooled.cpu()

            for i, p in enumerate(batch_proteins):
                existing_embs[p] = pooled_cpu[i].to(torch.float32)

            if (idx // batch_size) % 15 == 0 or idx + batch_size >= len(missing):
                elapsed = time.time() - t0
                pct = min(100.0, 100.0 * (idx + len(batch_proteins)) / len(missing))
                print(f"  [{idx + len(batch_proteins)}/{len(missing)}] {pct:.1f}% done in {elapsed:.1f}s")

        print("Saving complete Yeast ESM-2 embeddings cache...")
        torch.save(existing_embs, emb_file)
        print(f"Saved {len(existing_embs)} embeddings to {emb_file}.")

    return existing_embs


def main():
    os.makedirs("data/string", exist_ok=True)
    proteins, edges, sequences = select_yeast_subgraph(target_nodes=1000, min_score=700)

    with open("data/string/yeast_protein_sequences.json", "w", encoding="utf-8") as f:
        json.dump(sequences, f, indent=2)

    embeddings = compute_yeast_esm2_embeddings(proteins, sequences, batch_size=16)

    node_to_idx = {p: i for i, p in enumerate(proteins)}
    idx_to_node = {i: p for i, p in enumerate(proteins)}

    feat_dim = len(next(iter(embeddings.values())))
    X = torch.zeros((len(proteins), feat_dim), dtype=torch.float32)
    for p, idx in node_to_idx.items():
        X[idx] = embeddings[p]

    pos_edges = []
    edge_scores = {}
    for u, v, s in edges:
        i, j = node_to_idx[u], node_to_idx[v]
        pair = (min(i, j), max(i, j))
        pos_edges.append(pair)
        edge_scores[pair] = s

    pos_edges = sorted(list(set(pos_edges)))
    print("\n--- Yeast (Saccharomyces cerevisiae) STRING Subgraph Summary ---")
    print("  Organism: Saccharomyces cerevisiae (Taxonomy ID: 4932)")
    print(f"  Nodes: {len(proteins)}")
    print(f"  Feature Matrix (ESM-2 150M) Shape: {X.shape}")
    print(f"  Unique High-Confidence Physical Edges: {len(pos_edges)}")
    print(f"  Mean Degree: {2.0 * len(pos_edges) / len(proteins):.2f}")

    processed_data = {
        "organism": "Saccharomyces cerevisiae",
        "taxonomy_id": 4932,
        "x": X,
        "pos_edges": pos_edges,
        "proteins": proteins,
        "node_to_idx": node_to_idx,
        "idx_to_node": idx_to_node,
        "edge_scores": edge_scores,
        "sequences": sequences
    }
    torch.save(processed_data, "data/string/processed_yeast_string_graph.pt")
    print("Successfully saved processed Yeast graph to data/string/processed_yeast_string_graph.pt!")


if __name__ == "__main__":
    main()
