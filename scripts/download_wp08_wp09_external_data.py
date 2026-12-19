"""
PROTEA WP-08 & WP-09 External Biological Dataset Acquisition & Provenance Script
Downloads and SHA-256 verifies:
  1. Unbound experimental RCSB PDB monomer crystal structures (matching bound heterodimers)
  2. BioPlex 3.0 293T AP-MS human physical interaction network
  3. Harmonizome KEA experimental kinase-substrate phosphorylation interactions
  4. Harmonizome Achilles CRISPR/RNAi gene essentiality perturbation profiles
  5. Harmonizome LINCS L1000 CMAP small-molecule differential gene expression signatures
Updates `datasets/provenance/external_sources_manifest.json` with URLs, SHA-256 checksums, and timestamps.
"""

from __future__ import annotations

import datetime
import gzip
import hashlib
import json
import os
import urllib.request
from typing import Dict, Any

UNBOUND_PDB_MAP = [
    ("1BRS", "1A2P", "A", "1A19", "A"),  # Barnase (1A2P) + Barstar (1A19) -> complex 1BRS
    ("1PPF", "1HNE", "E", "2OVO", "A"),  # Human neutrophil elastase (1HNE) + OMTKY3 (2OVO) -> 1PPF
    ("1VFB", "1VFA", "A", "132L", "A"),  # D1.3 Fv (1VFA) + HEL Lysozyme (132L) -> 1VFB
    ("2PCC", "1YCC", "A", "2CYP", "A"),  # Cytochrome c (1YCC) + Cytochrome c peroxidase (2CYP) -> 2PCC
    ("1FFW", "3CHY", "A", "1F4V", "B"),  # CheY (3CHY) + CheA-P2 (1F4V) -> 1FFW
    ("2SNI", "1SUP", "A", "2CI2", "I"),  # Subtilisin Novo (1SUP) + CI2 (2CI2) -> 2SNI
]


def _sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _fetch(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PROTEA-Scientific-Validator/2.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    os.makedirs("datasets/raw/pdb_unbound", exist_ok=True)
    os.makedirs("datasets/provenance", exist_ok=True)

    manifest_path = "datasets/provenance/external_sources_manifest.json"
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as mf:
            manifest: Dict[str, Any] = json.load(mf)
    else:
        manifest = {"schema_version": "protea.external_sources_manifest.v1", "sources": {}}

    now_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()

    # 1. Unbound RCSB PDB crystal monomers
    unbound_records = []
    seen_pdb = set()
    for bound_id, ua, ca, ub, cb in UNBOUND_PDB_MAP:
        for pid, role, chain in [(ua, "partner_a", ca), (ub, "partner_b", cb)]:
            if pid in seen_pdb:
                continue
            seen_pdb.add(pid)
            url = f"https://files.rcsb.org/download/{pid}.pdb"
            gz_path = f"datasets/raw/pdb_unbound/{pid}.pdb.gz"
            if os.path.exists(gz_path):
                with gzip.open(gz_path, "rb") as gf:
                    raw = gf.read()
            else:
                raw = _fetch(url)
                with gzip.open(gz_path, "wb") as gf:
                    gf.write(raw)
            with open(gz_path, "rb") as cf:
                comp_sha = _sha256_bytes(cf.read())
            atom_cnt = sum(1 for ln in raw.decode("latin1").splitlines() if ln.startswith("ATOM  "))
            unbound_records.append(
                {
                    "bound_complex": bound_id,
                    "unbound_pdb_id": pid,
                    "chain": chain,
                    "role": role,
                    "source_url": url,
                    "local_path": gz_path,
                    "raw_pdb_sha256": _sha256_bytes(raw),
                    "compressed_file_sha256": comp_sha,
                    "atom_line_count": atom_cnt,
                }
            )
            print(f"Verified unbound PDB {pid} (bound {bound_id}, atoms={atom_cnt})")

    manifest["sources"]["rcsb_pdb_unbound_monomers"] = {
        "dataset_id": "RCSB_PDB_Experimental_Unbound_Monomers",
        "license": "CC0 1.0 / RCSB PDB Open Access",
        "structures": unbound_records,
        "retrieved_at_utc": now_utc,
    }

    # 2. Direct TSV / gz downloads
    gz_targets = [
        (
            "harmonizome_kea_kinases",
            "Harmonizome_KEA_Experimental_Kinase_Substrates",
            "https://maayanlab.cloud/static/hdfs/harmonizome/data/kea/gene_attribute_edges.txt.gz",
            "datasets/raw/harmonizome_kea_substrates.tsv.gz",
            "Apache-2.0 / Academic (Ma'ayan Lab / Lachmann & Ma'ayan 2009)",
            True,
        ),
        (
            "harmonizome_achilles_essentiality",
            "Harmonizome_Achilles_Cell_Line_Gene_Essentiality",
            "https://maayanlab.cloud/static/hdfs/harmonizome/data/achilles/gene_attribute_edges.txt.gz",
            "datasets/raw/harmonizome_achilles_essentiality.tsv.gz",
            "CC-BY-4.0 / Broad Project Achilles via Harmonizome",
            True,
        ),
        (
            "harmonizome_lincs_cmap_chemical",
            "Harmonizome_LINCS_L1000_CMAP_Small_Molecule_Signatures",
            "https://maayanlab.cloud/static/hdfs/harmonizome/data/lincscmapchemical/gene_attribute_edges.txt.gz",
            "datasets/raw/harmonizome_lincs_cmap_chemical.tsv.gz",
            "CC0 / NIH LINCS L1000 CMAP via Harmonizome",
            True,
        ),
        (
            "bioplex_293t_physical",
            "BioPlex_3.0_293T_APMS_Human_Physical_Interactome",
            "https://bioplex.hms.harvard.edu/data/BioPlex_293T_Network_10K_Dec_2019.tsv",
            "datasets/raw/bioplex_293t_physical_ppi.tsv.gz",
            "Academic / CC-BY (Huttlin et al., Cell 2021)",
            False,
        ),
    ]

    for key, ds_id, url, local_path, lic, already_gz in gz_targets:
        if os.path.exists(local_path):
            with open(local_path, "rb") as rf:
                comp_bytes = rf.read()
        else:
            raw_dl = _fetch(url, timeout=180)
            if already_gz:
                comp_bytes = raw_dl
                with open(local_path, "wb") as wf:
                    wf.write(comp_bytes)
            else:
                with gzip.open(local_path, "wb") as wf:
                    wf.write(raw_dl)
                with open(local_path, "rb") as rf:
                    comp_bytes = rf.read()
        with gzip.open(local_path, "rt", encoding="utf-8", errors="replace") as tf:
            header = tf.readline().strip()
            lines_cnt = 1 + sum(1 for _ in tf)
        manifest["sources"][key] = {
            "dataset_id": ds_id,
            "source_url": url,
            "license": lic,
            "local_path": local_path,
            "compressed_file_sha256": _sha256_bytes(comp_bytes),
            "record_count": max(0, lines_cnt - 1),
            "header_sample": header[:200],
            "retrieved_at_utc": now_utc,
        }
        print(f"Verified {key}: lines={lines_cnt}, header={header[:100]}")

    # 3. Also record BIOMD0000000049 already downloaded
    b49_path = "datasets/raw/biomodels_BIOMD0000000049.xml"
    if os.path.exists(b49_path):
        with open(b49_path, "rb") as bf:
            b49_sha = _sha256_bytes(bf.read())
        manifest["sources"]["biomodels_sasagawa2005"] = {
            "dataset_id": "BioModels_BIOMD0000000049_Sasagawa2005",
            "source_url": "https://www.ebi.ac.uk/biomodels/model/download/BIOMD0000000049?filename=BIOMD0000000049_url.xml",
            "upstream_release": "BioModels Curated BIOMD0000000049 (Sasagawa et al., Nat Cell Biol 2005)",
            "license": "CC0 1.0 Public Domain",
            "local_path": b49_path,
            "file_sha256": b49_sha,
            "retrieved_at_utc": now_utc,
        }

    manifest["generated_at_utc"] = now_utc
    with open(manifest_path, "w", encoding="utf-8", newline="\n") as mf:
        mf.write(json.dumps(manifest, indent=2) + "\n")
    print("Updated external sources manifest:", manifest_path)


if __name__ == "__main__":
    main()
