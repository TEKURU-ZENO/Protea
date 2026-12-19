"""
PROTEA WP-03 External Dataset Fetcher
Downloads & records SHA-256 upstream provenance for:
  1. SIGNOR 3.0 Human Causal Signaling Network (organism 9606) -> datasets/raw/signor_human_9606.tsv.gz
  2. HPA Immunofluorescence Subcellular Localization (filtered to Human 2,000 cohort)
  3. HPA Consensus RNA Tissue Expression across 50 tissues (filtered to Human 2,000 cohort)
  4. HPA Single-Cell Type RNA Expression across 76+ cell types (filtered to Human 2,000 cohort)
  5. BioModels BIOMD0000000049 (Sasagawa et al., Nat Cell Biol 2005 EGF/NGF MAPK SBML)
"""

from __future__ import annotations

import csv
import datetime
import gzip
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from typing import Any, Dict, Set

import torch


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PROTEA-Scientific-Pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} fetching {url}")
        return resp.read()


def fetch_signor_human(out_path: str = "datasets/raw/signor_human_9606.tsv.gz") -> Dict[str, Any]:
    url = "https://signor.uniroma2.it/getData.php?organism=9606"
    raw = _download_bytes(url, timeout=60)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write(raw)
    lines = [ln for ln in raw.decode("utf-8", errors="replace").splitlines() if ln.strip()]
    with open(out_path, "rb") as f:
        gz_sha = _sha256_bytes(f.read())
    return {
        "dataset_id": "SIGNOR_3_Human_Causal_9606",
        "source_url": url,
        "license": "CC-BY-4.0",
        "upstream_release": "SIGNOR 3.0 Causal Interaction Database (9606)",
        "raw_uncompressed_sha256": _sha256_bytes(raw),
        "compressed_file_sha256": gz_sha,
        "local_path": out_path,
        "record_count": max(0, len(lines) - 1),
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def _fetch_hpa_filtered(
    url: str,
    genes: Set[str],
    gene_col_idx: int,
    out_path: str,
    dataset_id: str,
) -> Dict[str, Any]:
    zip_bytes = _download_bytes(url, timeout=90)
    zip_sha = _sha256_bytes(zip_bytes)
    kept_lines = []
    header = ""
    with zipfile.ZipFile(io.BytesIO(zip_bytes)) as zf:
        tsv_name = zf.namelist()[0]
        with zf.open(tsv_name) as tf:
            text_stream = io.TextIOWrapper(tf, encoding="utf-8", errors="replace")
            for idx, line in enumerate(text_stream):
                if idx == 0:
                    header = line.rstrip("\r\n")
                    kept_lines.append(header)
                    continue
                parts = line.rstrip("\r\n").split("\t")
                if len(parts) > gene_col_idx and parts[gene_col_idx].strip().upper() in genes:
                    kept_lines.append(line.rstrip("\r\n"))

    content = ("\n".join(kept_lines) + "\n").encode("utf-8")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=9) as gf:
        gf.write(content)
    with open(out_path, "rb") as f:
        gz_sha = _sha256_bytes(f.read())

    return {
        "dataset_id": dataset_id,
        "source_url": url,
        "upstream_file_name": tsv_name,
        "upstream_zip_sha256": zip_sha,
        "license": "CC-BY-SA-3.0 (Human Protein Atlas v24)",
        "filtering_rule": "Filtered strictly to 2,000 tracked Human STRING gene symbols (zero data fabrication)",
        "local_path": out_path,
        "compressed_file_sha256": gz_sha,
        "record_count": max(0, len(kept_lines) - 1),
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def fetch_biomd49(out_path: str = "datasets/raw/biomodels_BIOMD0000000049.xml") -> Dict[str, Any]:
    url = "https://www.ebi.ac.uk/biomodels/model/download/BIOMD0000000049?filename=BIOMD0000000049_url.xml"
    raw = _download_bytes(url, timeout=45)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(raw)
    return {
        "dataset_id": "BioModels_BIOMD0000000049_Sasagawa2005",
        "source_url": url,
        "upstream_release": "BioModels Curated BIOMD0000000049 (Sasagawa et al., Nat Cell Biol 2005)",
        "license": "CC0 1.0 Public Domain",
        "local_path": out_path,
        "file_sha256": _sha256_bytes(raw),
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def main() -> None:
    d = torch.load("data/string/processed_string_graph.pt", map_location="cpu", weights_only=True)
    genes = {str(g).strip().upper() for g in d["proteins"]}

    signor_rec = fetch_signor_human()
    # HPA TSV headers:
    # subcellular_location.tsv: Gene\tGene name\tReliability\tMain location... -> gene symbol at col 1
    hpa_sub = _fetch_hpa_filtered(
        "https://www.proteinatlas.org/download/tsv/subcellular_location.tsv.zip",
        genes,
        gene_col_idx=1,
        out_path="datasets/raw/hpa_subcellular_string2000.tsv.gz",
        dataset_id="HPA_Subcellular_Location_STRING2000",
    )
    # rna_tissue_consensus.tsv: Gene\tGene name\tTissue\tnTPM -> col 1
    hpa_tiss = _fetch_hpa_filtered(
        "https://www.proteinatlas.org/download/tsv/rna_tissue_consensus.tsv.zip",
        genes,
        gene_col_idx=1,
        out_path="datasets/raw/hpa_rna_tissue_string2000.tsv.gz",
        dataset_id="HPA_RNA_Tissue_Consensus_STRING2000",
    )
    # rna_single_cell_type.tsv: Gene\tGene name\tCell type\tnTPM -> col 1
    hpa_sc = _fetch_hpa_filtered(
        "https://www.proteinatlas.org/download/tsv/rna_single_cell_type.tsv.zip",
        genes,
        gene_col_idx=1,
        out_path="datasets/raw/hpa_rna_single_cell_string2000.tsv.gz",
        dataset_id="HPA_RNA_Single_Cell_Type_STRING2000",
    )
    biomd49_rec = fetch_biomd49()

    ext_path = "datasets/provenance/external_sources_manifest.json"
    with open(ext_path, "r", encoding="utf-8") as ef:
        manifest = json.load(ef)
    manifest["sources"].update(
        {
            "signor_human": signor_rec,
            "hpa_subcellular": hpa_sub,
            "hpa_rna_tissue": hpa_tiss,
            "hpa_rna_single_cell": hpa_sc,
            "biomodels_sasagawa2005": biomd49_rec,
        }
    )
    with open(ext_path, "w", encoding="utf-8", newline="\n") as ef:
        ef.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(
        {
            k: manifest["sources"][k]
            for k in ("signor_human", "hpa_subcellular", "hpa_rna_tissue", "hpa_rna_single_cell", "biomodels_sasagawa2005")
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
