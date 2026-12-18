"""
PROTEA External Biological Dataset Fetcher & Provenance Recorder
Downloads traceable, permissively licensed public datasets:
  1. UniProtKB Reviewed (Swiss-Prot) annotations for Human STRING 2,000 proteins
     (Pfam, InterPro, PTM ft_mod_res, Subcellular location, Tissue specificity, PDB xrefs)
  2. SKEMPI 2.0 (7,085 experimental WT/mutant binding affinities & ddG with PubMed IDs)
  3. CORUM Human Complexes (curated multiprotein complexes with subunits & PubMed IDs)
  4. BioModels BIOMD0000000010 (Kholodenko 2000 curated MAPK SBML model)
  5. Diverse heterodimer experimental crystal structures from RCSB PDB (matching SKEMPI 2.0)

Writes immutable SHA-256 provenance records to datasets/provenance/external_sources_manifest.json.
"""

from __future__ import annotations

import csv
import datetime
import gzip
import hashlib
import io
import json
import os
import urllib.parse
import urllib.request
import zipfile
from typing import Any, Dict, List

import torch


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _download_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": "PROTEA-Scientific-Pipeline/1.0"})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        if resp.status != 200:
            raise RuntimeError(f"HTTP {resp.status} fetching {url}")
        return resp.read()


def fetch_uniprot_human_annotations(
    gene_symbols: List[str],
    out_path: str = "datasets/raw/uniprot_human_2000.tsv.gz",
) -> Dict[str, Any]:
    """Queries UniProtKB REST API for reviewed Human (9606) annotations of tracked genes."""
    fields = ",".join(
        [
            "accession",
            "id",
            "gene_primary",
            "xref_pfam",
            "xref_interpro",
            "ft_domain",
            "ft_mod_res",
            "cc_subcellular_location",
            "cc_tissue_specificity",
            "protein_families",
            "xref_pdb",
            "xref_reactome",
        ]
    )
    header_line: str = ""
    rows: List[str] = []
    batch_size = 80
    for i in range(0, len(gene_symbols), batch_size):
        batch = gene_symbols[i : i + batch_size]
        gene_query = " OR ".join(f"gene_exact:{g}" for g in batch)
        query = f"({gene_query}) AND organism_id:9606 AND reviewed:true"
        params = urllib.parse.urlencode(
            {
                "query": query,
                "format": "tsv",
                "fields": fields,
                "size": "500",
            }
        )
        url = f"https://rest.uniprot.org/uniprotkb/search?{params}"
        raw = _download_bytes(url, timeout=45).decode("utf-8")
        lines = [ln for ln in raw.splitlines() if ln.strip()]
        if not lines:
            continue
        if not header_line:
            header_line = lines[0]
        rows.extend(lines[1:])

    content = ("\n".join([header_line] + rows) + "\n").encode("utf-8")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write(content)

    with open(out_path, "rb") as f:
        gz_sha = _sha256_bytes(f.read())

    return {
        "dataset_id": "UniProtKB_Reviewed_Human_STRING2000",
        "source_url": "https://rest.uniprot.org/uniprotkb/search",
        "upstream_release": "UniProtKB REST API (reviewed:true, organism_id:9606)",
        "license": "CC-BY-4.0",
        "local_path": out_path,
        "raw_uncompressed_sha256": _sha256_bytes(content),
        "compressed_file_sha256": gz_sha,
        "record_count": len(rows),
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def fetch_skempi2(out_path: str = "datasets/raw/skempi_v2.csv") -> Dict[str, Any]:
    url = "https://life.bsc.es/pid/skempi2/database/download/skempi_v2.csv"
    raw = _download_bytes(url, timeout=45)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(raw)

    text = raw.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(text), delimiter=";")
    all_rows = list(reader)
    return {
        "dataset_id": "SKEMPI_v2.0",
        "source_url": url,
        "upstream_release": "SKEMPI 2.0 (Jankauskaite et al., Bioinformatics 2019)",
        "license": "Academic/CC-BY (public database)",
        "local_path": out_path,
        "file_sha256": _sha256_bytes(raw),
        "record_count": max(0, len(all_rows) - 1),
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def fetch_complex_portal(out_path: str = "datasets/raw/complex_portal_9606.tsv.gz") -> Dict[str, Any]:
    url = "https://ftp.ebi.ac.uk/pub/databases/intact/complex/current/complextab/9606.tsv"
    raw = _download_bytes(url, timeout=45)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with gzip.open(out_path, "wb", compresslevel=9) as f:
        f.write(raw)
    with open(out_path, "rb") as f:
        gz_sha = _sha256_bytes(f.read())
    lines = raw.decode("utf-8", errors="replace").splitlines()
    return {
        "dataset_id": "EBI_Complex_Portal_Human_9606",
        "source_url": url,
        "upstream_file_name": "9606.tsv",
        "upstream_release": "EMBL-EBI Complex Portal (current ComplexTab 9606)",
        "license": "CC-BY-4.0",
        "local_path": out_path,
        "raw_uncompressed_sha256": _sha256_bytes(raw),
        "compressed_file_sha256": gz_sha,
        "record_count": max(0, len(lines) - 1),
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def fetch_biomodels_mapk(out_path: str = "datasets/raw/biomodels_BIOMD0000000010.xml") -> Dict[str, Any]:
    url = "https://www.ebi.ac.uk/biomodels/model/download/BIOMD0000000010?filename=BIOMD0000000010_url.xml"
    raw = _download_bytes(url, timeout=30)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    with open(out_path, "wb") as f:
        f.write(raw)
    return {
        "dataset_id": "BioModels_BIOMD0000000010_Kholodenko2000",
        "source_url": url,
        "upstream_release": "BioModels Curated BIOMD0000000010 (Kholodenko 2000, Eur J Biochem 267:1583)",
        "license": "CC0 1.0 Public Domain",
        "local_path": out_path,
        "file_sha256": _sha256_bytes(raw),
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def fetch_selected_pdb_complexes(
    pdb_ids: List[str],
    out_dir: str = "datasets/raw/pdb",
) -> Dict[str, Any]:
    """Downloads diverse experimental complex structures from RCSB PDB (gzipped to keep repo compact)."""
    os.makedirs(out_dir, exist_ok=True)
    records = []
    for pid in pdb_ids:
        url = f"https://files.rcsb.org/download/{pid}.pdb"
        raw = _download_bytes(url, timeout=30)
        out_path = os.path.join(out_dir, f"{pid}.pdb.gz")
        with gzip.open(out_path, "wb", compresslevel=9) as f:
            f.write(raw)
        with open(out_path, "rb") as f:
            gz_sha = _sha256_bytes(f.read())
        records.append(
            {
                "pdb_id": pid,
                "source_url": url,
                "local_path": out_path.replace("\\", "/"),
                "raw_pdb_sha256": _sha256_bytes(raw),
                "compressed_file_sha256": gz_sha,
                "atom_line_count": sum(1 for ln in raw.decode("latin1").splitlines() if ln.startswith("ATOM  ")),
            }
        )
    return {
        "dataset_id": "RCSB_PDB_Experimental_Complexes_Subset",
        "license": "CC0 1.0 / RCSB PDB Open Access",
        "structures": records,
        "retrieved_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
    }


def main() -> None:
    d = torch.load("data/string/processed_string_graph.pt", map_location="cpu", weights_only=True)
    genes = sorted({str(g).strip().upper() for g in d["proteins"]})

    uniprot_rec = fetch_uniprot_human_annotations(genes)
    skempi_rec = fetch_skempi2()
    complex_rec = fetch_complex_portal()
    biomodels_rec = fetch_biomodels_mapk()

    # Diverse SKEMPI 2.0 + signaling heterodimer crystal structures across multiple folds/families:
    # Enzyme-inhibitor, Antibody-antigen, Signaling/Ras-Raf/TGFb/CDK, Peptide-MHC/Barnase-Barstar
    pdb_ids = [
        "1BRS",  # Barnase - Barstar
        "1PPF",  # Leukocyte elastase - OMTKY3
        "1CGI",  # Chymotrypsinogen - PSTI
        "1CHO",  # Chymotrypsin - OMTKY3
        "1CSE",  # Subtilisin - Eglin C
        "1EMV",  # Colicin E9 - Im9
        "1EAW",  # Matriptase - BPTI
        "1FFW",  # CheY - CheA P2
        "1JTG",  # TEM-1 beta-lactamase - BLIP
        "1KTZ",  # TGF-beta3 - TGF-beta receptor type II
        "1VFB",  # D1.3 Fab - Hen egg lysozyme
        "2PCC",  # Cytochrome c peroxidase - Cytochrome c
        "2SNI",  # Subtilisin Novo - CI2
        "3SGB",  # SGPB - OMTKY3
        "4G0N",  # HRAS - RAF1 RBD
        "1WQ1",  # HRAS - p120GAP
    ]
    pdb_rec = fetch_selected_pdb_complexes(pdb_ids)

    manifest = {
        "schema_version": "protea.external_sources_manifest.v1",
        "generated_at_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "sources": {
            "uniprot_human": uniprot_rec,
            "skempi2": skempi_rec,
            "complex_portal_human": complex_rec,
            "biomodels_mapk": biomodels_rec,
            "rcsb_pdb_complexes": pdb_rec,
        },
    }
    os.makedirs("datasets/provenance", exist_ok=True)
    out_manifest = "datasets/provenance/external_sources_manifest.json"
    with open(out_manifest, "w", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
