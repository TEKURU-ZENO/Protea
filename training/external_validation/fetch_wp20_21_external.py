"""Fetches BioPlex HCT116 10K AP-MS and ChEMBL drug->target mechanism mappings for WP-20 & WP-21."""

import gzip
import json
import os
import re
import urllib.request


def main() -> None:
    os.makedirs("datasets/raw", exist_ok=True)
    # 1. Discover exact BioPlex HCT116 TSV URL from interactions page
    try:
        html = urllib.request.urlopen("https://bioplex.hms.harvard.edu/interactions.php", timeout=20).read().decode("utf-8", "ignore")
        links = re.findall(r'href=["\']([^"\']*BioPlex[^"\']+)["\']', html, flags=re.IGNORECASE)
        print("BioPlex links found:", links)
        for lk in links:
            if "hct116" in lk.lower() and lk.lower().endswith(".tsv"):
                url = lk if lk.startswith("http") else f"https://bioplex.hms.harvard.edu/{lk.lstrip('/')}"
                out = "datasets/raw/bioplex_hct116_physical_ppi.tsv.gz"
                if not os.path.exists(out):
                    raw = urllib.request.urlopen(url, timeout=30).read()
                    with gzip.open(out, "wb") as gz:
                        gz.write(raw)
                    print(f"Downloaded {url} -> {out} ({len(raw)} bytes)")
                break
    except Exception as e:
        print("BioPlex HCT116 fetch note:", e)

    # 2. Fetch ChEMBL drug->target mechanisms (paginated JSON -> lightweight drug_symbol->target mapping)
    chembl_out = "datasets/raw/chembl_mechanisms.json.gz"
    if not os.path.exists(chembl_out):
        all_rows = []
        offset = 0
        limit = 1000
        while True:
            url = f"https://www.ebi.ac.uk/chembl/api/data/mechanism.json?limit={limit}&offset={offset}"
            req = urllib.request.Request(url, headers={"Accept": "application/json"})
            data = json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
            mechs = data.get("mechanisms", [])
            all_rows.extend(mechs)
            if not data.get("page_meta", {}).get("next") or len(mechs) < limit:
                break
            offset += limit
        with gzip.open(chembl_out, "wt", encoding="utf-8") as gz:
            json.dump(all_rows, gz)
        print(f"Saved {len(all_rows)} ChEMBL mechanisms -> {chembl_out}")
    else:
        print("ChEMBL mechanisms already cached.")


if __name__ == "__main__":
    main()
