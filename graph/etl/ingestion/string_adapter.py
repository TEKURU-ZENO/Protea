from typing import Dict, List, Optional
from graph.etl.ingestion.canonical_schema import CanonicalInteraction
from graph.entity_resolution.protein_mapper import protein_mapper


class StringAdapter:
    """Schema-aware parser for STRING v12 link files.

    Supports:
    - 3-column physical links: `protein1 protein2 combined_score`
    - 10-column links: `protein1 protein2 neighborhood fusion cooccurence coexpression experimental database textmining combined_score`
    - 16-column detailed links (`protein.links.detailed.v12.0`): includes `*_transferred` subscores
    """

    DEFAULT_10_COL = [
        "protein1",
        "protein2",
        "neighborhood",
        "fusion",
        "cooccurence",
        "coexpression",
        "experimental",
        "database",
        "textmining",
        "combined_score",
    ]
    DEFAULT_16_COL = [
        "protein1",
        "protein2",
        "neighborhood",
        "neighborhood_transferred",
        "fusion",
        "cooccurence",
        "homology",
        "coexpression",
        "coexpression_transferred",
        "experiments",
        "experiments_transferred",
        "database",
        "database_transferred",
        "textmining",
        "textmining_transferred",
        "combined_score",
    ]

    def __init__(self, link_mode: str = "auto"):
        self.link_mode = link_mode  # "auto" | "physical" | "functional"
        self.columns: Optional[List[str]] = None

    def set_header(self, header_line: str) -> List[str]:
        cols = header_line.strip().split()
        self.columns = cols
        return cols

    def parse_line(self, line: str) -> Optional[CanonicalInteraction]:
        parts = line.strip().split()
        if not parts:
            return None

        if parts[0].lower() == "protein1":
            self.set_header(line)
            return None

        if len(parts) < 3:
            return None

        # Infer schema dynamically if header was not seen explicitly
        cols = self.columns
        if not cols or len(cols) != len(parts):
            if len(parts) == 3:
                cols = ["protein1", "protein2", "combined_score"]
            elif len(parts) == 10:
                cols = self.DEFAULT_10_COL
            elif len(parts) == 16:
                cols = self.DEFAULT_16_COL
            else:
                cols = ["protein1", "protein2"] + [f"col_{i}" for i in range(2, len(parts) - 1)] + ["combined_score"]

        row: Dict[str, str] = dict(zip(cols, parts))
        p1_raw = row["protein1"]
        p2_raw = row["protein2"]
        organism = p1_raw.split(".")[0] if "." in p1_raw else "9606"

        p1 = protein_mapper.resolve(p1_raw)
        p2 = protein_mapper.resolve(p2_raw)

        try:
            raw_vals: Dict[str, float] = {}
            for k, v in row.items():
                if k not in ("protein1", "protein2"):
                    raw_vals[k] = float(v)

            combined = float(raw_vals.get("combined_score", float(parts[-1]))) / 1000.0
            exp_val = raw_vals.get("experimental", raw_vals.get("experiments", 0.0))
            exp_score = exp_val / 1000.0
            comp_vals = [
                raw_vals.get("neighborhood", 0.0),
                raw_vals.get("fusion", 0.0),
                raw_vals.get("cooccurence", 0.0),
                raw_vals.get("coexpression", 0.0),
            ]
            comp_score = max(comp_vals) / 1000.0 if any(comp_vals) else 0.0
            lit_score = raw_vals.get("textmining", 0.0) / 1000.0
        except ValueError:
            return None

        if self.link_mode == "physical" or len(parts) == 3 or exp_score > 0.0:
            category = "physical_association" if (self.link_mode == "physical" or exp_score > 0.0) else "functional_association"
        else:
            category = "functional_association"

        return CanonicalInteraction(
            protein_a=p1,
            protein_b=p2,
            combined_score=round(combined, 4),
            experimental_score=round(exp_score, 4),
            computational_score=round(comp_score, 4),
            literature_score=round(lit_score, 4),
            source_databases=["STRING"],
            organism=organism,
            raw_scores=raw_vals,
            interaction_category=category,
            score_semantics="string_v12_combined_score_0_1000_not_calibrated_probability",
        )
