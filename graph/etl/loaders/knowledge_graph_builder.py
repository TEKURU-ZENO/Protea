import datetime
import hashlib
import json
import os
from typing import Any, Dict, List, Tuple

from services.api.core.logging import logger
from services.api.core.neo4j import neo4j_client
from graph.etl.ingestion.canonical_schema import CanonicalInteraction


class GraphEventPublisher:
    """Durable ETL workflow event publisher writing JSONL audit records and structured logs."""

    def __init__(self, event_log_path: str = "data/artifacts/etl_events.jsonl"):
        self.event_log_path = event_log_path

    def publish(self, event_type: str, payload: Dict[str, Any]) -> None:
        record = {
            "timestamp": datetime.datetime.now(datetime.timezone.utc).isoformat(),
            "event_type": event_type,
            "payload": payload,
        }
        logger.info(f"[GRAPH EVENT] Type: {event_type} - Payload: {json.dumps(payload)}")
        try:
            os.makedirs(os.path.dirname(self.event_log_path), exist_ok=True)
            with open(self.event_log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(record) + "\n")
        except OSError as exc:
            logger.warning(f"Failed to persist ETL event log: {exc}")


event_publisher = GraphEventPublisher()


class KnowledgeGraphBuilder:
    """Provenance-preserving batch knowledge graph builder (SCIV-04)."""

    def __init__(self, version: str = "v2.0.0"):
        self.version = version
        self.event_publisher = event_publisher

    @staticmethod
    def deterministic_interaction_id(protein_a: str, protein_b: str, organism: str = "9606") -> str:
        """Uses SHA-256 over canonical sorted pair + organism for collision-free deterministic IDs."""
        a, b = sorted([protein_a, protein_b])
        key_str = f"{organism}:{a}:{b}"
        return hashlib.sha256(key_str.encode("utf-8")).hexdigest()[:24]

    def aggregate_confidence(
        self,
        existing_score: float,
        new_score: float,
        independent_evidence: bool = False,
    ) -> float:
        """Aggregates evidence scores without inflating correlated database assertions.

        - By default (`independent_evidence=False`), takes the conservative maximum across
          source databases rather than applying a blind Noisy-OR (which falsely assumes
          statistical independence between overlapping curated DBs like STRING/BioGRID/IntAct).
        - Only applies Noisy-OR when `independent_evidence=True` is explicitly justified.
        """
        if not independent_evidence:
            return float(max(existing_score, new_score))
        return float(1.0 - (1.0 - existing_score) * (1.0 - new_score))

    def validate_interaction(self, item: CanonicalInteraction) -> bool:
        if not item.protein_a or not item.protein_b:
            return False
        if item.protein_a == item.protein_b:
            return False
        if item.combined_score < 0.0 or item.combined_score > 1.0:
            return False
        return True

    def merge_interactions(self, interactions: List[CanonicalInteraction]) -> List[CanonicalInteraction]:
        """Deduplicates undirected interactions while preserving per-source provenance and non-inflated scores."""
        merged_map: Dict[Tuple[str, str], CanonicalInteraction] = {}

        for item in interactions:
            if not self.validate_interaction(item):
                self.event_publisher.publish("validation_failed", {"item": item.to_dict()})
                continue

            key = tuple(sorted([item.protein_a, item.protein_b]))
            pair_key = (key[0], key[1])

            if pair_key not in merged_map:
                # Normalize canonical alphabetical pair ordering
                item.protein_a, item.protein_b = pair_key
                merged_map[pair_key] = item
            else:
                existing = merged_map[pair_key]
                existing.combined_score = self.aggregate_confidence(
                    existing.combined_score, item.combined_score, independent_evidence=False
                )
                existing.experimental_score = max(existing.experimental_score, item.experimental_score)
                existing.computational_score = max(existing.computational_score, item.computational_score)
                existing.literature_score = max(existing.literature_score, item.literature_score)
                existing.structural_score = max(existing.structural_score, item.structural_score)

                for src in item.source_databases:
                    if src not in existing.source_databases:
                        existing.source_databases.append(src)
                    existing.per_source_scores[src] = max(
                        existing.per_source_scores.get(src, 0.0),
                        item.combined_score,
                    )

                existing.detection_methods = sorted(set(existing.detection_methods + item.detection_methods))
                existing.publications = sorted(set(existing.publications + item.publications))
                existing.tissues = sorted(set(existing.tissues + item.tissues))
                existing.independence_groups = sorted(set(existing.independence_groups + item.independence_groups))
                existing.score_semantics = "conservative_max_across_sources_provenance_preserved"

                src_prefix = item.source_databases[0] if item.source_databases else "unknown"
                for k, v in item.raw_scores.items():
                    existing.raw_scores[f"{src_prefix}_{k}"] = v

        return list(merged_map.values())

    def load_to_neo4j(self, merged_interactions: List[CanonicalInteraction], batch_size: int = 500) -> Dict[str, Any]:
        """Chunked, batch UNWIND Cypher loader for deterministic Neo4j graph ingestion."""
        driver = neo4j_client.driver
        if not driver:
            logger.warning("Neo4j client driver is offline. Bypassing database load transaction.")
            return {"status": "offline_skipped", "count": 0}

        self.event_publisher.publish("db_load_start", {"size": len(merged_interactions), "batch_size": batch_size})

        batch_rows = []
        for item in merged_interactions:
            int_id = self.deterministic_interaction_id(item.protein_a, item.protein_b, item.organism)
            batch_rows.append(
                {
                    "p1_id": item.protein_a,
                    "p2_id": item.protein_b,
                    "int_id": int_id,
                    "combined": item.combined_score,
                    "exp": item.experimental_score,
                    "comp": item.computational_score,
                    "lit": item.literature_score,
                    "struct": item.structural_score,
                    "category": item.interaction_category,
                    "semantics": item.score_semantics,
                    "sources": item.source_databases,
                    "methods": item.detection_methods,
                    "tissues": item.tissues,
                    "publications": [p for p in item.publications if p and p != "Unknown"],
                    "version": self.version,
                }
            )

        cypher_batch = """
        UNWIND $rows AS row
        MERGE (p1:Protein {id: row.p1_id})
        MERGE (p2:Protein {id: row.p2_id})
        MERGE (i:Interaction {id: row.int_id})
        ON CREATE SET
            i.combined_score = row.combined,
            i.experimental_score = row.exp,
            i.computational_score = row.comp,
            i.literature_score = row.lit,
            i.structural_score = row.struct,
            i.category = row.category,
            i.score_semantics = row.semantics,
            i.source_databases = row.sources,
            i.detection_methods = row.methods
        ON MATCH SET
            i.combined_score = row.combined,
            i.source_databases = row.sources
        MERGE (p1)-[:PARTICIPATES_IN]->(i)
        MERGE (p2)-[:PARTICIPATES_IN]->(i)
        MERGE (dv:DatasetVersion {version: row.version})
        MERGE (i)-[:CREATED_FROM]->(dv)
        FOREACH (t IN row.tissues |
            MERGE (tn:Tissue {id: t})
            MERGE (i)-[:OBSERVED_IN]->(tn)
        )
        FOREACH (pub IN row.publications |
            MERGE (pn:Publication {id: pub})
            MERGE (pn)-[:SUPPORTS]->(i)
        )
        """

        loaded = 0
        with driver.session() as session:
            session.run(
                "MERGE (dv:DatasetVersion {version: $version}) ON CREATE SET dv.timestamp = timestamp()",
                version=self.version,
            )
            for idx in range(0, len(batch_rows), batch_size):
                chunk = batch_rows[idx : idx + batch_size]
                session.execute_write(lambda tx: tx.run(cypher_batch, rows=chunk))
                loaded += len(chunk)

        self.event_publisher.publish("db_load_completed", {"status": "success", "loaded_count": loaded})
        return {"status": "success", "loaded_count": loaded, "version": self.version}
