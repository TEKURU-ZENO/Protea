import sys
from pathlib import Path

import networkx as nx
import numpy as np

# Resolve imports pathing
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_mappers():
    from graph.entity_resolution.protein_mapper import protein_mapper
    from graph.entity_resolution.gene_mapper import gene_mapper

    uniprot = protein_mapper.resolve("3643")
    assert uniprot == "P01308"

    symbol = gene_mapper.resolve("HGNC:6081")
    assert symbol == "INS"


def test_adapters():
    from graph.etl.ingestion.string_adapter import StringAdapter
    from graph.etl.ingestion.biogrid_adapter import BiogridAdapter

    # Verify 10-column STRING parser
    string_adapter = StringAdapter()
    line_string = "9606.ENSP00000272298 9606.ENSP00000272298 0 0 0 0 0 0 0 960"
    item_string = string_adapter.parse_line(line_string)
    assert item_string is not None
    assert item_string.combined_score == 0.96
    assert "not_calibrated_probability" in item_string.score_semantics

    # Verify 3-column STRING physical links parser
    phys_adapter = StringAdapter(link_mode="physical")
    phys_adapter.set_header("protein1 protein2 combined_score")
    item_phys = phys_adapter.parse_line("9606.ENSP00000272298 9606.ENSP00000256442 820")
    assert item_phys is not None
    assert item_phys.combined_score == 0.82
    assert item_phys.interaction_category == "physical_association"

    # Verify BioGRID parser
    biogrid_adapter = BiogridAdapter()
    line_biogrid = "1\t3643\t3643\t\t\t\t\t\t\t\t\tphysical\tTwo-hybrid\t\t123456"
    item_biogrid = biogrid_adapter.parse_line(line_biogrid)
    assert item_biogrid is not None
    assert "BioGRID" in item_biogrid.source_databases
    assert item_biogrid.publications == ["123456"]


def test_provenance_preserving_aggregation():
    from graph.etl.loaders.knowledge_graph_builder import KnowledgeGraphBuilder

    builder = KnowledgeGraphBuilder()

    # Non-independent overlapping DB scores must NOT inflate via blind Noisy-OR
    agg_correlated = builder.aggregate_confidence(0.8, 0.5, independent_evidence=False)
    assert agg_correlated == 0.8

    # Only when independence is explicitly verified does Noisy-OR apply
    agg_independent = builder.aggregate_confidence(0.8, 0.5, independent_evidence=True)
    assert abs(agg_independent - 0.9) < 1e-5


def test_merger_deduplicate_and_manifest(tmp_path):
    from graph.etl.loaders.knowledge_graph_builder import KnowledgeGraphBuilder
    from graph.etl.loaders.manifest import build_graph_manifest, diff_manifests
    from graph.etl.ingestion.canonical_schema import CanonicalInteraction

    builder = KnowledgeGraphBuilder(version="v2.0.0-test")

    i1 = CanonicalInteraction("P01308", "Q15345", combined_score=0.8, source_databases=["STRING"])
    i2 = CanonicalInteraction("Q15345", "P01308", combined_score=0.5, source_databases=["BioGRID"])

    merged = builder.merge_interactions([i1, i2])
    assert len(merged) == 1
    assert merged[0].combined_score == 0.8  # Conservative max across correlated DBs
    assert merged[0].per_source_scores == {"STRING": 0.8, "BioGRID": 0.5}
    assert set(merged[0].source_databases) == {"STRING", "BioGRID"}

    manifest_path = str(tmp_path / "manifest.json")
    manifest = build_graph_manifest("v2.0.0-test", merged, output_path=manifest_path)
    assert manifest["node_count"] == 2
    assert manifest["unique_edge_count"] == 1
    assert len(manifest["edge_topology_sha256"]) == 64

    diff = diff_manifests(manifest, manifest)
    assert diff["topology_identical"] is True


def test_deterministic_real_graph_embeddings():
    from graph.embeddings.generator import GraphEmbeddingPipeline

    g = nx.Graph()
    g.add_edges_from([
        ("TP53", "MDM2"), ("TP53", "CDKN1A"), ("TP53", "BAX"),
        ("BRAF", "MAP2K1"), ("MAP2K1", "MAPK1"), ("TP53", "ATM"),
    ])
    pipe = GraphEmbeddingPipeline(embedding_dim=16, seed=42)

    fastrp_1 = pipe.run_fast_rp(g)
    fastrp_2 = pipe.run_fast_rp(g)
    assert set(fastrp_1.keys()) == set(g.nodes())
    assert fastrp_1["TP53"].shape == (16,)
    assert np.allclose(fastrp_1["TP53"], fastrp_2["TP53"])  # Deterministic, not random noise

    n2v = pipe.run_node2vec(g)
    dw = pipe.run_deepwalk(g)
    sage = pipe.run_graphsage(g)
    assert set(n2v.keys()) == set(g.nodes())
    assert set(dw.keys()) == set(g.nodes())
    assert set(sage.keys()) == set(g.nodes())
    assert np.isclose(np.linalg.norm(sage["TP53"]), 1.0, atol=1e-4)
