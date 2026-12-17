import sys
from pathlib import Path

import numpy as np
import pytest

# Resolve workspace imports
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


def test_fasta_parsing():
    from pipelines.preprocessing.fasta_parser import FastaParser

    parser = FastaParser()

    fasta_data = """
    >sp|P01308|INS_HUMAN Insulin OS=Homo sapiens GN=INS PE=1 SV=1
    MALWMRLLPLLALLALWGPDPAAAFVNQHLCGSHLVEALYLVCGERGFFYTPKTR
    REAEDLQVGQVELGGGPGAGSLQPLALEGSLQKRGIVEQCCTSICSLYQLENYCN
    """
    entries = parser.parse_string(fasta_data)
    assert len(entries) == 1
    entry = entries[0]
    assert entry["id"] == "P01308"
    assert entry["name"] == "INS_HUMAN"
    assert entry["organism"] == "Homo sapiens"
    assert entry["gene"] == "INS"
    assert "MALWMR" in entry["sequence"]


def test_tokenizer():
    from ai.protein_foundation.protein_tokenizer import ProteinTokenizer

    tokenizer = ProteinTokenizer(max_length=50)

    seq = "MNGTEGPNFY"
    assert tokenizer.validate_sequence(seq)[0] is True

    tokens = tokenizer.tokenize(seq, add_special_tokens=False)
    assert len(tokens) == len(seq)
    assert tokens[0] == tokenizer.char_to_id["M"]


def test_model_registry_refuses_random_fallback(monkeypatch):
    from ai.protein_foundation.model_manager import ModelUnavailableError, model_manager
    from ai.protein_foundation.registry import registry

    esm = registry.get("esm2")
    protbert = registry.get("protbert")
    assert esm is not None
    assert protbert is not None

    def _fail_load(_name: str):
        raise ModelUnavailableError("Weights offline in test environment")

    monkeypatch.setattr(model_manager, "get_model_and_tokenizer", _fail_load)
    with pytest.raises(ModelUnavailableError):
        esm.embed("MALWMRLLPLLAL")
    with pytest.raises(ModelUnavailableError):
        protbert.embed("MALWMRLLPLLAL")


def test_cross_fusion_with_deterministic_fixture():
    from ai.protein_foundation.fusion import fusion_registry
    from pipelines.preprocessing.structure_ingestion import PdbParser

    pdb_parser = PdbParser()
    with pytest.raises(ValueError):
        pdb_parser.parse_string("")

    minimal_pdb = "\n".join(
        [
            "ATOM      1  CA  ALA A   1      10.000  10.000  10.000  1.00 20.00           C",
            "ATOM      2  CA  GLY A   2      13.800  10.000  10.000  1.00 22.00           C",
            "ATOM      3  CA  VAL A   3      17.600  10.000  10.000  1.00 18.00           C",
            "ATOM      4  CA  SER A   4      21.400  10.000  10.000  1.00 25.00           C",
        ]
    )
    struct_feats = pdb_parser.parse_string(minimal_pdb)
    assert struct_feats["num_residues"] == 4

    # Explicit deterministic test-only tensor fixture matching residue count
    rng = np.random.default_rng(seed=42)
    seq_emb = rng.normal(0.0, 0.1, size=(struct_feats["num_residues"], 1280)).astype(np.float32)

    strategy = fusion_registry.get("cross_attention")
    fused = strategy.fuse(seq_emb, struct_feats)

    assert fused.shape == (struct_feats["num_residues"], 1024)
