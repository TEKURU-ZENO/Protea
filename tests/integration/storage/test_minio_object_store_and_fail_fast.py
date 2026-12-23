"""
WP-35 Integration Tests (MinIO / S3 Object Store):
Verifies real S3/MinIO artifact persistence, checksum metadata, roundtrip recovery
after local deletion, object cleanup, and strict fail-fast when BIEL_REQUIRE_OBJECT_STORE=true.
"""

from __future__ import annotations

import os
import tempfile

import pytest

from packages.biological_contracts import EvidenceClass, ProvenanceEnvelope, ScientificArtifact
from services.api.biological_execution.artifacts import ArtifactStore
from services.api.core.storage import storage_client


def _minio_ready() -> bool:
    try:
        storage_client.connect()
        storage_client.ensure_buckets(["protea-artifacts"])
        return storage_client.check_health()
    except Exception:
        return False


def test_wp35_minio_artifact_roundtrip_and_strict_fail_fast(monkeypatch):
    if os.getenv("PROTEA_REQUIRE_LIVE_INFRA") == "1":
        assert _minio_ready(), "MinIO S3 unreachable while PROTEA_REQUIRE_LIVE_INFRA=1"
    elif not _minio_ready():
        pytest.skip("Live MinIO S3 endpoint unreachable")

    with tempfile.TemporaryDirectory() as tmp_dir:
        store = ArtifactStore(base_dir=tmp_dir, bucket="protea-artifacts", require_object_store=True)
        art = ScientificArtifact(
            workflow_name="protein_to_interactome",
            summary="wp35-minio-test",
            payload={"protein_a": "TP53", "protein_b": "MDM2", "score": 0.91},
            provenance=ProvenanceEnvelope(
                pipeline_stage="wp35_minio_test",
                evidence_class=EvidenceClass.PREDICTED,
            ),
            owner_id="user-s3",
            tenant_id="tenant-s3",
        )
        saved = store.save(art)
        assert saved.artifact_id.startswith("art-")

        # Verify S3 object exists + metadata contains matching SHA-256 digest
        key = f"runs/{saved.artifact_id}.json"
        head = storage_client.s3_client.head_object(Bucket="protea-artifacts", Key=key)
        expected_digest = store.compute_payload_digest(saved)
        assert head["Metadata"].get("payload_digest") == expected_digest

        # Delete local file and memory copy -> verify store.get() transparently restores & validates from MinIO!
        os.remove(os.path.join(tmp_dir, f"{saved.artifact_id}.json"))
        store._memory.clear()
        fetched = store.get(saved.artifact_id)
        assert fetched is not None
        assert fetched.artifact_id == saved.artifact_id
        assert store.verify_integrity(fetched) is True

        # Clean up test object from MinIO
        assert store.delete(saved.artifact_id, delete_object_store=True) is True

        # Fail-fast verification when BIEL_REQUIRE_OBJECT_STORE=true and client is disconnected
        monkeypatch.setattr(storage_client, "s3_client", None)
        strict_store = ArtifactStore(base_dir=tmp_dir, bucket="protea-artifacts", require_object_store=True)
        with pytest.raises(RuntimeError, match="BIEL_REQUIRE_OBJECT_STORE=true"):
            strict_store.save(art)
