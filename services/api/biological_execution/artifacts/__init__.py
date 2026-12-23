"""BIEL Content-Addressed Artifact Store with integrity verification & optional S3/MinIO mirror."""

import json
import os
import threading
from typing import Any, Dict, List, Optional
from packages.biological_contracts import ScientificArtifact
from packages.biological_contracts.contracts import compute_content_sha256
from services.api.core.logging import logger
from services.api.core.storage import storage_client


class ArtifactStore:
    """Persists content-addressed ScientificArtifact records with SHA-256 verification."""

    def __init__(
        self, base_dir: Optional[str] = None, bucket: str = "protea-artifacts"
    ):
        self.base_dir = base_dir or os.getenv(
            "BIEL_ARTIFACTS_DIR", "data/artifacts/runs"
        )
        self.bucket = bucket
        self._lock = threading.Lock()
        self._memory: Dict[str, ScientificArtifact] = {}

    @staticmethod
    def compute_payload_digest(artifact: ScientificArtifact) -> str:
        return compute_content_sha256(
            {
                "workflow_name": artifact.workflow_name,
                "summary": artifact.summary,
                "payload": artifact.payload,
                "provenance_sha256": artifact.provenance.content_sha256,
            }
        )

    def save(self, artifact: ScientificArtifact) -> ScientificArtifact:
        # Derive deterministic content-addressed artifact_id from full content + provenance digest
        digest = self.compute_payload_digest(artifact)
        artifact.artifact_id = f"art-{digest[:16]}"
        serialized = json.dumps(artifact.model_dump(), indent=2, sort_keys=True) + "\n"

        with self._lock:
            self._memory[artifact.artifact_id] = artifact
            os.makedirs(self.base_dir, exist_ok=True)
            path = os.path.join(self.base_dir, f"{artifact.artifact_id}.json")
            tmp_path = f"{path}.tmp"
            with open(tmp_path, "w", encoding="utf-8") as f:
                f.write(serialized)
            os.replace(tmp_path, path)

            # Optional MinIO/S3 write-through persistence when connected
            if storage_client.s3_client is not None:
                try:
                    storage_client.s3_client.put_object(
                        Bucket=self.bucket,
                        Key=f"runs/{artifact.artifact_id}.json",
                        Body=serialized.encode("utf-8"),
                        ContentType="application/json",
                    )
                except Exception as e:
                    logger.warning(
                        f"S3/MinIO mirror write skipped for {artifact.artifact_id}: {e}"
                    )

        return artifact

    def verify_integrity(self, artifact: ScientificArtifact) -> bool:
        expected_id = f"art-{self.compute_payload_digest(artifact)[:16]}"
        return artifact.artifact_id == expected_id

    def get(self, artifact_id: str) -> Optional[ScientificArtifact]:
        with self._lock:
            if artifact_id in self._memory:
                art = self._memory[artifact_id]
                return art if self.verify_integrity(art) else None

            path = os.path.join(self.base_dir, f"{artifact_id}.json")
            if os.path.exists(path):
                with open(path, "r", encoding="utf-8") as f:
                    data: Dict[str, Any] = json.load(f)
                art = ScientificArtifact(**data)
                if not self.verify_integrity(art):
                    raise ValueError(
                        f"Integrity check failed for artifact '{artifact_id}': content hash mismatch."
                    )
                self._memory[artifact_id] = art
                return art

            if storage_client.s3_client is not None:
                try:
                    obj = storage_client.s3_client.get_object(
                        Bucket=self.bucket, Key=f"runs/{artifact_id}.json"
                    )
                    data = json.loads(obj["Body"].read().decode("utf-8"))
                    art = ScientificArtifact(**data)
                    if self.verify_integrity(art):
                        self._memory[artifact_id] = art
                        return art
                except Exception:
                    pass
        return None

    def list_recent(self, limit: int = 25) -> List[Dict[str, Any]]:
        os.makedirs(self.base_dir, exist_ok=True)
        files = sorted(
            [f for f in os.listdir(self.base_dir) if f.endswith(".json")],
            key=lambda fn: os.path.getmtime(os.path.join(self.base_dir, fn)),
            reverse=True,
        )[:limit]
        summaries: List[Dict[str, Any]] = []
        for fn in files:
            try:
                art = self.get(fn[:-5])
            except ValueError:
                continue
            if art:
                summaries.append(
                    {
                        "artifact_id": art.artifact_id,
                        "workflow_name": art.workflow_name,
                        "created_at": art.created_at,
                        "summary": art.summary,
                        "trace_id": art.provenance.trace_id,
                        "evidence_class": art.provenance.evidence_class.value,
                        "content_sha256": art.provenance.content_sha256,
                        "owner_id": art.owner_id,
                        "tenant_id": art.tenant_id,
                    }
                )
        return summaries


artifact_store = ArtifactStore()
