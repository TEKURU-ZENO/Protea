"""BIEL Content-Addressed Artifact Store."""

import json
import os
from typing import Any, Dict, List, Optional
from packages.biological_contracts import ScientificArtifact


class ArtifactStore:
    """Persists immutable ScientificArtifact records with full provenance envelopes."""

    def __init__(self, base_dir: str = "data/artifacts/runs"):
        self.base_dir = base_dir
        self._memory: Dict[str, ScientificArtifact] = {}

    def save(self, artifact: ScientificArtifact) -> ScientificArtifact:
        self._memory[artifact.artifact_id] = artifact
        os.makedirs(self.base_dir, exist_ok=True)
        path = os.path.join(self.base_dir, f"{artifact.artifact_id}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(artifact.model_dump(), f, indent=2)
        return artifact

    def get(self, artifact_id: str) -> Optional[ScientificArtifact]:
        if artifact_id in self._memory:
            return self._memory[artifact_id]
        path = os.path.join(self.base_dir, f"{artifact_id}.json")
        if os.path.exists(path):
            with open(path, "r", encoding="utf-8") as f:
                data: Dict[str, Any] = json.load(f)
            art = ScientificArtifact(**data)
            self._memory[artifact_id] = art
            return art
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
            art = self.get(fn[:-5])
            if art:
                summaries.append(
                    {
                        "artifact_id": art.artifact_id,
                        "workflow_name": art.workflow_name,
                        "created_at": art.created_at,
                        "summary": art.summary,
                        "trace_id": art.provenance.trace_id,
                        "evidence_class": art.provenance.evidence_class.value,
                    }
                )
        return summaries


artifact_store = ArtifactStore()
