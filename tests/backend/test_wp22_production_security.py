"""
WP-22: Complete Route Auth/RBAC Hardening & JobManager Adapter Tests.
"""

from __future__ import annotations

import os
import tempfile

from fastapi.testclient import TestClient

from services.api.biological_execution.jobs import JobManager
from services.api.core.security import issue_bearer_token
from services.api.main import app


def test_wp22_all_execution_research_agent_routes_enforce_auth():
    tok_res = issue_bearer_token("Res.User", "researcher", ttl_seconds=300)
    tok_rev = issue_bearer_token("Rev.User", "scientific_reviewer", ttl_seconds=300)
    client = TestClient(app)

    old_auth = os.environ.get("PROTEA_ENFORCE_AUTH")
    os.environ["PROTEA_ENFORCE_AUTH"] = "true"
    try:
        protected_gets = [
            "/api/v1/execution/workflows",
            "/api/v1/execution/jobs",
            "/api/v1/execution/jobs/dead-letter",
            "/api/v1/execution/artifacts",
            "/api/v1/research/investigations",
        ]
        for path in protected_gets:
            r = client.get(path)
            assert r.status_code == 401, f"{path} returned {r.status_code} without token"
            r_ok = client.get(path, headers={"Authorization": f"Bearer {tok_res}"})
            assert r_ok.status_code == 200, f"{path} returned {r_ok.status_code} with researcher token"

        # Execution POST routes reject unauthenticated
        for path, body in [
            ("/api/v1/execution/workflows/run", {"workflow_name": "protein_to_interactome", "payload": {"protein_a": "TP53"}}),
            ("/api/v1/execution/m1/protein-to-interactome", {"protein_a": "TP53"}),
            ("/api/v1/agents/orchestrate", {"research_goal": "Test auth guard"}),
            ("/api/v1/research/create", {"research_question": "Test auth guard"}),
            ("/api/v1/research/experiments/approve", {"investigation_id": "nonexistent", "approved": True}),
            ("/api/v1/research/step", {"investigation_id": "nonexistent", "user_approved": True}),
        ]:
            r_unauth = client.post(path, json=body)
            assert r_unauth.status_code == 401, f"{path} allowed unauthenticated POST"

        # Approval endpoints reject mere 'researcher' role -> 403, accept 'scientific_reviewer' -> not 401/403
        r_res_app = client.post(
            "/api/v1/research/experiments/approve",
            json={"investigation_id": "nonexistent", "approved": True},
            headers={"Authorization": f"Bearer {tok_res}"},
        )
        assert r_res_app.status_code == 403

        r_res_step = client.post(
            "/api/v1/research/step",
            json={"investigation_id": "nonexistent", "user_approved": True},
            headers={"Authorization": f"Bearer {tok_res}"},
        )
        assert r_res_step.status_code == 403

        r_rev_app = client.post(
            "/api/v1/research/experiments/approve",
            json={"investigation_id": "nonexistent", "approved": True},
            headers={"Authorization": f"Bearer {tok_rev}"},
        )
        assert r_rev_app.status_code in (200, 404)
    finally:
        if old_auth is None:
            os.environ.pop("PROTEA_ENFORCE_AUTH", None)
        else:
            os.environ["PROTEA_ENFORCE_AUTH"] = old_auth


def test_wp22_job_manager_backend_detection():
    with tempfile.TemporaryDirectory() as tmp:
        jm = JobManager(db_path=os.path.join(tmp, "jobs.db"))
        assert jm.backend_kind == "sqlite"
        assert jm.list_jobs() == []
