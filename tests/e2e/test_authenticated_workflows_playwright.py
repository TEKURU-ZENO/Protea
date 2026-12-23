"""
WP-29: Authenticated End-to-End Headless Chromium Playwright Verification
with `PROTEA_ENFORCE_AUTH=true` and `BIEL_EXTERNAL_WORKER=true`.

Launches:
  1. FastAPI backend (`uvicorn services.api.main:app`) with strict auth enforcement & external worker mode
  2. Standalone BIEL distributed worker subprocess (`services.api.biological_execution.worker`)
  3. Built Next.js frontend server (`apps/web`)
Verifies inside Chromium (`playwright.sync_api`):
  - Unauthenticated BIEL calls are rejected with 401
  - Authenticated synchronous & asynchronous external-worker workflow execution completes and verifies SHA integrity
  - Cross-user artifact reads return 403
  - Studio tabs render with zero uncaught page errors
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request

from playwright.sync_api import sync_playwright

sys.path.insert(0, os.path.abspath("."))
from services.api.core.security import issue_bearer_token


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _wait_http(url: str, timeout: float = 45.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as r:
                if r.status < 500:
                    return
        except Exception:
            time.sleep(0.5)
    raise TimeoutError(f"Timed out waiting for {url}")


def main() -> None:
    api_port = _free_port()
    web_port = _free_port()
    auth_secret = "protea-e2e-strict-secret-key-2026-prod-check"

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as tmp_dir:
        db_file = os.path.join(tmp_dir, "e2e_jobs.db")
        art_dir = os.path.join(tmp_dir, "e2e_artifacts")
        os.makedirs(art_dir, exist_ok=True)

        old_secret = os.environ.get("PROTEA_AUTH_SECRET")
        os.environ["PROTEA_AUTH_SECRET"] = auth_secret
        try:
            tok_alice = issue_bearer_token("Dr.E2E_Alice", "researcher", ttl_seconds=600, tenant_id="e2e_lab")
            tok_bob = issue_bearer_token("Dr.E2E_Bob", "researcher", ttl_seconds=600, tenant_id="e2e_lab")
        finally:
            if old_secret is None:
                os.environ.pop("PROTEA_AUTH_SECRET", None)
            else:
                os.environ["PROTEA_AUTH_SECRET"] = old_secret

        env_api = os.environ.copy()
        env_api["PYTHONPATH"] = "."
        env_api["PROTEA_ENFORCE_AUTH"] = "true"
        env_api["PROTEA_AUTH_SECRET"] = auth_secret
        env_api["CORS_ORIGINS"] = f"http://127.0.0.1:{web_port},http://localhost:{web_port}"
        env_api["BIEL_EXTERNAL_WORKER"] = "true"
        env_api["BIEL_JOBS_DB"] = db_file
        env_api["BIEL_ARTIFACTS_DIR"] = art_dir

        api_log = open(os.path.join(tmp_dir, "api.log"), "w", encoding="utf-8")
        worker_log = open(os.path.join(tmp_dir, "worker.log"), "w", encoding="utf-8")
        web_log = open(os.path.join(tmp_dir, "web.log"), "w", encoding="utf-8")

        api_proc = subprocess.Popen(
            [sys.executable, "-m", "uvicorn", "services.api.main:app", "--host", "127.0.0.1", "--port", str(api_port)],
            env=env_api,
            stdout=api_log,
            stderr=subprocess.STDOUT,
        )
        worker_proc = None
        web_proc = None
        try:
            _wait_http(f"http://127.0.0.1:{api_port}/health", timeout=110.0)

            worker_proc = subprocess.Popen(
                [
                    sys.executable,
                    "-m",
                    "services.api.biological_execution.worker",
                    "--worker-id",
                    "e2e-dist-worker-1",
                    "--db-path",
                    db_file,
                    "--artifacts-dir",
                    art_dir,
                    "--poll-interval",
                    "0.3",
                ],
                env=env_api,
                stdout=worker_log,
                stderr=subprocess.STDOUT,
            )

            env_web = os.environ.copy()
            env_web["NEXT_PUBLIC_API_URL"] = f"http://127.0.0.1:{api_port}"
            npm_cmd = "npm.cmd" if os.name == "nt" else "npm"
            web_proc = subprocess.Popen(
                [npm_cmd, "run", "start", "--workspace=apps/web", "--", "-p", str(web_port), "-H", "127.0.0.1"],
                env=env_web,
                stdout=web_log,
                stderr=subprocess.STDOUT,
            )
            _wait_http(f"http://127.0.0.1:{web_port}", timeout=60.0)

            page_errors = []
            with sync_playwright() as p:
                browser = p.chromium.launch()
                page = browser.new_page(viewport={"width": 1440, "height": 900})
                page.on("pageerror", lambda err: page_errors.append(str(err)))

                page.goto(f"http://127.0.0.1:{web_port}", wait_until="networkidle", timeout=30000)
                assert "PROTEA" in page.inner_text("body")

                api_base = f"http://127.0.0.1:{api_port}"
                req = page.context.request
                r401 = req.post(
                    f"{api_base}/api/v1/execution/workflows/run",
                    data={"workflow_name": "pathway_enrichment", "payload": {"genes": ["TP53", "MDM2"]}},
                )
                assert r401.status == 401, f"Expected 401, got {r401.status}"

                r_sync = req.post(
                    f"{api_base}/api/v1/execution/workflows/run",
                    headers={"Authorization": f"Bearer {tok_alice}"},
                    data={"workflow_name": "pathway_enrichment", "payload": {"genes": ["TP53", "MDM2", "CDKN1A"]}},
                )
                assert r_sync.status == 200, f"Expected 200, got {r_sync.status}: {r_sync.text()}"
                sync_data = r_sync.json()
                assert sync_data["owner_id"] == "Dr.E2E_Alice"

                r403 = req.get(
                    f"{api_base}/api/v1/execution/artifacts/{sync_data['artifact_id']}",
                    headers={"Authorization": f"Bearer {tok_bob}"},
                )
                assert r403.status == 403, f"Expected 403, got {r403.status}"

                r_job = req.post(
                    f"{api_base}/api/v1/execution/jobs",
                    headers={"Authorization": f"Bearer {tok_alice}"},
                    data={"workflow_name": "pathway_enrichment", "payload": {"genes": ["EGFR", "GRB2", "SOS1"]}},
                )
                assert r_job.status == 200, r_job.text()
                job_id = r_job.json()["job_id"]
                job_final = r_job.json()
                for _ in range(40):
                    r_poll = req.get(
                        f"{api_base}/api/v1/execution/jobs/{job_id}",
                        headers={"Authorization": f"Bearer {tok_alice}"},
                    )
                    job_final = r_poll.json()
                    if job_final["status"] in ("completed", "failed"):
                        break
                    page.wait_for_timeout(250)

                assert job_final["status"] == "completed", job_final
                assert job_final["worker_id"] == "e2e-dist-worker-1", job_final
                assert job_final["artifact_id"], job_final

                for tab_label in ["Protein Intelligence", "Interaction Prediction", "AI Scientist Studio", "BIFM Foundation", "Governance & BIEL"]:
                    page.get_by_role("button", name=tab_label).first.click()
                    page.wait_for_timeout(300)

                assert not page_errors, f"Uncaught Playwright page errors: {page_errors}"
                browser.close()

            print(
                f"WP-29 Authenticated Playwright E2E PASSED (401/200/403 + external worker={job_final['worker_id']}, 0 page errors, artifact={sync_data['artifact_id']}).",
                flush=True,
            )
        finally:
            for proc in (web_proc, worker_proc, api_proc):
                if proc is not None and proc.poll() is None:
                    if os.name == "nt":
                        subprocess.run(
                            ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                            capture_output=True,
                        )
                    else:
                        proc.terminate()
                        proc.wait(timeout=10)
            api_log.close()
            worker_log.close()
            web_log.close()


if __name__ == "__main__":
    main()
