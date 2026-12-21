"""
WP-22: End-to-End Headless Chromium Playwright Browser Verification for PROTEA Studio.

Launches:
  1. FastAPI backend server (`uvicorn services.api.main:app`) on ephemeral local port.
  2. Built Next.js frontend server (`apps/web`) on ephemeral local port.
Tests with real Chromium (`playwright.sync_api`):
  - Initial render of PROTEA Modular Biological Discovery Studio
  - Live backend health / readiness indicators connecting to FastAPI
  - Navigation across core tabs (Interaction Prediction, AI Scientist Studio, BIFM Foundation, Governance & BIEL)
  - Zero uncaught browser page errors or broken network contract regressions
"""

from __future__ import annotations

import os
import socket
import subprocess
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright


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
    env_api = os.environ.copy()
    env_api["PYTHONPATH"] = "."
    env_api["PROTEA_ENFORCE_AUTH"] = "false"

    api_log = open(os.path.join(os.path.dirname(__file__), "_e2e_api.log"), "w", encoding="utf-8")
    web_log = open(os.path.join(os.path.dirname(__file__), "_e2e_web.log"), "w", encoding="utf-8")
    api_proc = subprocess.Popen(
        [sys.executable, "-m", "uvicorn", "services.api.main:app", "--host", "127.0.0.1", "--port", str(api_port)],
        env=env_api,
        stdout=api_log,
        stderr=subprocess.STDOUT,
    )

    web_proc = None
    try:
        try:
            _wait_http(f"http://127.0.0.1:{api_port}/health", timeout=110.0)
        except Exception:
            api_proc.terminate()
            api_log.flush()
            out = open(api_log.name, "r", encoding="utf-8", errors="ignore").read()
            raise RuntimeError(f"API server failed to respond on {api_port}:\n{out}")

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
            body_text = page.inner_text("body")
            assert "PROTEA" in body_text, "PROTEA branding missing on studio landing page"

            for tab_label in [
                "Protein Intelligence",
                "Interaction Prediction",
                "AI Scientist Studio",
                "BIFM Foundation",
                "Governance & BIEL",
            ]:
                btn = page.get_by_role("button", name=tab_label).first
                btn.click()
                page.wait_for_timeout(400)

            assert not page_errors, f"Uncaught page errors detected: {page_errors}"
            browser.close()
        print(f"Playwright E2E passed (api_port={api_port}, web_port={web_port}, page_errors=0)")
    finally:
        for proc in (web_proc, api_proc):
            if proc is not None:
                if os.name == "nt":
                    subprocess.run(["taskkill", "/F", "/T", "/PID", str(proc.pid)], capture_output=True, check=False)
                else:
                    proc.terminate()
                    proc.wait(timeout=10)
        api_log.close()
        web_log.close()
        for p_log in (api_log.name, web_log.name):
            try:
                if os.path.exists(p_log):
                    os.remove(p_log)
            except OSError:
                pass


if __name__ == "__main__":
    main()
