# PROTEA Security, Operations & Distributed Worker Readiness

**Release Scope:** `protea-v2.0.0-l2-rc1`  
**Audit Coverage:** `WP-31` Security Hardening & `WP-35` Distributed Infrastructure Validation

---

## 1. Authentication, JWT & OIDC/JWKS Architecture (`WP-31`)

- **Single Cryptographic Implementation:** Backend authentication standardizes on `PyJWT[crypto]>=2.8.0,<3.0.0` + `cryptography>=42.0.0` + `httpx>=0.27.0` (`services/api/pyproject.toml`). No `python-jose` dependency remains.
- **OIDC / JWKS (`services/api/core/oidc.py`):**
  - Enforces HTTPS-only JWKS retrieval (optional `PROTEA_OIDC_ALLOW_INSECURE_HTTP_FOR_TESTS` disallowed when `ENVIRONMENT=production`).
  - Validates trusted host allowlist (`PROTEA_OIDC_ALLOWED_HOSTS`), bounded HTTP timeout (`3.0s`), maximum JWKS response size (`262144` bytes), strict algorithm allowlist (`RS256` only — header algorithm confusion / `alg=none` rejected), `iss`, `aud`, `exp`, `sub`, `kid`, and `tenant_id` (`validate_tenant_id`).
  - Returns HTTP `503` explicitly when the external identity provider is unavailable.
- **HMAC Key Rotation & Token Revocation (`services/api/core/security.py`):**
  - Supports zero-downtime multi-key rotation via `PROTEA_AUTH_KEYS_JSON` + `PROTEA_AUTH_ACTIVE_KID`.
  - Development fallback secret `_DEV_FALLBACK_SECRET` is strictly blocked when `ENVIRONMENT=production`.
  - Supports explicit `jti` revocation (`revoke_token`, `is_token_revoked`).
- **Static & Supply-Chain Security:** `bandit -r services/api/ -ll` verified zero High/Medium findings (`0` High, `0` Medium, `0` Low across `services/api/`); `npm audit --audit-level=high` reports `0` high/critical vulnerabilities.

---

## 2. Distributed BIEL Queue, Locking & Crash Recovery (`WP-35`)

- **PostgreSQL Claim Locking (`services/api/biological_execution/jobs/__init__.py`):**
  - External worker processes (`python -m services.api.biological_execution.worker`) claim queued jobs atomically using PostgreSQL `SELECT ... FOR UPDATE SKIP LOCKED` paired with optional Redis list signaling (`protea:biel:queue`).
  - Job submission honors per-job `idempotency_key` deduplication and persists `max_retries`, `owner_id`, `tenant_id`, and `worker_id`.
  - During `WP-35` testing, a nested PostgreSQL transaction inside `fail_job()` was identified and fixed by committing the job row transition cleanly before calling `_record_dead_letter()` into `biel_dead_letter_jobs`.
- **Worker Crash Recovery & Lease Reclamation:**
  - Running workers renew `lease_expires_at` via periodic heartbeats; expired leases are reclaimed safely (`reclaim_expired_leases(requeue=True)`) if `attempts <= max_retries`, otherwise transitioned to terminal `FAILED` + dead-letter record.
- **Content-Addressed Object Storage (`services/api/biological_execution/artifacts/__init__.py`):**
  - Artifacts compute deterministic `art-<digest[:16]>` IDs via `compute_content_sha256` and write S3/MinIO metadata (`Metadata={"payload_digest": digest}`).
  - Setting `BIEL_REQUIRE_OBJECT_STORE=true` disables silent disk fallback and fails fast (`RuntimeError`) whenever S3/MinIO is unreachable or errors on write.
- **Multi-Tenant Access Control:**
  - API execution routes enforce role (`researcher`, `scientific_reviewer`, `release_engineer`, `admin`), owner, and `tenant_id` scoping (`403 Forbidden` across tenants).
- **Prometheus Telemetry (`/metrics` & `services/api/biological_execution/metrics.py`):**
  - Exposes live gauges `biel_jobs_queued_total`, `biel_jobs_running_total`, `biel_dlq_jobs_total`, counters `biel_jobs_submitted_total`, `biel_jobs_completed_total`, `biel_jobs_failed_total`, `biel_job_retries_total`, `biel_lease_expirations_total`, `biel_worker_heartbeats_total`, `biel_artifact_writes_total`, `biel_artifact_bytes_total`, and histograms `biel_job_queue_wait_seconds` and `biel_job_execution_duration_seconds`.

---

## 3. Verified Integration Coverage (`tests/integration/`)

All four live infrastructure integration suites pass under `PROTEA_REQUIRE_LIVE_INFRA=1` against live PostgreSQL 16, Redis 7, and local S3 server (`moto`):

- [`tests/integration/postgres/test_pg_locking_and_idempotency.py`](../../tests/integration/postgres/test_pg_locking_and_idempotency.py)
- [`tests/integration/workers/test_distributed_worker_crash_and_retry.py`](../../tests/integration/workers/test_distributed_worker_crash_and_retry.py)
- [`tests/integration/storage/test_minio_object_store_and_fail_fast.py`](../../tests/integration/storage/test_minio_object_store_and_fail_fast.py)
- [`tests/integration/tenancy/test_multi_tenant_isolation_live_pg.py`](../../tests/integration/tenancy/test_multi_tenant_isolation_live_pg.py)
