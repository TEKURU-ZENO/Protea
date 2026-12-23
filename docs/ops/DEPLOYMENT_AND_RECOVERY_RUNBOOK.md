# PROTEA Deployment, Distributed Worker, Security & Recovery Runbook

**Scope:** Production operations for FastAPI API service (`services/api`), standalone BIEL distributed workers (`services/api/biological_execution/worker.py`), PostgreSQL, Redis, MinIO/S3, and authentication/key management.

---

## 1. Distributed Execution Architecture

When `BIEL_EXTERNAL_WORKER=true` is configured on the API deployment, API HTTP workers (`POST /api/v1/execution/jobs`) only validate policy, enforce owner/tenant isolation, write the `QUEUED` row to PostgreSQL (`biel_jobs`), and optionally push a notification onto Redis list `protea:biel:queue`.

Long-running biological workflows execute inside dedicated worker processes:

```bash
PYTHONPATH=. python -m services.api.biological_execution.worker \
  --worker-id "${HOSTNAME}-worker-1" \
  --lease-seconds 120 \
  --poll-interval 1.0
```

Workers perform atomic lease acquisition (`UPDATE ... WHERE status = 'queued'` / `FOR UPDATE SKIP LOCKED`), send periodic heartbeats (`lease_seconds / 3`), verify `policy_gate.validate_artifact`, persist content-addressed artifacts to disk + MinIO/S3, and reclaim expired visibility leases (`reclaim_expired_leases(requeue=True)`).

---

## 2. Database Migrations & Backup / Restore

### Apply Schema Migrations

```bash
alembic upgrade head
```

### PostgreSQL Backup & Restore

```bash
# Backup (consistent snapshot)
pg_dump "$DATABASE_URL" --format=custom --file="backups/protea_$(date +%Y%m%d_%H%M%S).dump"

# Restore to clean target
pg_restore --clean --if-exists --dbname="$DATABASE_URL" backups/protea_latest.dump
alembic upgrade head
```

### MinIO / Artifact Store Sync & Integrity Verification

```bash
# Sync S3/MinIO artifact bucket to cold backup
aws s3 sync s3://protea-artifacts backups/protea-artifacts/
```

Every retrieved `ScientificArtifact` undergoes automatic SHA-256 verification (`ArtifactStore.verify_integrity`) before delivery or lineage replay.

---

## 3. Authentication, Key Rotation & Token Revocation

### Mandatory Production Environment Variables

- `ENVIRONMENT=production` (forces strict Bearer verification across all execution & governance routes and blocks startup if dev fallback secrets are active)
- `BIEL_EXTERNAL_WORKER=true`
- `BIEL_ENABLE_REDIS_QUEUE=true`

### Zero-Downtime HMAC Key Rotation (`kid`)

1. Deploy configuration containing BOTH old and new keys, with `PROTEA_AUTH_ACTIVE_KID` pointing to the new key:
   ```json
   PROTEA_AUTH_KEYS_JSON={"k2026_12":"<32+ char secret>","k2027_01":"<new 32+ char secret>"}
   PROTEA_AUTH_ACTIVE_KID=k2027_01
   ```
2. Wait until TTL of previously issued tokens elapses (`ttl_seconds`, default 3600s).
3. Remove `k2026_12` from `PROTEA_AUTH_KEYS_JSON` cleanly.

### OIDC / JWKS Federation (RS256)

Configure `PROTEA_OIDC_JWKS_URL`, `PROTEA_OIDC_ISSUER`, and `PROTEA_OIDC_AUDIENCE` to accept short-lived RS256 OIDC tokens carrying `sub`, `role` (`researcher | scientific_reviewer | release_engineer | admin`), `tenant_id`, and `jti`.

### Token Revocation

Call `revoke_token(jti, exp)` upon security incidents; revoked `jti` identifiers are rejected with `401 Unauthorized` regardless of remaining token lifetime.

---

## 4. Incident Recovery Procedures

### Crashed Worker / Expired Lease Recovery

1. Healthy distributed workers automatically scan every `max(2, lease_seconds / 2)` seconds and requeue expired `RUNNING` jobs whose `attempts <= max_retries`.
2. Operators can trigger immediate manual reclamation via:
   `POST /api/v1/execution/jobs/reclaim-expired` (requires `release_engineer` or `admin`).
3. Jobs exceeding `max_retries` transition to `FAILED` and emit a permanent record in `biel_dead_letter_jobs` (`GET /api/v1/execution/jobs/dead-letter`).

### Governance Audit Chain Verification

Verify hash-chained tamper evidence on governance transitions at any time:
`GET /api/v1/platform/governance/audit/export` and confirm `chain_intact == true`.
