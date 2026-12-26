# Perigee — Phase 2 Execution & Intelligence Engine

Distributed QA execution backend for Playwright cross-browser UI testing (`chromium`, `firefox`, `webkit`), site topology discovery, automatic Human-in-the-Loop (HITL) authentication pause/resume, REST API contract testing, `k6` load testing, OWASP ZAP security auditing, and consolidated JSON/HTML/PDF reporting.

> **Security & Deployment Boundary:** Application-level user authentication and tenant RBAC are explicitly **deferred** in Phase 2. Live HITL browser sessions, frames, and WebSocket streams are protected by short-lived SHA-256-hashed capability tokens (`hitl_access_token`), while general `/runs`, `/execute/*`, and `/report/*` routes remain unauthenticated. Deploy behind a private gateway/VPN and **never** expose ports directly to untrusted public traffic.

---

## 1. System Architecture & Design Invariants

```mermaid
flowchart LR
    Caller["Phase 1 / UI Client"] -->|"REST + WS (?token / X-HITL-Token)"| API["FastAPI Service (routes/)"]
    API -->|"Enqueue Run + SHA-256 Capability Hash"| DB[("PostgreSQL 16 / SQLite")]
    API <-->|"Pub/Sub Frames & Input Lists"| Redis[("Redis 7 Broker")]
    API -->|"Read Reports & Artifacts"| Store[("Evidence Volume /data/evidence")]

    Worker["Worker Pool (orchestration.worker)"] -->|"Atomic CAS Claim (FOR UPDATE SKIP LOCKED)"| DB
    Worker <-->|"Publish Frames / Pop cmd_id Inputs"| Redis
    Worker -->|"Write Screenshots, Traces, PDF"| Store
    Worker -->|"Spider + Active/Passive Scan"| ZAP["OWASP ZAP Daemon (:8080)"]
    Worker -->|"Chromium / Firefox / WebKit / k6"| Target["Target Application"]
```

- **No False Passes:** Invalid/empty/unsupported steps are rejected pre-execution ([contracts/validator.py](contracts/validator.py)); assertions verify real DOM/network state without raw HTML fallback; native load fallbacks derive status from real `error_rate` and latency thresholds.
- **Playwright Thread Affinity & Container Isolation:** Playwright `sync_api` objects stay strictly on the owning worker thread. API WebSocket/HTTP inputs enqueue onto `HitlTransport` (`RedisHitlTransport` across containers, `InMemoryHitlTransport` locally) and drain on the worker thread.
- **Atomic Worker Leasing:** [db/repository.py](db/repository.py) claims queued runs using transactional compare-and-swap (`UPDATE ... WHERE run_id = :id AND status = 'queued'`) and PostgreSQL `FOR UPDATE SKIP LOCKED` so concurrent worker threads and containers never double-execute the same run.
- **Honest Infrastructure Reporting:** Unreachable targets, `k6` CLI crashes, unreachable ZAP daemons, or missing browser binaries classify as `infrastructure_error` / `incomplete` instead of fabricated passes.

---

## 2. Repository Structure

| Path | Purpose |
| :--- | :--- |
| `main.py`, `config.py` | FastAPI app, correlation middleware, dynamic lifespan worker toggle, `/health/live`, `/health/ready`, `/metrics` (JSON & Prometheus) |
| `core/` | Typed env settings (`settings.py`), JSON logging & secret/OTP/token redaction (`logging_config.py`), SSRF/redirect/path-traversal guards (`security.py`) |
| `contracts/` | Contract v2 Pydantic schemas (`schemas.py`), pre-execution validator (`validator.py`), Brain/v1/legacy payload adapter (`adapter.py`) |
| `db/` & `migrations/` | SQLAlchemy 2.x models (`models.py`), WAL-configured engine (`session.py`), transactional CAS repository (`repository.py`), Alembic migrations `0001`–`0003` |
| `discovery/` | Playwright + `robots.txt` + `sitemap.xml` crawler (`crawler.py`) building URL graphs, redirect chains, and Navigation Timing metrics |
| `hitl/` | Multi-signal DOM/URL/HTTP auth detector (`detector.py`), session controller (`manager.py`), Redis/in-memory Pub/Sub transport & capability tokens (`transport.py`) |
| `orchestration/` | Multi-stage run pipeline (`pipeline.py`) and lease-backed worker daemon (`worker.py`) |
| `routes/` | `/runs`, `/hitl`, `/execute`, and `/report` FastAPI routers |
| `utils/` | Multi-browser Playwright runner, TLS/SSRF-hardened API runner, `k6` CLI runner, OWASP ZAP / cookie audit runner, Unicode PDF/HTML report generator, document parser |
| `storage/` | `EvidenceStore` interface + atomic `LocalVolumeEvidenceStore` (`evidence_store.py`) |
| `scripts/` | Evidence tar.gz backup/restore/cleanup CLI (`backup_restore.py`) and IPv4 Playwright browser installer (`install_playwright_browsers.py`) |
| `k6/load_test.js` | Threshold-driven `k6` script writing JSON performance summaries |

---

## 3. Dependencies (`requirements.txt`)

Runtime dependencies are pinned in [requirements.txt](requirements.txt) (the only file the Docker image installs); test and lint tools in [requirements-dev.txt](requirements-dev.txt):

| Group | Pinned Packages |
| :--- | :--- |
| **API, ASGI & WebSockets** | `fastapi==0.141.1`, `uvicorn==0.53.0`, `websockets==17.4`, `pydantic==2.13.5`, `python-multipart==0.0.32`, `python-dotenv==1.2.3` |
| **Database & Migrations** | `SQLAlchemy==2.1.1`, `alembic==1.20.0`, `psycopg==3.3.6`, `psycopg-binary==3.3.6` |
| **Distributed HITL Broker** | `redis==5.2.1` |
| **Browser & HTTP Execution** | `playwright==1.63.0`, `httpx==0.28.1`, `requests==2.34.2` |
| **Document Parsing & Reports** | `pypdf==6.19.0`, `python-docx==1.2.0`, `defusedxml==0.7.1`, `fpdf2==2.8.9` |
| **Testing & Lint** (`requirements-dev.txt`, not in the production image) | `pytest==9.1.1`, `flake8==7.3.0` |

Additional runtime tools:
- **Playwright browsers:** `chromium`, `firefox`, `webkit`
- **`k6` CLI binary:** `v0.54.0` installed inside Docker (`/usr/local/bin/k6`), or `venv\Scripts\k6.exe` / system `k6` locally (native HTTP fallback runs only if `k6` CLI is absent)
- **PostgreSQL 16, Redis 7, OWASP ZAP:** provisioned automatically in Docker Compose; optional when running locally without Docker

---

## 4. How to Run WITHOUT Docker (Local Native Mode)

Local mode uses SQLite (`./data/perigee.db`), `InMemoryHitlTransport` (`REDIS_URL` empty), local Playwright browsers, and passive HTTP auditing + local `k6.exe` — zero containers required.

### Step 1 — Create virtual environment & install `requirements.txt`

**Windows (PowerShell):**
```powershell
cd backend-execution
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
# For tests and lint as well (never installed in the production image):
.\venv\Scripts\python.exe -m pip install -r requirements-dev.txt
```
*(Use `.\venv\Scripts\python.exe -m pip ...` rather than `pip.exe` on Windows machines enforcing Application Control policies.)*

**Linux / macOS:**
```bash
cd backend-execution
python3 -m venv venv
./venv/bin/python -m pip install --upgrade pip
./venv/bin/python -m pip install -r requirements.txt
./venv/bin/python -m pip install -r requirements-dev.txt   # pytest, flake8 (dev/CI only)
```

### Step 2 — Install Playwright Browsers (`chromium`, `firefox`, `webkit`)

```powershell
# Standard install (all 3 browsers):
.\venv\Scripts\python.exe -m playwright install chromium firefox webkit
```
*(Linux servers also need system shared libs once: `sudo ./venv/bin/playwright install-deps chromium firefox webkit`. On Windows networks where Playwright's Node.js CDN downloader times out, install via `.\venv\Scripts\python.exe scripts\install_playwright_browsers.py` or fetch via `curl.exe -4` from `https://playwright.download.prss.microsoft.com/dbazure/download/playwright/...`.)*

### Step 3 — Configure `.env` for local execution

```powershell
copy .env.example .env
```
Ensure these values in `.env`:
```env
APP_ENV=development
PORT=8000
DATABASE_URL=sqlite:///./data/perigee.db
EVIDENCE_DIR=./evidence
ALLOW_LOCALHOST_TARGETS=true
START_EMBEDDED_WORKER=true
REDIS_URL=
HITL_ENABLED=true
HITL_TIMEOUT_SECONDS=300
HITL_TOKEN_TTL_SECONDS=900
```

### Step 4 — Apply Database Migrations & Start Server

**Option A — Single Process (API + Embedded Worker in one terminal):**
```powershell
cd backend-execution
.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe main.py
```

**Option B — Separated API & Worker Processes locally (2 terminals sharing SQLite + optional Redis):**
```powershell
# Terminal 1 (API only):
cd backend-execution
$env:START_EMBEDDED_WORKER="false"
.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe main.py

# Terminal 2 (Worker process):
cd backend-execution
.\venv\Scripts\python.exe -m orchestration.worker
```

Verify readiness cleanly:
```powershell
curl.exe http://localhost:8000/health/ready
# Open Swagger UI in browser: http://localhost:8000/docs
```

---

## 5. How to Run WITH Docker Compose (Production Multi-Container Topology)

[docker-compose.yml](docker-compose.yml) runs 6 isolated services on `perigee_net`:
1. **`postgres`** (`postgres:16-alpine`) — persistent PostgreSQL database (`perigee_pgdata`)
2. **`redis`** (`redis:7-alpine`) — live HITL Pub/Sub and command broker (`REDIS_URL=redis://redis:6379/0`)
3. **`zap`** (`ghcr.io/zaproxy/zaproxy:stable`) — OWASP ZAP daemon secured with `ZAP_API_KEY`
4. **`migrate`** — one-shot `alembic upgrade head` container (`service_completed_successfully` gate)
5. **`api`** — FastAPI HTTP/WebSocket server on `:8000` (`START_EMBEDDED_WORKER=false`)
6. **`worker`** — dedicated `python -m orchestration.worker` container with `k6` `0.54.0` + Chromium/Firefox/WebKit in `/ms-playwright`

```powershell
cd backend-execution
copy .env.example .env

# Generate a strong random secret for ZAP_API_KEY and POSTGRES_PASSWORD:
.\venv\Scripts\python.exe -c "import secrets; print(secrets.token_urlsafe(24))"
# Edit .env with strong POSTGRES_PASSWORD, ZAP_API_KEY, API_TOKENS and ALLOWED_TARGET_HOSTS.
# Compose refuses to start while POSTGRES_PASSWORD, ZAP_API_KEY or API_TOKENS is unset.

docker compose up -d --build
```

Verify containers, readiness, and logs:
```powershell
docker compose ps
curl.exe http://localhost:8000/health/ready
docker compose logs -f api worker
docker compose down    # Stop containers (preserves pgdata & evidence volumes)
```

> **Windows Docker Desktop Disk Note:** Docker Desktop stores its WSL2 `ext4.vhdx` virtual disk on `C:` by default. Ensure at least **6–8 GB free** on the Docker disk drive (or relocate **Docker Desktop -> Settings -> Resources -> Advanced -> Disk image location** to a secondary drive like `D:\Docker`) to avoid `Errno 30: Read-only file system` during multi-browser image builds.

---

## 6. Authentication

Every route requires `Authorization: Bearer <token>` when `AUTH_REQUIRED` is on, except
`GET /health`, `/health/live`, `/health/ready` and the human-in-the-loop routes
(`/hitl/*`, `GET /runs/{run_id}/hitl`), which use the run's own HITL token in the
`X-HITL-Token` header (the person solving a CAPTCHA has no API token). This covers
`/metrics`, `/evidence/*` downloads, `/report/*`, `/execute/*` and `/runs/*`. A missing or
wrong token is a JSON `401`.

- `API_TOKENS` — comma-separated **SHA-256 hex digests** of the accepted tokens; the
  tokens themselves are never configured. Compute a digest with
  `python -c "import hashlib;print(hashlib.sha256(b'TOKEN').hexdigest())"`.
- `AUTH_REQUIRED` — defaults to `true` when `APP_ENV` (or `ENV`) is `production`, `false`
  otherwise; an explicit value wins. In production with `AUTH_REQUIRED=true` and no
  `API_TOKENS`, the service refuses to start.
- The main application sends its `EXECUTION_SERVICE_TOKEN` as the bearer token; put that
  token's digest in `API_TOKENS`.

## 7. Multi-Browser Execution & HITL Usage

### User Browser Selection (`chromium`, `firefox`, `webkit`, `"all"`)
- `POST /runs` (and the deprecated `POST /execute-tests`, `POST /execute/full`, which now only enqueue the same run):
  - Single engine: `{"app_url": "...", "browser": "firefox", ...}`
  - Multiple engines: `{"app_url": "...", "browsers": ["chromium", "firefox", "webkit"], ...}` or `{"browsers": ["all"]}`
- `POST /execute/functional`:
  - `{"test_id": "UI-01", "browser": "webkit", ...}` (HTTP `422` on invalid browser)
  - Synchronous and without a HITL channel: if the target shows a login, OTP or CAPTCHA the
    test fails at once with `failure_classification: "auth_failure"` and
    `blocked_reason: "auth_required"` instead of waiting for a human. Use `POST /runs` when
    a person may need to complete a challenge.

### End-to-End Async + HITL API Walkthrough
```powershell
# 1. Start a run (save hitl_access_token returned once in the response):
curl.exe -X POST http://localhost:8000/runs -H "Authorization: Bearer <api_token>" -H "Content-Type: application/json" -d "{\"app_url\":\"http://127.0.0.1:3000\",\"browsers\":[\"chromium\",\"firefox\",\"webkit\"],\"tests\":[]}"

# 2. Poll run status:
curl.exe -H "Authorization: Bearer <api_token>" http://localhost:8000/runs/<run_id>

# 3. If status is awaiting_human, inspect active HITL session (requires token):
curl.exe -H "X-HITL-Token: <hitl_access_token>" http://localhost:8000/runs/<run_id>/hitl

# 4. Get a one-time viewer link (valid 60 s, usable once) and open it in a browser
#    (auto-resumes on valid verification). The HITL token itself never goes in a URL:
curl.exe -X POST -H "X-HITL-Token: <hitl_access_token>" http://localhost:8000/hitl/<session_id>/viewer-ticket
#    -> {"viewer_url": "/hitl/<session_id>/viewer?ticket=..."}

# 5. Fetch final consolidated report (JSON / HTML / PDF):
curl.exe -H "Authorization: Bearer <api_token>" http://localhost:8000/runs/<run_id>/report
# Artifacts served under: http://localhost:8000/evidence/runs/<run_id>/report.pdf
```

### HITL Reliability & Capability Security Guarantees
- `_pause_for_human_verification` transitions to `verified_resuming` (`resumed=False`) when verification passes, and promotes via `_confirm_hitl_resumed` to `status="resumed"` (`resumed=True`) **only after** Playwright continues executing post-HITL steps or assertions (`resume_failed` otherwise).
- All `/runs/{run_id}/hitl` and `/hitl/*` HTTP + WebSocket routes verify `X-HITL-Token` or `Authorization: Bearer` via constant-time `hmac.compare_digest` against SHA-256 digests (`401`/`403` HTTP, `4401`/`4403` WS). Tokens in `?token=` query strings are not accepted (they end up in access logs). The browser viewer page and its WebSocket, which cannot send headers, use one-time `?ticket=` values (60 s) issued by `POST /hitl/{session_id}/viewer-ticket`.
- A run's HITL token expires `HITL_TOKEN_TTL_SECONDS` after the run is created; each HITL pause extends it to the pause timeout plus that TTL.
- `auth.storage_state` takes Playwright storage-state **content**. `auth.storage_state_path` is accepted only as a file name inside the server's `STORAGE_STATE_DIR`; other paths are refused without being looked up.
- `cmd_id` sets deduplicate replayed WS/HTTP inputs across reconnects; auth headers, OTPs, cookies, and trace frames are suppressed during HITL pause.

---

## 8. Primary API Endpoints & Environment Variables

| Method & Path | Purpose |
| :--- | :--- |
| `POST /runs` | Enqueue async run (`202 Accepted`); returns `run_id` + one-time `hitl_access_token` |
| `GET /runs` / `GET /runs/{run_id}` | List runs or inspect engine/HITL statuses and progress |
| `GET /runs/{run_id}/report` | Fetch consolidated JSON report |
| `POST /runs/{run_id}/cancel` / `/retry` | Cancel (DB + Redis propagation) or re-queue failed/interrupted run |
| `GET /runs/{run_id}/hitl` | List HITL sessions for a run (`X-HITL-Token` required) |
| `GET /hitl/{session_id}` / `/frame` / `/viewer` / `POST /input` / `WS /stream` | Capability-protected live browser viewer, PNG frames, and interactive control |
| `POST /execute-tests` / `POST /execute/full` | **Deprecated**: enqueue the same async run as `POST /runs` (`202`, with a deprecation message); the pipeline no longer runs inside the request |
| `POST /hitl/{session_id}/viewer-ticket` | Exchange the HITL token (header) for a one-time viewer link |
| `POST /execute/functional` / `/api` / `/load` | Direct Playwright, REST API, or `k6` load execution |
| `POST /validate-tests` / `/crawl-site` / `/parse-document` / `/parse-text` | Dry-run validation, site discovery graph, and spec parsing |
| `GET /report/` / `/latest` / `/{filename}` & `/evidence/...` | Traversal-safe report & artifact access |
| `GET /health/live` / `/health/ready` / `/metrics` | Liveness, readiness (`database`, `hitl_transport`, `k6_cli`, `browsers`), JSON & Prometheus metrics |

| Variable | Default (`dev` / Docker) | Purpose |
| :--- | :--- | :--- |
| `APP_ENV` / `PORT` / `LOG_LEVEL` | `development` / `8000` / `INFO` | Runtime profile, listen port, structured JSON log level |
| `DATABASE_URL` | `sqlite:///./data/perigee.db` | SQLAlchemy DB URL (`postgresql+psycopg://...` in Docker) |
| `REDIS_URL` | *(empty)* / `redis://redis:6379/0` | Switches `HitlTransport` from local RAM to distributed Redis |
| `EVIDENCE_DIR` / `EVIDENCE_RETENTION_DAYS` | `./evidence` / `30` | Artifact root directory and retention policy |
| `CORS_ALLOWED_ORIGINS` | `http://localhost:3000,http://127.0.0.1:3000` | Allowed CORS origins |
| `ALLOW_LOCALHOST_TARGETS` / `ALLOWED_TARGET_HOSTS` | `true` (`false` prod) / *(empty)* | SSRF/target scope allowlist |
| `DEFAULT_VERIFY_TLS` | `true` | Enforce TLS certificate verification |
| `START_EMBEDDED_WORKER` / `WORKER_CONCURRENCY` / `BROWSER_WORKERS` | `true` (`false` Docker API) / `2` / `3` | Embedded worker toggle and thread pool sizing |
| `JOB_LEASE_SECONDS` / `MAX_JOB_RETRIES` | `600` / `2` | Worker lease timeout and crash-recovery retry limit |
| `ZAP_API_URL` / `ZAP_API_KEY` / `ZAP_ALLOW_ACTIVE_SCAN` | `http://zap:8080` / *secret* / `false` | OWASP ZAP daemon connection and active-scan safety gate |
| `HITL_ENABLED` / `HITL_TIMEOUT_SECONDS` / `HITL_TOKEN_TTL_SECONDS` | `true` / `300` / `900` | HITL pause enablement, wait timeout, and Redis/run-token TTL |
| `AUTH_REQUIRED` / `API_TOKENS` | `false` (`true` in production) / *(empty)* | Bearer-token auth; SHA-256 hex digests of accepted tokens (see section 6) |
| `STORAGE_STATE_DIR` | *(empty)* | Server directory a request may name a storage-state file in; empty = content only |

---

## 9. Backup, Restore & Verification Suite

```powershell
cd backend-execution

# Backup / Restore / Retention
.\venv\Scripts\python.exe scripts\backup_restore.py backup --output .\backups\evidence_backup.tar.gz
.\venv\Scripts\python.exe scripts\backup_restore.py restore --archive .\backups\evidence_backup.tar.gz
.\venv\Scripts\python.exe scripts\backup_restore.py cleanup --days 30

# Schema migration check + syntax lint
.\venv\Scripts\python.exe -m alembic upgrade head
.\venv\Scripts\python.exe -m flake8 --select=E9,F63,F7,F82 --exclude=venv,.git,__pycache__ .

# Full offline test suite (unit, adapter, Playwright, HITL, distributed Redis, k6/ZAP mocks, reports)
.\venv\Scripts\python.exe -m pytest -m "not live_network" -v

# Everything, as CI runs it (needs internet for the live_network tests)
.\venv\Scripts\python.exe -m pytest tests -v

# Distributed cross-process HITL, capability security & 3-browser matrix
.\venv\Scripts\python.exe -m pytest tests\test_hitl_workflow.py tests\test_distributed_hitl.py -v
```

*(External target tests in `test_api_runner.py`, `test_execution.py`, `test_crawler_and_parser.py`, and `test_runners.py` are marked `@pytest.mark.live_network`; CI runs every test file, these included.)*
