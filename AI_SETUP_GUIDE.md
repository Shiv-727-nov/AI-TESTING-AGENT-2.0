# AI-Testing-Agent 2.0 — Setup & Run Guide (Human + AI Agent Friendly)

This guide is designed so **anyone** (human developers or AI coding agents) can clone this repository, start all real execution engines (**Playwright**, **k6**, **OWASP ZAP**, **API tests**), and verify real-time results with **zero hardcoded or mock data**.

---

## Architecture & Default Ports

| Service | Folder | Default Port | Health Endpoint | Purpose |
| --- | --- | ---: | --- | --- |
| **Execution Backend** | `backend-execution/` | `8000` | `GET http://127.0.0.1:8000/health/ready` | Runs Playwright, API tests, k6 load tests, and OWASP ZAP scans |
| **Frontend (Next.js)** | `frontend/` | `3000` | `http://127.0.0.1:3000/` | Live UI that proxies `/runs*`, `/health*`, `/evidence*` to `EXECUTION_URL` |
| **OWASP ZAP Daemon** | External (Java) | `8080` | `GET http://127.0.0.1:8080/JSON/core/view/version/` | Real security baseline scanning (`zap_baseline`) |
| **Phase 1 Backend (Optional)** | `app/` | `8001` | `GET http://127.0.0.1:8001/health` | Ingestion, flow reconstruction, AI test generation (requires PostgreSQL) |

> **Important:** The Next.js proxy in `frontend/next.config.mjs` defaults `EXECUTION_URL` to `http://127.0.0.1:8000`.

---

## Prerequisites

1. **Python 3.11+** (tested on Python 3.12)
2. **Node.js 18+** and `npm`
3. **Playwright Browsers** (`chromium`, `firefox`, `webkit`)
4. **k6 CLI** (`k6.exe` on Windows or `k6` on macOS/Linux)
   - Either on system `PATH`, **or** placed inside `backend-execution/venv/Scripts/k6.exe` (Windows) so the service always finds it regardless of `PATH`.
5. **Java 11+ (JRE/JDK)** and **OWASP ZAP 2.16.1+** (cross-platform zip from `https://github.com/zaproxy/zaproxy/releases`)

---

## Quick Start — Windows (PowerShell)

### 1. Start OWASP ZAP Daemon (`:8080`)

Generate a random API key (save it for step 2):

```powershell
python -c "import secrets; print(secrets.token_urlsafe(24))"
```

Start ZAP daemon (adjust path to where you unzipped ZAP):

```powershell
java -Xmx512m -jar E:\tools\zap\ZAP_2.16.1\zap-2.16.1.jar `
  -daemon -dir E:\tools\zap-home `
  -host 127.0.0.1 -port 8080 `
  -config api.key=<YOUR_ZAP_API_KEY> `
  -config api.addrs.addr.name=.* `
  -config api.addrs.addr.regex=true
```

Verify ZAP is ready:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8080/JSON/core/view/version/" -Headers @{ "X-ZAP-API-Key" = "<YOUR_ZAP_API_KEY>" }
```

Expected output: `{"version": "2.16.1"}`

### 2. Configure & Start Execution Backend (`:8000`)

```powershell
cd backend-execution
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m playwright install chromium firefox webkit
Copy-Item .env.example .env
```

Edit `backend-execution/.env` (never commit `.env`):

```env
APP_ENV=development
PORT=8000
ALLOW_LOCALHOST_TARGETS=true
AUTH_REQUIRED=false
ZAP_API_URL=http://127.0.0.1:8080
ZAP_API_KEY=<YOUR_ZAP_API_KEY>
ZAP_ALLOW_ACTIVE_SCAN=false
```

Start the execution backend:

```powershell
python main.py
```

Verify all engines are ready:

```powershell
Invoke-RestMethod -Uri "http://127.0.0.1:8000/health/ready" | ConvertTo-Json -Depth 4
```

Confirm these fields in the response:
- `"status": "ready"`
- `"database": true`
- `"worker_pool_running": true`
- `"k6_cli"`: points to a real `k6.exe` path
- `"browsers.chromium": true`
- `"zap_configured": true`

### 3. Start Frontend (`:3000`)

In a new terminal:

```powershell
cd frontend
npm install
npm run dev -- --port 3000
```

Open:
- `http://127.0.0.1:3000/` — landing / mode selection
- `http://127.0.0.1:3000/projects/phase2-local/execution-setup` — standalone Phase 2 execution setup
- `http://127.0.0.1:3000/projects/phase2-local/execution` — live execution monitor (real-time polling)
- `http://127.0.0.1:3000/projects/phase2-local/report` — full real-time report

Run frontend unit tests:

```powershell
npm test
```

---

## Quick Start — macOS / Linux (bash)

```bash
# 1. Start ZAP daemon
java -Xmx512m -jar /path/to/ZAP_2.16.1/zap-2.16.1.jar \
  -daemon -dir /path/to/zap-home \
  -host 127.0.0.1 -port 8080 \
  -config api.key="<YOUR_ZAP_API_KEY>" \
  -config api.addrs.addr.name=127.0.0.1

# 2. Backend execution
cd backend-execution
python3 -m venv venv && source venv/bin/activate
pip install -r requirements.txt
python -m playwright install chromium firefox webkit
cp .env.example .env
# Set ZAP_API_URL=http://127.0.0.1:8080 and ZAP_API_KEY=<YOUR_ZAP_API_KEY>
python main.py

# 3. Frontend (new terminal)
cd frontend
npm install
npm run dev -- --port 3000
```

---

## AI Agent Operating Instructions (Machine-Readable Checklist)

When an AI coding agent is asked to start, verify, or run this project:

1. **Check running services first** (do not kill healthy processes unnecessarily):
   - Backend: `GET http://127.0.0.1:8000/health/ready` → must return `status: "ready"`.
   - Frontend: `GET http://127.0.0.1:3000/` → must return HTTP `200`.
   - ZAP: `GET http://127.0.0.1:8080/JSON/core/view/version/` with `X-ZAP-API-Key` header → must return `version`.
2. **Never use mock or hardcoded data:**
   - Do **not** fabricate test pass/fail results.
   - A failed test MUST display `failed` in both backend JSON and frontend UI.
   - Always inspect `engine_mode` for k6 (`k6_cli`) and ZAP (`zap_baseline`).
3. **Avoid dumping huge raw JSON into context:**
   - `GET /runs/{run_id}` and `GET /runs/{run_id}/report` can be very large (especially with 50+ Playwright tests and ZAP findings).
   - Always summarize fields (`status`, `stage`, `error_summary`, `engines[].summary`, `summary`) or write the response to a scratch file and parse with Python.
4. **Verify results after any run:**
   - Check `GET /runs/{run_id}` until `status` is `completed`, `partial`, or `failed`.
   - Check `GET /runs/{run_id}/report` for:
     - `summary.playwright_tests_run`, `playwright_tests_passed`, `playwright_tests_failed`
     - `summary.api_tests_run`, `api_tests_passed`, `api_tests_failed`
     - `summary.k6_status`, `k6_engine_mode`, `k6_avg_response_time`, `k6_p95_response_time`
     - `summary.zap_status`, `zap_engine_mode`, `zap_findings_count`
5. **Run frontend tests after frontend changes:**
   - `cd frontend && npm test` (must pass 100%).

---

## Troubleshooting

| Problem | Root Cause | Fix |
| --- | --- | --- |
| Frontend cannot reach backend (`NetworkError` / `404`) | `EXECUTION_URL` pointed to port `8010` instead of `8000` | Check `frontend/next.config.mjs` (defaults to `http://127.0.0.1:8000`) or set `EXECUTION_URL=http://127.0.0.1:8000` |
| `zap_configured: false` in `/health/ready` | `ZAP_API_URL` or `ZAP_API_KEY` missing in `backend-execution/.env` | Set both in `backend-execution/.env` and restart `python main.py` |
| k6 runs in `native_http_fallback` instead of `k6_cli` | `k6` binary not found on `PATH` or in `venv/Scripts/` | Install k6 and place `k6.exe` in `backend-execution/venv/Scripts/` or add to `PATH` |
| Playwright fails with browser executable missing | Browsers not downloaded | Run `python -m playwright install chromium firefox webkit` inside `backend-execution/venv` |
| Sidebar links disabled without a Phase 1 project | Standalone Phase 2 mode | Phase 2 routes (`/execution-setup`, `/execution`, `/report`) are enabled under `/projects/phase2-local/...` |
| `401` redirects user to `/sign-in` on execution page | App JWT was sent to `backend-execution` | Use `executionGet` / `executionPost` from `frontend/src/api/client.ts` (already wired in `executionService.ts`) |

---

## Reference Test Report

See **[docs/TEST_CASES_50_REPORT.md](docs/TEST_CASES_50_REPORT.md)** for the full real-time execution report of **50 Playwright tests + 2 API tests + k6 CLI load test + OWASP ZAP 2.16.1 baseline scan**.
