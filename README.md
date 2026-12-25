# AI Testing Agent — Full Stack (Phase 1 + Phase 2 Execution + Frontend)

Full-stack AI Testing Agent platform containing:
- **Phase 1 backend** (`app/`, port **`8001`**): ingestion, source segmentation, AI flow reconstruction, human review, AI test generation, test review, Excel export, and the **Execution Feedback Loop** bridge.
- **Phase 2 execution backend** (`backend-execution/`, port **`8000`**): Playwright UI runner (single continuous maximized Chromium window), REST API runner, k6 load/performance runner, Security/ZAP runner, HITL handling, evidence storage, reporting, and Before/After run comparison.
- **Frontend** (`frontend/`, Next.js, port **`3000`**): unified UI proxying `/api/*` and `/demo/*` to Phase 1 (`8001`), and `/runs/*`, `/report/*`, `/evidence/*`, `/hitl/*` to Phase 2 (`8000`).

> **Note for Antigravity / AI Agents:** Do **not** read the entire repository just to run this project. Follow the **Quick Start** below directly—just confirm prerequisites, configure the `.env` files with the user's own Vertex AI credentials (never commit or print secrets), and launch the three services in three separate terminals.

---

## Quick Start — Antigravity & Local Setup (Windows PowerShell)

### 1. Three Services, Three Ports

| Service | Folder | Default Port | Start Command |
| --- | --- | --- | --- |
| **Phase 1 Backend** | repo root (`.`) | **`8001`** | `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001` |
| **Phase 2 Execution** | `backend-execution/` | **`8000`** | `.\venv\Scripts\python.exe main.py` |
| **Frontend (Next.js)** | `frontend/` | **`3000`** | `npm run dev -- --port 3000` |

> **Windows tip:** Do **not** leave PowerShell terminals paused by clicking inside them (QuickEdit mode pauses stdout and can hang requests like `GET /api/v1/me` on the frontend's "Checking sign-in…" screen). Press `Enter`/`Esc` or disable QuickEdit if a terminal stops printing.

### 2. One-Time Installation

- **Prerequisites:** Python 3.11+ (developed on 3.12), Node.js 18+, PostgreSQL 14+.
- **Phase 1 (repo root):**
  ```powershell
  python -m venv .venv
  .\.venv\Scripts\python.exe -m pip install --upgrade pip
  .\.venv\Scripts\python.exe -m pip install -e ".[walkthrough]"
  copy .env.example .env
  ```
- **Phase 2 (`backend-execution/`):**
  ```powershell
  Set-Location backend-execution
  python -m venv venv
  .\venv\Scripts\python.exe -m pip install --upgrade pip
  .\venv\Scripts\python.exe -m pip install -r requirements.txt
  .\venv\Scripts\python.exe -m playwright install chromium
  copy .env.example .env
  Set-Location ..
  ```
  *(Note: `backend-execution/` pins Playwright separately from Phase 1, so run `playwright install chromium` inside `backend-execution\venv`.)*
- **Frontend (`frontend/`):**
  ```powershell
  Set-Location frontend
  npm install
  Set-Location ..
  ```

### 3. Configure `.env` Files (Required — Never Commit Secrets)

#### A. Root `.env` (Phase 1 — Vertex AI Configuration)
Copy `.env.example` to `.env`, set `DATABASE_URL` to your local PostgreSQL database (`ai_testing_agent`), set `EXECUTION_MODE=http` and `EXECUTION_BASE_URL=http://127.0.0.1:8000`, and choose **one** Vertex AI authentication mode below:

**Option 1 — Vertex AI API Key (Express Mode, no project/location pinning required):**
```env
LLM_PROVIDER=gemini
GEMINI_USE_VERTEX=true
GEMINI_VERTEX_AUTH=api_key
GEMINI_VERTEX_EXPRESS=true
GEMINI_API_KEY=<YOUR_VERTEX_API_KEY>
GEMINI_PROJECT=
GEMINI_LOCATION=global
```

**Option 2 — Vertex AI API Key (Pinned GCP Project):**
```env
LLM_PROVIDER=gemini
GEMINI_USE_VERTEX=true
GEMINI_VERTEX_AUTH=api_key
GEMINI_VERTEX_EXPRESS=false
GEMINI_API_KEY=<YOUR_VERTEX_API_KEY>
GEMINI_PROJECT=<YOUR_GCP_PROJECT_ID>
GEMINI_LOCATION=global
```

**Option 3 — Vertex AI with ADC (`gcloud auth application-default login`):**
```env
LLM_PROVIDER=gemini
GEMINI_USE_VERTEX=true
GEMINI_VERTEX_AUTH=adc
GEMINI_VERTEX_EXPRESS=false
GEMINI_PROJECT=<YOUR_GCP_PROJECT_ID>
GEMINI_LOCATION=global
```

*(If you instead use a Google AI Studio key from `aistudio.google.com/app/api-keys` — including `AQ...` keys — set `GEMINI_USE_VERTEX=false`, `GEMINI_VERTEX_EXPRESS=false`, and `GEMINI_API_KEY=<YOUR_AI_STUDIO_KEY>`.)*

#### B. `backend-execution\.env` (Phase 2)
Copy `backend-execution\.env.example` to `backend-execution\.env`. Default `PORT=8000` and `CORS_ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000` work out of the box. You can use either the default SQLite URL or point `DATABASE_URL` at a separate PostgreSQL database (e.g., `perigee_execution`).

### 4. Create Phase 1 Database & Run Migrations

```powershell
# Ensure PostgreSQL database `ai_testing_agent` exists, then run:
.\.venv\Scripts\python.exe -m alembic upgrade head
```

### 5. Run All Three Services (3 Separate PowerShell Terminals)

**Terminal 1 — Phase 1 Backend (port 8001):**
```powershell
Set-Location "<repo-root>"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```
*(Restart Terminal 1 whenever you change `.env` or Phase 1 Python code — settings are cached at startup.)*

**Terminal 2 — Phase 2 Execution Backend (port 8000):**
```powershell
Set-Location "<repo-root>\backend-execution"
.\venv\Scripts\python.exe main.py
```

**Terminal 3 — Frontend (port 3000):**
```powershell
Set-Location "<repo-root>\frontend"
npm run dev -- --port 3000
```

### 6. Verify Before Using
- Phase 1: `http://127.0.0.1:8001/health` → `{"status":"ok", ...}`
- Phase 2: `http://127.0.0.1:8000/health` → `200 OK`
- App UI: `http://localhost:3000`

### 7. How the Execution Feedback Loop Works
1. Run tests in Phase 2 (Playwright UI uses a single continuous maximized Chromium window with Back/Forward/Reload controls intact; plus REST API, k6, and Security/ZAP checks).
2. Open **Developer Report** once **all enabled engines** finish.
3. Choose **Failed**, **Passed**, or **Both**, add optional notes, and click **Send to Phase 1 Test Generation** (redacts credentials/tokens, preserves original test cases, step traces, errors, metrics, findings, and screenshots — **zero LLM call on upload**).
4. Open **Test Review** → **`Feedback Loop — Phase 2`** tab.
5. Click **`Generate iteration N tests`** (works **with or without** an approved flow; attaches failure/error screenshots as multimodal context alongside project documents when present, normalizes schema quirks, and saves the next version into PostgreSQL).
6. Review → Approve → Export → Re-run with carried iteration lineage → compare **Before vs. After** in Developer Report (`Fixed`, `Regressed`, `Still Failing`, `Still Passing`, `New`, `Removed` + overall verdict).

**Rules for Antigravity when operating this repo:**
- Never trigger paid/live LLM generation calls automatically without explicit user permission.
- Never commit `.env`, API keys, tokens, passwords, or runtime evidence folders.
- Always restart Phase 1 (`8001`) after modifying `.env` or Python backend code.
- If a Vertex AI key fails with `PERMISSION_DENIED` or `SERVICE_DISABLED`, check `GEMINI_USE_VERTEX`, `GEMINI_VERTEX_EXPRESS`, `GEMINI_PROJECT`, `GEMINI_LOCATION`, and confirm the Vertex AI API (`aiplatform.googleapis.com`) is enabled with `roles/aiplatform.user` on that project.

**Quick Links:**
- **[AI_SETUP_GUIDE.md](AI_SETUP_GUIDE.md)** — Complete setup & run guide for **humans and AI agents** (Playwright, k6, OWASP ZAP, Frontend).
- **[docs/TEST_CASES_50_REPORT.md](docs/TEST_CASES_50_REPORT.md)** — Real-time execution report of **50 test cases** (+ API, k6 CLI, ZAP baseline).
- **[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md)** — Pipeline, module boundaries, traceability contract and version-promotion rule.

---

## Production checklist

These are the settings that differ between a laptop and a shared deployment.
Every one is read by `app/config.py`; the defaults are safe.

| Setting | Default | What it does |
| --- | --- | --- |
| `APP_ENV` | `development` | Anything else turns authentication on and the `/demo` router off. |
| `APP_DEBUG` | `false` | FastAPI debug tracebacks. Development only. |
| `AUTH_REQUIRED` | on unless `APP_ENV=development` | Every route except `/health` and `/api/v1/me` needs `Authorization: Bearer <token>`. |
| `AUTH_TOKENS` | `{}` | JSON map of actor name to the SHA-256 hex digest of that actor's token. Only digests are stored. Approvals and edits are recorded under the authenticated actor. |
| `EXECUTION_SERVICE_TOKEN` | unset | Bearer token sent to the execution service in `EXECUTION_MODE=http`. |
| `MAX_UPLOAD_BYTES` | 50 MB | Uploads above this are refused with 413 before they are read. |
| `MAX_PDF_PAGES`, `MAX_DOCX_UNPACKED_BYTES`, `MAX_AUDIO_SECONDS` | 1000, 200 MB, 7200 | Refused with 422 before parsing or transcription. |
| `LLM_MODEL_PRICES` | built-in card | Per-model INR prices. Startup fails if a configured model has no price. |
| `LLM_STALE_RESERVATION_MINUTES`, `LLM_STALE_RESERVATION_ACTION` | 60, `charge` | Budget reservations left by a crashed call are settled after this long. |
| `EXECUTION_RUN_DEADLINE_SECONDS` | 3600 | No new case starts after this; finished cases are kept and the run is `partial`. |

Operations:

- `python -m app.llm.sweep` settles stale budget reservations (the app also
  does this every few minutes on its own). After upgrading to the migration
  that added `llm_budget_reservations`, run it once with
  `--reset-orphaned-totals` while no calls are in flight.
- List endpoints (`/demo/websites`, `/demo/projects`,
  `/demo/projects/{id}/documents`, `/api/v1/projects/{id}/tests/executions`)
  take `?limit=` (default 200, at most 1000) and `?offset=`, and report the
  full size in the `X-Total-Count` header.
- `tests/test_migration_roundtrip.py` runs every migration up, all the way
  down, up again, and `alembic check`, on a throwaway database.

## Prerequisites

- **Python 3.11+** (developed on 3.12).
- **PostgreSQL 14+** running locally (or reachable via network). This project
  is developed against PostgreSQL 17.
- **Git** (optional, for source control).

## Setup — Windows (PowerShell)

```powershell
# 1. Create and activate a virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Upgrade pip and install the project in editable mode
python -m pip install --upgrade pip
pip install -e .

# 3. Copy the environment template and edit values
copy .env.example .env
# then open .env in your editor and set DATABASE_URL etc.

# 4. Browsers, for execution and the walkthrough recorder
pip install -e ".[walkthrough]"
python -m playwright install chromium firefox webkit
```

## Setup — macOS / Linux (bash)

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
pip install -e .
cp .env.example .env
```

## Run the API

```bash
uvicorn app.main:app --reload --port 8001
```

Then:

```
GET  http://127.0.0.1:8001/health        →  200 {"status":"ok", ...}
GET  http://127.0.0.1:8001/docs          →  interactive OpenAPI docs
```

### Ports — three processes, three ports

**8001, not uvicorn's default 8000.** Three processes make up a local
installation, and two of them are FastAPI apps:

| Port | Process | Started with |
| --- | --- | --- |
| 8001 | Phase 1 API | `.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001` |
| 8000 | Phase 2 execution service | `cd backend-execution && .\venv\Scripts\python.exe main.py` |
| 3000 | Frontend (Next.js) | `cd frontend && npm run dev -- --port 3000` |

The frontend proxies `/api` and `/demo` to `BACKEND_URL` (default `http://127.0.0.1:8001`),
and `/runs`, `/report`, `/evidence`, `/hitl` to `EXECUTION_URL` (default `http://127.0.0.1:8000`,
configured in `frontend/next.config.mjs`). Set `EXECUTION_BASE_URL=http://127.0.0.1:8000` in
root `.env` so Phase 1 points at the execution service.

Running this API on 8000 and leaving `EXECUTION_BASE_URL=http://127.0.0.1:8000`
points execution at *this* process, which answers every other path and so looks
reachable; `app/execution/client.py` turns the resulting 404 into a 503 that
names the setting, but the simpler fix is not to share a port.

## Database migrations

Create the database once, then apply the migrations:

```bash
createdb ai_testing_agent          # or: CREATE DATABASE ai_testing_agent;
alembic upgrade head               # creates the 10 core tables
alembic current                    # -> 0001 (head)
alembic check                      # -> "No new upgrade operations detected."
```

`alembic check` compares `app/models/` against the database and is the drift
guard: it must stay clean.

## Playwright

`playwright` is in the `walkthrough` extra, not the base install, because the
API, ingestion, flow reconstruction, test generation and export all run without
a browser. Two things need it, and both fail loudly rather than quietly when it
is absent:

* `EXECUTION_MODE=local` — the execution endpoints answer **503
  `execution_runner_unavailable`**, never a verdict.
* the test suite — `tests/test_execution_runner_safety.py` imports the runner at
  module scope, so **collection stops** without it. A missing browser is not a
  skipped test here; it is `python -m pytest` exiting 2 before anything runs.

```bash
pip install -e ".[walkthrough]"
python -m playwright install chromium firefox webkit
```

Chromium alone is enough for this backend (the vendored runner launches
Chromium headless and nothing else), but the execution service in
`backend-execution/` drives all three, and both read the same shared browser
cache under `%LOCALAPPDATA%\ms-playwright` (`~/.cache/ms-playwright` on Linux).

**The two installs pin different Playwright versions** — this project allows
`>=1.45,<2.0` and `backend-execution/requirements.txt` pins `==1.63.0` — and
Playwright pins an exact browser revision per version, so `playwright install`
has to be run once in *each* environment. Running it in only one leaves the
other reporting `Executable doesn't exist at ...`.

Confirm what a given environment can actually launch:

```bash
python -c "import os; from playwright.sync_api import sync_playwright;\
 p=sync_playwright().start();\
 print([(b, os.path.exists(getattr(p,b).executable_path)) for b in ('chromium','firefox','webkit')])"
```

The execution service answers the same question over HTTP, per browser, at
`GET /health/ready`.

## Load and security testing (k6, OWASP ZAP)

Both belong to the execution service and are reached through it, not from this
backend. Neither is required: without them a load test falls back to a real
native HTTP generator and a security scan reports `error`, and both say which
engine ran in `engine_mode` — **read that, not just `status`**.

**k6.** A single binary. Put it on `PATH`, *and* beside the execution service's
interpreter (`backend-execution/.venv/Scripts/k6.exe`) — `find_k6_binary()`
looks there too, which is what makes it discoverable by the service whatever
PATH it was launched with.

**OWASP ZAP.** Needs Java 11+. Unzip the cross-platform archive and run the
daemon bound to loopback with an API key, then set `ZAP_API_URL` and
`ZAP_API_KEY` in `backend-execution/.env`; the full command is in
`backend-execution/.env.example`. `ZAP_ALLOW_ACTIVE_SCAN` stays `false` unless
you are authorised to send attack traffic at the target — a baseline scan is
passive.

`GET http://127.0.0.1:8000/health/ready` reports both: `k6_cli` is the resolved
path or `"unavailable"`, and `zap_configured` is a boolean.

## Run the tests

```bash
python -m pytest
```

## Pipeline

```
INPUTS → ADAPTERS → NORMALIZATION → SOURCE SEGMENTS → LLM → FLOW JSON
  → HUMAN REVIEW → APPROVE → TEST GENERATION (QA + unit)
  → HUMAN REVIEW → APPROVE → EXCEL / JSON
```

Every AI-generated claim carries `source_refs` pointing at the segments it came
from.

## Demo walkthrough

`uvicorn app.main:app --reload --port 8001`, then open http://127.0.0.1:8001/docs and use
the **demo** tag: create an application, create a testing scope inside it,
ingest `docs/demo/login.txt`, and read back the persisted segments. Full script
in [docs/DEMO.md](docs/DEMO.md). Set `DEMO_API_ENABLED=false` to hide these
endpoints.

A **project is a testing scope within an application**, not a whole
application: one website can hold "Authentication Screens" and "Checkout and
Payment" as separate projects.

## Supported inputs

PDF, DOCX, **XLSX**, **CSV/TSV**, **HTML**, TXT, Markdown, pasted text,
transcripts (with or without timestamps), walkthrough captures and structured
JSON. Each is handled by an adapter in `app/ingestion/adapters/` and converges
on the same `SourceSegment` representation. Adding a format means adding one
adapter and registering it — nothing else changes.

**Tables and markup keep their structure.** A CSV or spreadsheet row becomes one
*atomic* segment rendered against its own headers
(`Field: Email | Required: Yes | Max length: 254`), so a citation of that one
segment still says which column each value came from; a workbook's rows also
record the sheet they came from. An HTML document yields typed blocks —
headings, paragraphs, list items, table rows and **form fields**, the last
carrying each control's label, name, type and validation attributes, which is
usually the most testable thing a requirements page contains. Scripts, styles
and comments never become content.

**Still deferred:** `SourceType.VIDEO`. The enum value exists, no adapter claims
it, and `tests/test_ingestion_registry.py` pins the refusal so the gap cannot be
closed by accident. Audio *is* supported, through
`app/transcription/gemini.py`, and is the one ingestion path that spends money.

```python
from app.db import session_scope
from app.ingestion import IngestionService, RawInput

with session_scope() as db:
    result = IngestionService().ingest(
        db, project_id=project_id, raw=RawInput.from_path("spec.pdf")
    )
```

## Flow reconstruction

`POST /api/v1/projects/{project_id}/process` turns a project's ingested
segments into a structured flow — screens, elements, actions, business rules
and navigation edges — and stores it as an immutable `FlowVersion`:

```
GET  /api/v1/projects/{project_id}/flow                       → the current flow
GET  /api/v1/projects/{project_id}/flow/versions              → version history
GET  /api/v1/projects/{project_id}/flow/versions/{version_no} → one version
```

Every generated claim must cite the segments it came from, distinguishing
`explicit` from `inferred` (which requires a reason). A flow citing a segment
the project does not own, or leaving a claim unsourced, is **rejected and never
stored**. When output is unusable the service re-asks at most
`FLOW_REPAIR_ATTEMPTS` times (default 1); infrastructure failures are never
retried that way.

Requires an API key for the selected provider in `.env`:

| Provider | Select with | Key | Models |
|---|---|---|---|
| Anthropic (default) | `LLM_PROVIDER=anthropic` | `LLM_API_KEY` (or `ANTHROPIC_API_KEY`) | `LLM_MODEL_FLOW`, `LLM_MODEL_TESTS` |
| Gemini | `LLM_PROVIDER=gemini` | `GEMINI_API_KEY` (Google AI Studio) | `GEMINI_MODEL_FLOW`, `GEMINI_MODEL_TESTS` (default `gemini-3.8-flash`) |
| OpenRouter | `LLM_PROVIDER=openrouter` | `OPENROUTER_API_KEY` | `OPENROUTER_MODEL_FLOW`, `OPENROUTER_MODEL_TESTS` — **no default**; set a `vendor/model` ID that supports structured outputs |

Every provider goes through the same validation: the output is checked
against the `Flow` schema and the traceability rules, and bounded repair
applies whichever provider answered. Each provider reads only its own key.

## Human review and approval

A reviewer edits and approves the flow. No LLM is called, so no API key is
needed:

```
POST /api/v1/projects/{project_id}/flow/versions   → submit an edited flow as a new version
POST /api/v1/projects/{project_id}/flow/approvals  → approved / rejected / changes_requested
GET  /api/v1/projects/{project_id}/flow/approved   → the flow a reviewer approved
```

Edits and verdicts must name the current version; a superseded one is refused
with 409. An edit becomes a new immutable `human_edited` version and may not
silently drop source refs the AI provided. A verdict is appended to
`approval_records` and creates no new version. Approval is refused for a flow
that fails traceability, but a rejection can always be recorded. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md) section 11.

## Segment IDs

Source segments are addressed by a canonical ID:

```
seg_<doc-short-id>_<ordinal>        e.g. seg_7f3a91_0004
```

`doc-short-id` is the first 6 hex characters of the document UUID and `ordinal`
is the zero-based position in that document, zero-padded to 4 digits. IDs are
at most 64 characters and must be globally unique. Build and parse them with
`app/core/ids.py` — never format one by hand.

## Project layout

```
ai-testing-agent/
├── app/
│   ├── main.py        FastAPI app factory + /health
│   ├── config.py      pydantic-settings, reads .env
│   ├── db.py          engine, SessionLocal, Base, get_db, session_scope
│   ├── core/          error hierarchy + canonical segment IDs
│   ├── llm/           LLM seam + Anthropic, Gemini, OpenRouter providers (lazy)
│   ├── ingestion/     input adapters → normalization → source segments
│   ├── flow/          prompt → LLM → traceability → FlowVersion; human review + approval
│   ├── api/v1/        production HTTP routers
│   ├── models/        SQLAlchemy ORM — storage shape
│   └── schemas/       Pydantic contracts — payload shape
├── alembic/
│   ├── env.py
│   ├── script.py.mako
│   └── versions/0001_core_schema.py
├── docs/ARCHITECTURE.md
├── tests/
├── storage/uploads/   local file storage (git-ignored contents)
├── .env.example
├── .gitignore
├── alembic.ini
├── pyproject.toml
└── README.md
```

`app/schemas/` (Pydantic) and `app/models/` (SQLAlchemy) are deliberately
separate and never import each other.

## Environment variables

See `.env.example` for the current set. The `.env` file itself is git-ignored
and must never be committed. Put API keys (`LLM_API_KEY`, `GEMINI_API_KEY`, `OPENROUTER_API_KEY`) there,
never in source or in `.env.example`.
