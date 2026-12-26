# Phase 2 Execution + Phase 1 Feedback Loop (Scoped Share Package)

> **Instructions for Claude (AI Assistant):**
> Do **not** scan the entire codebase just to run or integrate this package. Read this `README.md` once, give the user the exact **Windows PowerShell** commands below when they need to open the **Chromium browser externally** on their desktop, never print or commit `.env` secrets/API keys, and never trigger live paid LLM generation calls without explicit user confirmation.

---

## 1. What Is Included (and Excluded)

This package intentionally contains **only**:
- **Phase 2 Execution Backend** (`backend-execution/`): Playwright UI runner (single maximized Chromium window), REST API runner, k6 load runner, OWASP ZAP passive HTTP audit runner, HITL detector/manager/routes, report generator, and Before/After run comparison.
- **Phase 1 Feedback Loop Backend ONLY**:
  - `app/api/v1/feedback_loop.py`
  - `app/testgen/feedback_loop.py`
  - `tests/test_feedback_loop.py`
- **Phase 2 UI**:
  - `frontend/next.config.mjs` (proxy rewrites: `/runs`, `/report`, `/evidence`, `/hitl`, `/execute-tests` -> `8000`; `/api`, `/demo` -> `8001`)
  - `frontend/src/api/services/executionService.ts`
  - `frontend/src/lib/execution.ts`
  - `frontend/src/app/projects/[projectId]/execution-setup/page.tsx`
  - `frontend/src/app/projects/[projectId]/execution/page.tsx`
  - `frontend/src/app/projects/[projectId]/execution/live/page.tsx`
  - `frontend/src/app/projects/[projectId]/report/page.tsx`
  - `frontend/src/components/execution/LivePlaywrightViewer.tsx`
  - `frontend/src/components/execution/RunComparisonPanel.tsx`
  - `frontend/tests/executionService.test.ts`
- **Phase 1 Feedback Loop UI ONLY**:
  - `frontend/src/api/services/feedbackLoopService.ts`
  - `frontend/src/components/execution/FeedbackLoopPanel.tsx`
  - `frontend/src/components/testing/TestSuiteDownloadPanel.tsx`
  - `frontend/src/lib/testSuiteExport.ts`
  - `frontend/src/components/feedback/ApiErrorPanel.tsx`
  - `frontend/src/app/projects/[projectId]/test-review/page.tsx` *(hosts the `?feedback=` tab; hidden on normal `/test-review` without `?feedback=`)*
- **Verified E2E Report**: `E2E_VERIFICATION_REPORT.pdf` (6 pages, generated directly from real `report.json` files).

**Intentionally excluded:** all unrelated Phase 1 modules, `.env` files, API keys/secrets, virtual environments (`venv/`, `.venv/`), `node_modules/`, SQLite databases (`data/`), and runtime `evidence/` screenshots/logs.

---

## 2. CRITICAL — Open Chromium Browser Externally via Windows PowerShell

If you run `backend-execution\main.py` from a background/non-interactive shell or sandboxed runner (such as a hidden shell inside Claude, WSL, or Docker), the **Chromium browser window will not open externally on your desktop**.

To open the visible **Chromium browser externally**:
1. Press the **Windows key**, type **`PowerShell`**, and open **`Windows PowerShell`** on your normal desktop session (not WSL / bash).
2. Open **3 separate Windows PowerShell windows/tabs** (one per service in Section 3C below).
3. Run `backend-execution\main.py` inside **Windows PowerShell Window 1** so Playwright can launch a visible desktop window.
4. In **Execution Setup** (or in the `POST /runs` JSON body), set **headed / visible browser (`headless: false`)**. `backend-execution/utils/playwright_runner.py` launches Chromium with:
   ```python
   p.chromium.launch(headless=False, args=["--start-maximized"])
   ```
5. **Optional — confirm Chromium opens externally on your desktop right now (PowerShell):**
   ```powershell
   Set-Location "<repo-root>\backend-execution"
   .\venv\Scripts\python.exe -m playwright install chromium
   .\venv\Scripts\python.exe -c "from playwright.sync_api import sync_playwright; p=sync_playwright().start(); b=p.chromium.launch(headless=False, args=['--start-maximized']); pg=b.new_page(); pg.goto('https://example.com'); input('Chromium opened externally. Press Enter to close...'); b.close(); p.stop()"
   ```

> **Windows PowerShell tip:** Do not click inside a running PowerShell window and leave it highlighted (QuickEdit mode pauses stdout and can hang HTTP requests). Press `Enter` or `Esc` if a terminal freezes.

---

## 3. Quick Start (For Claude & Humans — Windows PowerShell)

### A. One-Time Setup (Phase 2 — `backend-execution/`)
```powershell
Set-Location "<repo-root>\backend-execution"
python -m venv venv
.\venv\Scripts\python.exe -m pip install --upgrade pip
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -m playwright install chromium
copy .env.example .env
```
*(In `backend-execution\.env`, default `PORT=8000`, `DATABASE_URL=sqlite:///./data/perigee.db`, and `CORS_ALLOWED_ORIGINS=http://localhost:3000,http://127.0.0.1:3000` work out of the box.)*

### B. Integrating Into an Existing Phase 1 + Frontend Repo
Copy the included `app/`, `tests/`, `backend-execution/`, and `frontend/` files into matching repo-relative paths.

1. In Phase 1 `app/api/v1/__init__.py`, ensure the Feedback Loop router is mounted under `/api/v1`:
   ```python
   from app.api.v1.feedback_loop import router as feedback_loop_router
   api_router.include_router(feedback_loop_router)
   ```
2. Existing Phase 1 modules imported by `app/api/v1/feedback_loop.py` and `app/testgen/feedback_loop.py` (must already exist in the host Phase 1 repo):
   - `app.api.failures`, `app.api.v1.tests.TestGenService`, `app.config.get_settings`, `app.core.auth`, `app.core.authorship`, `app.core.errors`, `app.db.get_db`, `app.flow.approval_service`, `app.llm.base`, `app.llm.context`, `app.models.*`, `app.schemas.testing.TestSuite`, `app.testgen.schemas`, `app.testgen.versioning`.
3. In the host root `.env` (never commit real keys):
   - Set `EXECUTION_MODE=http` and `EXECUTION_BASE_URL=http://127.0.0.1:8000`.
   - Configure your Gemini provider:
     - **Vertex AI Express Mode:** `GEMINI_USE_VERTEX=true`, `GEMINI_VERTEX_AUTH=api_key`, `GEMINI_VERTEX_EXPRESS=true`, `GEMINI_API_KEY=<YOUR_KEY>`, `GEMINI_LOCATION=global`
     - **Google AI Studio key:** `GEMINI_USE_VERTEX=false`, `GEMINI_VERTEX_EXPRESS=false`, `GEMINI_API_KEY=<YOUR_KEY>`

### C. Run All 3 Services (3 Separate Windows PowerShell Windows)

**PowerShell Window 1 — Phase 2 Execution Backend (port 8000 — opens Chromium):**
```powershell
Set-Location "<repo-root>\backend-execution"
.\venv\Scripts\python.exe main.py
```

**PowerShell Window 2 — Phase 1 Backend (port 8001 — Feedback Loop API):**
```powershell
Set-Location "<repo-root>"
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8001
```
*(Restart Window 2 whenever `.env` or Phase 1 Python code changes.)*

**PowerShell Window 3 — Frontend (port 3000):**
```powershell
Set-Location "<repo-root>\frontend"
npm run dev -- --port 3000
```

### D. Verify Health
- Phase 2: `http://127.0.0.1:8000/health`
- Phase 1: `http://127.0.0.1:8001/health`
- UI: `http://localhost:3000`

### E. When Handing This Package to Claude
1. Start `backend-execution` **yourself in a visible Windows PowerShell window** (Window 1 above) so Chromium opens externally on your desktop.
2. Tell Claude: *"Services are running on ports 8000 (Phase 2), 8001 (Phase 1), and 3000 (Frontend). Do not restart Phase 2 in a hidden shell — give me Windows PowerShell commands whenever Chromium needs to open externally."*
3. Safe verification commands Claude can run (no paid LLM calls):
   ```powershell
   # Phase 2 isolated tests
   Set-Location "<repo-root>\backend-execution"
   .\venv\Scripts\python.exe -m pytest tests\test_feedback_loop.py tests\test_k6_and_security_isolated.py tests\test_playwright_isolated.py

   # Phase 1 feedback loop schema tests
   Set-Location "<repo-root>"
   .\.venv\Scripts\python.exe -m pytest tests\test_feedback_loop.py

   # Frontend typecheck, lint, unit tests
   Set-Location "<repo-root>\frontend"
   npm run check
   ```

---

## 4. How the Feedback Loop Works (Phase 2 -> Phase 1 -> Phase 2)

1. **Execute in Phase 2** (Playwright UI + optional REST API, `k6` load, and OWASP ZAP passive HTTP audit).
2. **Send Feedback from Developer Report** (`/report`): choose Failed / Passed / Both + optional notes and send to Phase 1 (`POST /api/v1/projects/{project_id}/feedback-loop/upload`).
   - Redacts credentials/tokens automatically.
   - Preserves original `source_suite_meta`, test steps, errors, metrics, findings, and failure screenshots.
   - **Zero LLM call on upload.**
3. **Open Phase 1 Feedback UI** (`/projects/{project_id}/test-review?feedback=<feedback_id>`):
   - The `Feedback Loop — Phase 2` tab is shown when `?feedback=` is present (hidden on normal `/test-review`).
4. **Generate Iteration N Tests**:
   - Works **with or without** an approved flow.
   - Preserves the **exact original `test_id`** (never appends `-R1`).
   - Instructs Gemini to use exact visible labels (never appends trailing nouns like `option`, `button`, `card`, `field`).
   - Reconstructs exact **`export_schema_version: 1` JSON** (`execution_export_suite`), preserving original parameters, `steps`, `expected`, `authentication`, `test_data`, `metadata`, `execution_readiness`, `developer`, and recomputed `counts`.
   - `TestSuiteDownloadPanel` defaults to **JSON** for Copy/Download when `execution_export_suite` is present.
5. **Re-run & Compare**:
   - Paste or run the regenerated JSON in Execution Setup.
   - `compare_execution_runs` in `backend-execution/utils/feedback_loop.py` reports `fixed`, `regressed`, `still_failing`, `still_passing`, `new`, `removed` — excluding skipped tests from pass/fail counts and pass-rate denominator so it matches `report_generator.py`.

---

## 5. Verified Execution Results (Real Artifacts Only)

All numbers below come directly from persisted `report.json` files (see `E2E_VERIFICATION_REPORT.pdf`):

| Website / Run | Run ID | Playwright Passed | Raw Overall Acc. | k6 (`k6_cli`) | OWASP ZAP (`passive_http_audit`) |
| --- | --- | --- | --- | --- | --- |
| Doctor.insure — Baseline w/ k6+ZAP | `run_1798220231_04b245` | `27/38` | `82.9%` | `passed` (`1,207` reqs, `0.0%` err) | `completed` (`4` findings) |
| Doctor.insure — Iter 1 (38 QA) | `run_1798232263_6e14a8` | `29/38` (`29/34` exec = **85.3%**) | `87.8%` | `skipped` | `skipped` |
| Doctor.insure — Iter 2A (pre-fix) | `run_1798233283_f48e23` | `0/5` | `28.6%` | `skipped` | `skipped` |
| Doctor.insure — Iter 2B (50 VU/60s) | `run_1798257292_5d33f9` | `1/5` | `42.9%` | `failed` (`464` reqs, `33.84%` timeout err) | `completed` (`4` findings) |
| Doctor.insure — Iter 2C (post-HITL fix) | `run_1798259386_ad50b6` | `3/5` (`0` HITL, `0` regressed) | `42.9%`* | `rejected`* | `rejected`* |
| YouTube — Iter 1 (20 QA) | `run_1798259770_b3ea59` | `2/20` (`8` fail, `10` skip) | `14.3%`* | `rejected`* | `rejected`* |
| Domino's — Baseline (50 QA) | `run_1798213858_875974` | `9/50` | `28.8%` | `failed` (`100` reqs, WAF latency) | `completed` (`7` findings) |

- **Doctor.insure Feedback Loop improvement:** `QA-ROLE-002`, `QA-SIGNUP-001`, and `QA-SIGNUP-007` moved from `failed` -> `passed` (`3/5` fixed, `0` regressed, `0` false HITL pauses). Combined effective executable Playwright accuracy: **`29/34 (85.3%) -> 32/34 (94.1%)`**.
- **YouTube false HITL fix:** Scoped `http_401_403` to `is_main_frame` and `http_doc_401_403` to same-origin `document` responses in `hitl/detector.py`; homepage no longer triggers false `auth_gate` pauses.
- *`*` `safety_blocked` note:* An ad-hoc script omitted `safety.authorized=true` & `safety.allow_external=true` in `POST /runs` on Run C and YouTube Iter 1. Always pass those flags (or configure `ALLOWED_TARGET_HOSTS`) when authorized to run external `k6`/`ZAP` scans.

---

## 6. Known Open Items (Transparent List)

- **Screenshot spinner wait (`backend-execution/utils/playwright_runner.py`):** `_wait_for_visual_ready` can capture `02_step_3_after.png` while a loading spinner (e.g. `.chakra-spinner`) is still visible.
- **Plain-text input fallback (`playwright_runner.py`):** `_build_candidate_locators` does not yet try `get_by_placeholder` / `get_by_label` for plain-text non-CSS selectors like `"Enter your phone number"` (`QA-SIGNUP-002`).
- **Radio card click (`QA-SIGNUP-003`):** Step 3 left the radio card unchecked so `Continue` stayed disabled.
- **HITL cancel test timing (`backend-execution/tests/test_hitl_workflow.py`):** Polling window is `18s`, while cold worker startup took `~22s`.
