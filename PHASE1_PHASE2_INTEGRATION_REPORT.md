# Phase 1 + Phase 2 integration report

**Date:** 2026-12-21 · **Repository:** `ai-testing-agent-manager-phase2-ui/ai-testing-agent`
**Platform verified on:** Windows 11, Python 3.14.7, PostgreSQL 17.11, Node 24.20.0

Labels used below: **[VERIFIED]** checked against a real command's output in this
session · **[BLOCKED]** cannot be checked here and why · **[UNVERIFIED]** not
checked, stated as such.

---

## 0. What was actually wrong

The codebase was not broken. It arrived **unconfigured**: no `.venv`, no `.env`,
no `backend-execution/.env`, no `node_modules`, and no Playwright. Almost
everything reported as "not working" followed from that. Bringing it up then
uncovered seven real defects — a hung browser never killed on Windows, a provider
error field discarded, an execution service that could write into the Phase 1
database, API assertions dropped unevaluated (two of them, including one that
could report a wrong status code as a pass), the one cross-phase contract test
running on nothing, and nine security tests erroring during setup — plus a set of
stale ports and documentation. All are fixed; the configuration work is in §1 and
the defects are in §3-§5 and §7.

Phase 1 is **not** missing or half-integrated. `app/` already carries the whole
pipeline — ingestion, segmentation, flow reconstruction, review, test
generation, review, Excel export — and the frontend already calls all of it.
What this session did was make it runnable, make the Phase 1 ↔ Phase 2 seam
verifiable rather than silently skipped, and fix what that uncovered.

---

## 1. Phase 1 integration changes

### Environment brought up (new files, no code change)

| What | Where | Note |
|---|---|---|
| Python env | `.venv/` | `pip install -e ".[dev]"` + the `walkthrough` extra. Every runtime import resolves on Python 3.14.7 **[VERIFIED]** |
| Configuration | `.env` | Copied from your existing `C:\Users\shiva\OneDrive\Desktop\ai-testing-agent\.env`, whose key set differs from this repo's template by one variable. No key was created, changed or printed |
| Execution service env | `backend-execution/.env` | **New.** See §5.3 — without it this service reads the Phase 1 `.env` and would create its tables inside the Phase 1 PostgreSQL database |
| Browsers | `%LOCALAPPDATA%\ms-playwright` | Chromium, Firefox and WebKit, for both environments |
| Frontend | `frontend/node_modules/` | `npm install` |

`.env` was edited in two places only:

* `EXECUTION_BASE_URL` `:8000` → `:8010`. It pointed at the Phase 1 API's own
  default port, which is the failure `app/execution/client.py` documents: that
  origin answers every other path, so execution looks reachable and every
  dispatch 404s.
* `EXECUTION_ALLOWED_PRIVATE_HOSTS=["127.0.0.1", "localhost"]`, so a local
  fixture can be a target. This **lowers nothing**: the SSRF guard still refuses
  every other private, loopback, link-local and metadata address, and a request
  can never widen the list.

### Code and documentation changes

| File | Change |
|---|---|
| `app/execution/local.py` | Windows process listing and the hung-browser kill — §5.1 |
| `app/llm/gemini.py` | Records the endpoint/auth mode flat, and the provider's own `google.rpc.ErrorInfo` reason code — §3 |
| `app/diagnostics.py` | Allowlists `endpoint`, `auth`, `provider_reason_code`; the `insufficient_permission` remedy now names the real fix for each endpoint — §3 |
| `backend-execution/core/settings.py` | Loads its own `.env` by absolute path — §5.3 |
| `backend-execution/utils/api_runner.py` | An unsupported API assertion is reported rather than skipped, and `status_code` is actually evaluated — §4.4 |
| `backend-execution/tests/test_dev_a_contract_compat.py` | Finds the Phase 1 backend in the integrated layout — §4.1 |
| `backend-execution/requirements-dev.txt` | `pydantic-settings`, so that test can import the Phase 1 reader |
| `tests/test_local_evidence.py` | 9 setup errors → 8 passes and 1 honest skip — §7.2 |
| `tests/test_review_fixes_execution.py` | The cleanup test now runs on Windows instead of skipping |
| `tests/test_diagnostics.py`, `tests/test_llm_gemini.py` | Regression tests pinning the 403 classification, the reason code and the endpoint evidence |
| `backend-execution/tests/test_review_fixes_2.py` | Four offline tests for the API assertion handling of §4.4 |
| `README.md` | Port layout, Playwright setup, why a missing browser stops collection |
| `docs/DEMO.md` | Port `8000` → `8001` |
| `docs/ARCHITECTURE.md` | §1 and §12 corrected — they listed M5, M6 and execution as deferred, and advertised four input formats that have no adapter |

**No duplicate implementation was introduced and no service was rewritten.**

---

## 2. Does Phase 1 work completely?

Stage by stage, against the real codebase and the real database:

| Stage | Status |
|---|---|
| Document and file ingestion | **[VERIFIED]** 8 adapters registered; four of your own PDFs in `Testing-Material/` parse (18–53 blocks, 30k–75k characters) |
| Input normalization | **[VERIFIED]** every adapter converges on `NormalizedDocument` |
| Unified `SourceSegment` | **[VERIFIED]** `CampusOne_UAT_Specification.pdf` → 137 segments, `ParcelPilot…` → 223, with canonical `seg_*` IDs |
| Evidence traceability | **[VERIFIED]** by the suite: `source_refs` are mandatory, `inferred` requires `inference_reason`, and a ref naming a segment outside the prompt's catalogue is refused |
| AI flow reconstruction | **[BLOCKED]** — the Gemini 403 of §3. Everything up to the provider call works; the call itself is refused by Google |
| Structured flow JSON | **[VERIFIED]** offline, with the fake provider |
| Human review / edit / approve (flow) | **[VERIFIED]** offline; 42 approval records and 42 flow versions already in your database |
| AI test-case generation | **[BLOCKED]** — same 403 |
| Structured test JSON | **[VERIFIED]** offline |
| Human review / approve (suite) | **[VERIFIED]**; 30 test-case versions in your database |
| Excel export | **[VERIFIED]** offline (`tests/test_testgen_export.py`) |

**So: Phase 1 is complete in code and blocked at exactly one point — the live
Gemini call.** The blockage is an access decision on Google's side, not a defect
in this application. Nothing about it is a model, schema, prompt, token-ceiling
or budget problem, and §3 proves that rather than assuming it.

The distinction the brief asks for — LLM inference versus extracted fact — is
carried by `confidence: explicit | inferred` plus a mandatory
`inference_reason`, enforced in `app/flow/traceability.py` and
`app/testgen/traceability.py`. Note the project's own caveat, which this report
repeats rather than softens: the gates prove a ref points at a real segment;
whether that segment *supports* the claim is a human-review question.

---

## 3. The Gemini 403 — root cause and resolution

### What the failing run actually was

`flow-telemetry/run_71588232-02fa-4f25-8594-98a266762b27.jsonl` in your
`Desktop\ai-testing-agent` folder is the record of the exact run you reported:

```
purpose     flow_reconstruction_document_screens      status      failed
model       gemini-3-flash-preview                   endpoint    ai_studio
auth        api_key                                  project     null
schema      DocumentFlowDraft (e1b369151700)         segments    16
input/output tokens   null / null                    cost        0.0
```

Two facts settle most of the question. The endpoint was **`ai_studio`**, i.e.
`generativelanguage.googleapis.com`, matching the message you saw; and
`cost 0.0` with null token counts means **nothing was generated and nothing was
billed** — the request never reached a model.

Configuration confirms it **[VERIFIED from resolved `Settings`]**:
`GEMINI_USE_VERTEX=false`, so `resolve_gemini_endpoint` selects AI Studio with
API-key auth. `GEMINI_PROJECT` is empty, so the Vertex path is not merely unused
— it is not configured. There is no mistaken Vertex pathway here: the
application went exactly where it was told to.

### Root cause, from Google's own structured error

With your permission I ran a **ListModels** call — metadata only, not billed, no
generation. It was refused the same way, and the body named the cause:

```
403 PERMISSION_DENIED
reason    API_KEY_SERVICE_BLOCKED
consumer  projects/118508277519
apiName   generativelanguage.googleapis.com
method    google.ai.generativelanguage.v1beta.ModelService.ListModels
```

This is decisive, and more so than the original error:

* **`ListModels` is blocked too**, not just `GenerateContent`. The whole API is
  closed to this key, so the model, the response schema, `minItems`, the
  thinking level, the output ceiling and preview-model availability are all
  ruled out. There is nothing to fix in the request.
* **`API_KEY_SERVICE_BLOCKED`** is Google's reason code for *this API key may
  not call this API* — either the key carries API restrictions that exclude the
  Generative Language API, or that API is not enabled on the key's project.
* **The credential is valid.** Not 401, not `API_KEY_INVALID`. A new key from
  the same project would be refused identically.
* **`consumer: projects/118508277519`** names the account to change — and it is
  the *same project number* that appears in this repository's own record of an
  earlier failure, `Spend cap breached for project: projects/118508277519`
  (quoted in `app/diagnostics.py`). That history is worth checking first.

### Exactly what to change — Google Cloud project `118508277519`

This is an external change; I cannot make it and did not try.

1. **Billing first**, given the recorded spend-cap breach. Console → Billing →
   the account for project `118508277519` → **Budgets & alerts**, and any spend
   cap. A breached cap is the most likely reason an API went from working to
   blocked on this project.
2. **The API.** Console → APIs & Services → **Enabled APIs & services** → enable
   `generativelanguage.googleapis.com` (Generative Language API) on project
   `118508277519`.
3. **The key's restrictions.** Console → APIs & Services → **Credentials** → the
   key held in `GEMINI_API_KEY` → **API restrictions**: either *Don't restrict
   key*, or a list that includes Generative Language API. Also check
   *Application restrictions* is **None** — an HTTP-referrer or IP restriction
   cannot be satisfied by a server-side call.
4. **Org policy**, if this project sits in an organization: confirm
   `constraints/gcp.restrictServiceUsage` does not exclude this service.

**The fastest alternative**, if project `118508277519` is encumbered: create a
fresh key at `aistudio.google.com/apikey` under a different project, which
enables the API on that project for you, and put it in `GEMINI_API_KEY`. No code
change — `GEMINI_USE_VERTEX` stays `false`.

**To move to Vertex instead** you would need `GEMINI_USE_VERTEX=true`,
`GEMINI_PROJECT=<project id>`, `gcloud auth application-default login`, the
`aiplatform.googleapis.com` API enabled, and `roles/aiplatform.user` on the
principal. I did not switch providers or endpoints.

### What I changed in the code, and why

The application's own diagnosis was correct but not actionable, and it was
discarding the one field that made it precise:

* `app/llm/gemini.py` read `error.message` and `fieldViolations` and ignored
  `details[].google.rpc.ErrorInfo.reason`. `API_KEY_SERVICE_BLOCKED` was in the
  body all along; no phrase matched, so the cause fell back to the generic 403.
  It is now captured as `provider_reason_code` — a closed `[A-Z][A-Z0-9_]*`
  token, checked before storage — and kept even for a credential refusal whose
  prose is withheld, which is what distinguishes `API_KEY_INVALID` (new key)
  from `ACCESS_TOKEN_EXPIRED` (re-authenticate).
* The endpoint and auth mode were recorded only inside the nested `request` map,
  which `app/diagnostics.py` withholds wholesale — so a UI-facing 403 could not
  say whether it came from Vertex or AI Studio, and those have different
  remedies. They are now flat and allowlisted.
* `_AUTH_GUIDANCE["insufficient_permission"]` said "grant the calling principal
  access", which has no meaning for an API-key call. It now names the IAM grant
  for Vertex and the API-enablement plus key restrictions for AI Studio, and
  says plainly that replacing the key changes nothing.

The classification itself was **not** changed: `insufficient_permission` is
accurate, and remapping it to `service_disabled` would assert "the API is not
enabled" when the API may be enabled and the key merely restricted.

### Provider configuration consistency **[VERIFIED]**

`GEMINI_MODEL_FLOW`, `GEMINI_MODEL_TESTS` and `GEMINI_MODEL_TRANSCRIPTION` are
all `gemini-3-flash-preview`, and flow reconstruction, test generation and
transcription all build their client through the one
`build_gemini_client`/`resolve_gemini_endpoint` pair. There is no second
credential mechanism and no per-purpose drift. `LLM_MODEL_FLOW` /
`LLM_MODEL_TESTS` still read `claude-opus-5`; that is dead configuration while
`LLM_PROVIDER=gemini`, and each provider reads only its own key.

### The controlled PDF run — prepared, not run

Ingestion and segmentation are proven offline above. The paid half needs your
go-ahead and the access fix. See §10.3 for the exact steps and §8 for the
budget state you should read first.

---

## 4. Phase 2 audit

Phase 2 was **not** rewritten. Findings, worst first.

### 4.1 The one cross-phase contract test was running on nothing — **fixed**

`backend-execution/tests/test_dev_a_contract_compat.py` section 3 is the only
place in the repository that proves compatibility rather than asserting it: it
drives the real Playwright runner and then reads the results through *Phase 1's
own* `CaseResult.read` and `map_result`. It looked for the Phase 1 backend only
at a sibling directory named `ai-testing-agent-step1`, which does not exist in
this integrated layout, so **all six tests skipped**.

Fixed by adding the enclosing repository as the first candidate, and adding
`pydantic-settings` to `requirements-dev.txt` so the import succeeds. Those six
tests now run: **34 passed, 0 skipped** (was 28 passed, 6 skipped) **[VERIFIED]**.

### 4.2 The vendored runner has drifted from the in-repo Phase 2 engine — reported, not changed

`app/execution/runner/playwright_runner.py` (34 KB) and
`backend-execution/utils/playwright_runner.py` (87 KB) are **different
generations of the engine**, not copies:

| | vendored copy in `app/` | in-repo Phase 2 |
|---|---|---|
| size | 34,269 bytes | 87,335 bytes |
| `execute_playwright_test` | takes `evidence_dir` | takes `evidence_store`, HITL, browser type, safety kwargs |
| dependencies | self-contained | `contracts/`, `storage/`, `db/`, `hitl/` |

`test_the_vendored_runner_is_byte_identical_to_the_phase_two_source` looks for a
Phase 2 checkout beside the repository and **skips when none is there**, so the
drift is invisible. The two sibling checkouts on your Desktop
(`ai-testing-agent-devc-execution`, `ai testing execution`) are not byte-identical
to it either.

**I did not re-vendor.** The current engine is not a single file — vendoring it
means vendoring four packages — and the behavioural contract both sides share
(`RUNNER_CONTRACT_VERSION = 2`, failure kinds, `Expected N` labels) is pinned by
`tests/test_execution_runner_safety.py` and, as of §4.1, actually checked
across both. What this means in practice: **`EXECUTION_MODE=local` runs an older
engine than `http` does.** `http` is the default and the production path. If you
want one engine, that is a deliberate piece of work, not a patch.

### 4.3 Ports — **fixed in configuration and docs**

`README.md` and `docs/DEMO.md` told you to start the Phase 1 API on uvicorn's
default `8000`, the frontend proxy defaults to `8001`
(`frontend/next.config.mjs`), and `.env` had `EXECUTION_BASE_URL` on `8000`. So
the documented setup put the Phase 1 API on the execution service's address.
Now: **8001** Phase 1 API, **8010** execution service, **3000** frontend,
documented in `README.md`.

### 4.4 API assertions were being dropped unevaluated — **fixed**

Two related defects in `execute_api_test`, which implemented four assertion
types and fell off the end of the chain for anything else.

**An unsupported type vanished.** I sent a case with a `json_path` assertion: it
came back **`"status": "passed"`** carrying only its status-code check, with
nothing to say the rest had been dropped
**[VERIFIED — reproduced on the live service]**. An unrecognised type is now
reported as `UNSUPPORTED_TEST`, naming it and saying "Nothing was checked for
it" — the rule the Playwright runner already states in its own safety contract.
A genuine assertion failure still outranks it, so a finding about the
application is never overwritten by one about the case.

**`status_code` was one of the dropped types — and the pipeline emits it on
every synthesised API test.** `orchestration/pipeline.py` attaches
`{"type": "status_code", "value": N}` to each API test it generates, and the
runner never implemented it. The unconditional base status-code check happened
to cover it *while the two numbers agreed*; a case declaring
`expected_status: 200` beside an assertion of `404` was reported as **passed**,
because nothing compared them. `status_code` is now evaluated on its own terms.

Finding the second one is what the first fix was for: making the unsupported
case loud turned `test_full_execute_tests_endpoint_against_local_mock` red,
which is how the silently-dropped `status_code` surfaced at all.

### 4.5 Everything else audited

| Area | Finding |
|---|---|
| Execution setup / config | **[VERIFIED]** `PUT`/`GET /execution/config` round-trip; `base_url_override` validated as an origin at save time, not at dispatch |
| Playwright browser execution | **[VERIFIED]** §5 |
| API testing | **[VERIFIED]** real request, real assertions; §4.4 fixed |
| k6 load testing | **[VERIFIED]** present and correct; k6 CLI is **not installed**, and the fallback runs a real native HTTP load test labelled `engine_mode: "native_http_fallback"` rather than faking a k6 result. Read `engine_mode`, not just `status` |
| OWASP ZAP | **[BLOCKED]** no ZAP daemon here. Unreachable ZAP returns `status: "error"` with `INFRASTRUCTURE_ERROR` — never "passed" **[VERIFIED by reading the code and by the test failure in §7.3]** |
| Human-in-the-loop | **[VERIFIED]** all three browsers pass the HITL matrix; a synchronous `/execute/functional` call has no HITL channel and fails fast with `AUTH_FAILURE` instead of hanging |
| Background queue | **[VERIFIED]** §6 |
| Worker heartbeat and recovery | **[VERIFIED]** lease claimed, heartbeat thread at `lease/3`, a separate recovery loop re-queues runs whose worker died — not only at start-up |
| Execution status tracking | **[VERIFIED]** `queued → running/playwright → reporting → completed`, with the worker id recorded |
| Result persistence | **[VERIFIED]** a run survives a re-read; §6 |
| Report generation | **[VERIFIED]** §6 |
| Auth between services | **[VERIFIED]** Phase 1 sends `Authorization: Bearer <EXECUTION_SERVICE_TOKEN>` on every dispatch; the service hashes and compares against `API_TOKENS` digests, exempting only health and the HITL routes (which carry their own capability token). Phase 1 refuses to start with `AUTH_REQUIRED` on and `AUTH_TOKENS` empty; the execution service refuses the same combination in production and otherwise starts and rejects every request, so neither fails open. **Auth is off on both sides in this development configuration, and `EXECUTION_SERVICE_TOKEN` is unset** |
| Frontend ↔ execution API | **[VERIFIED]** every path `executionService.ts` calls exists; `/tests/report` and `/tests/phase2` exist server-side and nothing in the UI calls them |
| Failed ≠ successful | **[VERIFIED]** §6 and §4.4 |

`app/execution/mapping.py` deserves naming: a case is `PASSED` only when the
runner says so **and** a verifying assertion held; a locator problem is
`AUTOMATION_ERROR`, not `FAILED`; an unreadable contract version is
`INCONCLUSIVE`; an undispatched case is `BLOCKED` with its reason. That is the
guarantee the brief asks for, and it was already there.

---

## 5. Why Playwright was failing, and what was fixed

Four distinct causes. The first explains "not working" entirely.

### 5.1 `playwright` was not installed — and it stops the whole test suite

`playwright` lives in the `walkthrough` extra, not the base install, and nothing
had installed it. Two consequences:

* `EXECUTION_MODE=local` → 503 `execution_runner_unavailable`, never a verdict.
  **[UNVERIFIED as an observed response]** — read from `app/execution/runner/__init__.py`,
  where `load_runner` raises `RunnerUnavailable` (`http_status = 503`) rather than
  letting an `ImportError` escape. Playwright was installed before an execution
  request was made in local mode, so the 503 itself was never provoked.
* **[VERIFIED]** `python -m pytest` **exited 2 during collection**:
  `tests/test_execution_runner_safety.py` imports the runner at module scope, so
  one missing package meant zero tests ran. That is almost certainly what "not
  working" looked like.

Fixed by installing `playwright` plus Chromium, Firefox and WebKit in both
environments, and by documenting in `README.md` that a missing browser stops
collection rather than skipping a test.

### 5.2 Firefox and WebKit were missing, for both pinned versions

The browser cache held only `chromium-1243`. The two environments pin different
Playwright versions — this project allows `>=1.45,<2.0` (resolved 1.66.1) and
`backend-execution/requirements.txt` pins `==1.63.0` — and Playwright pins an
exact browser revision per version, so `playwright install` has to run in each.
All six browser builds are now present **[VERIFIED]**.

The version skew is **not fixed**: aligning the pins is a dependency decision
with CI and Docker consequences, and I would not take it unilaterally. It costs
a duplicate browser download, nothing more.

### 5.3 The execution service could have written into the Phase 1 database

`backend-execution/core/settings.py` called bare `load_dotenv()`, which searches
*upward* from the calling module. With no `backend-execution/.env`, it finds the
Phase 1 `.env` one directory up — whose `DATABASE_URL` is the Phase 1
PostgreSQL database. `init_db()` would then create the Perigee tables inside it
and put Phase 1's `alembic check` permanently into drift.

Fixed twice over: `backend-execution/.env` now exists with
`DATABASE_URL=sqlite:///./data/perigee.db`, and `load_dotenv` is given that
file's absolute path so the hazard cannot return if the file is deleted. Real
environment variables still win, so Docker and CI are unaffected.
**[VERIFIED]** the service created `backend-execution/data/perigee.db` and the
Phase 1 database still has its original 16 tables.

### 5.4 Windows: a timed-out case leaked its browser, silently — **fixed**

This is the `/proc` problem in the brief, and it was real.

`app/execution/local.py::_descendants` read `/proc` and returned an empty set
anywhere else. On Windows that made `_stop_case_processes` a **no-op with no log
line**: a case that outlived its timeout returned an environment error while its
Chromium kept running — one leaked browser per hung case, until memory ran out.
`signal.SIGKILL`, which Windows does not define, sat on the unreachable line
below. And the test that would have caught it,
`test_a_timed_out_case_s_browser_is_stopped`, was
`@pytest.mark.skipif(not Path("/proc").is_dir())` — so it always skipped on
Windows, which is how a no-op passed review.

Fixed:

* `_parent_map()` dispatches per platform and returns `None` — not an empty set
  — where no listing exists, so "no children" and "cannot look" stop being the
  same answer.
* A Windows implementation via the `kernel32` ToolHelp snapshot API
  (`CreateToolhelp32Snapshot` / `Process32First` / `Process32Next`) through
  `ctypes`. No new dependency and no subprocess: this runs once per dispatched
  case, so `psutil` would be a runtime dependency for one call and a
  `Get-CimInstance` subprocess would add about a second to every case. The
  snapshot costs milliseconds — **339 processes listed, a spawned child
  correctly identified as a descendant [VERIFIED]**.
* `_KILL_SIGNAL = getattr(signal, "SIGKILL", signal.SIGTERM)`; on Windows
  `os.kill` ignores the signal number and calls `TerminateProcess`, the same
  unconditional stop.
* Where a platform genuinely has no listing, it now **says so in a warning**
  instead of returning quietly.
* The test's skip condition is now "this platform offers no process listing",
  so it **runs and passes on Windows** **[VERIFIED]**.

Nothing was weakened: no browser isolation removed, no security check bypassed,
no timeout relaxed.

### 5.5 Controlled browser verification — all **[VERIFIED]**

| Check | Result |
|---|---|
| Launch, navigate, click, assert, screenshot, clean up — Chromium / Firefox / WebKit, through the live service on 8010 | pass in all three; **3 screenshots** per passing case |
| A deliberately wrong expectation | `failed`, `kind=assertion_failed` — classified as the application disagreeing, not as automation trouble, in all three browsers |
| In-process (`EXECUTION_MODE=local`) against a local HTML fixture | `tests/test_execution_end_to_end.py` + `test_execution_integration.py` + `test_execution_runner_safety.py` → **90 passed, 1 skipped** |
| Timeout handling and process cleanup | pass, now including Windows |
| Leaked browsers after all runs | none |

`backend-execution/scripts/install_playwright_browsers.py` is Linux-only
(`/tmp`, `curl`, `unzip`) and is a Docker-image helper; on Windows use
`python -m playwright install`.

---

## 6. End-to-end verification

### Phase 1 → Phase 2, over HTTP, against a real browser **[VERIFIED]**

Phase 1 API on 8001 in `EXECUTION_MODE=http`, execution service on 8010, project
`70b6ac3b-82e7-4f26-9d53-d2315b28e5e7` ("PHASE 2 DEMO — INTEGRATION STARTS") with
its real approved suite, pointed at a loopback fixture:

```
PUT  /execution/config            200
GET  /execution/readiness         200   tier=execution_ready  ready=true
                                        qa_total 15 · eligible 3 · withheld 12 · developer_unsupported 2
POST /tests/execute               200   run 6689bea3-…  dispatched 3  mode=http  lifecycle=completed
GET  /tests/executions/{run_id}   200   statuses {BLOCKED: 12, AUTOMATION_ERROR: 3}
                                        suite_version_no 1 · flow_version_no 1 · runner_contract_version 2
```

What that establishes, point by point against the brief:

* **IDs and project references** — the run is pinned to suite version 1 and flow
  version 1. (Cross-project isolation is covered by the suite rather than by this
  run: `test_a_developer_report_cannot_read_another_project_s_run`.)
* **Database persistence** — the run is readable back after the request ended.
* **Version consistency** — the *approved* suite was executed, not the newest.
* **Error propagation** — three cases that could not be driven are
  `AUTOMATION_ERROR`; **none is a pass**. Twelve are `BLOCKED` with a reason
  (`readiness needs_information; blocking: missing_locator`) and
  `dispatched: false`. Two developer cases are correctly `unsupported` — a
  browser runner cannot execute a unit test, and it says so instead of failing
  them.
* **Human approval** — execution reads `approved_suite()`; an unapproved project
  has nothing to run.
* **Evidence and traceability** — each dispatched case carries its own
  `source_refs` back to canonical segment IDs, read from the persisted run:
  `QA-PROD-001` → 9 refs, `QA-PROD-003` → 10, `QA-PROD-005` → 10, all
  `seg_4fab22_*`. A case that was never dispatched carries none, which is
  correct — nothing was observed about it.

The project's execution config was **restored to unset** afterwards.

### Phase 2 async queue, worker and report **[VERIFIED]**

```
POST /runs                        202   run_1797800021_233fc8
status transitions                      queued → running/playwright → reporting → completed
worker                                  ASUS-AVI-14624-w1   attempts 1
GET  /runs/{run_id}/report        200
  playwright_tests_run 2 · passed 1 · failed 1 · accuracy 50.0%
  failure_classification_counts {'assertion_failure': 1}
  k6_status skipped (engine_mode disabled) · zap_status skipped (engine_mode disabled)
```

One pass and one deliberate failure, correctly attributed; k6 and ZAP reported
as **skipped**, not as passed.

### What is not verified end-to-end

The **ingestion → reconstruction → generation** half cannot complete while the
403 stands, so the single unbroken document-to-execution run is
**[BLOCKED]**. Both halves are verified against real data on either side of that
one call.

---

## 7. Automated test results

### 7.1 Summary

| Suite | Result |
|---|---|
| Phase 1 — `python -m pytest` | **7922 passed, 25 skipped, 0 failed, 0 errors** — see 7.2 |
| Phase 2 — `pytest` in `backend-execution/` | **127 passed, 0 skipped, 2 failed** (both from absent external tools) — see 7.3 |
| Phase 1 lint — `ruff check app tests` | **All checks passed** |
| Phase 2 lint — `flake8 --select=E9,F63,F7,F82` (its CI gate) | **0** |
| Frontend `npm run typecheck` | clean |
| Frontend `npm run lint` (oxlint) | clean |
| Frontend `npm test` | **144 passed, 0 failed, 0 skipped** |
| Frontend `npm run build` | **succeeded** — 12 routes, 103 kB shared JS |

### 7.2 Phase 1

Before this session: **collection failed, exit 2, zero tests run** (no
`playwright`).

After installing browsers: **7909 passed, 24 skipped, 9 errors**. All nine
errors were one cause — `tests/test_local_evidence.py`'s fixture calls
`os.symlink`, which Windows refuses with `WinError 1314` unless the account
holds `SeCreateSymbolicLinkPrivilege`. The fixture raised during *setup*, so all
nine tests in the module errored, including the six about `..` traversal and the
three about auth and http mode — none of which involve a symlink. One missing
privilege hid eight working checks behind errors that read like defects.

Fixed by probing the privilege once and building the symlink only when it can
be; the single parametrized case that reads it skips with a precise reason. The
guard itself — `is_relative_to` after `resolve()` — is untouched, and the other
five paths still exercise it. That module is now **8 passed, 1 skipped**.

**Final run, after every change in this session:**

```
7922 passed, 25 skipped, 9 warnings in 791.54s (0:13:11)   exit code 0
```

**0 failed, 0 errors.** The 9 warnings are pre-existing and none is in
application code: a Starlette `testclient` deprecation, an Alembic
`path_separator` deprecation, a `SAWarning` about a de-associated transaction in
`tests/conftest.py`, a `PytestCollectionWarning` for the ORM class named
`TestCaseVersion`, a `distinct()` usage warning in a demo test, and an
`HTTP_413_REQUEST_ENTITY_TOO_LARGE` rename.

Of the 25 skips, two are accounted for above: the symlink-escape case (§7.2) and
the vendored-runner byte-identity check (§4.2, no Phase 2 checkout beside the
repository). The remaining 23 are pre-existing opt-in or
environment-conditional skips and were not enumerated individually.

One intermediate run showed a single failure, in
`tests/test_llm_gemini.py::test_sdk_error_details_carry_status_and_context` — it
asserts the error-detail dict exactly, and my `endpoint`/`auth` addition changed
it. The expectation was updated to include them, by the same "also at the top
level" convention the test already documents for `response_schema`. It is green
in the final run.

### 7.3 Phase 2 — `backend-execution/`

**Before this session** (browsers installed, nothing else changed):

```
3 failed, 116 passed, 6 skipped in 852.69s
```

**Final run, after every change in this session:**

```
2 failed, 127 passed, 0 skipped in 210.23s (0:03:30)
```

**Zero skips**, and 11 more tests passing. The movement:

* **+6 passing** — the cross-phase contract tests of §4.1, which had been skipping
  because the Phase 1 backend could not be found. They now drive the real
  Playwright runner and read its results through Phase 1's own `map_result`.
* **+4 passing** — the new API-assertion tests of §4.4.
* **+1 passing** — `test_hitl_browser_engine_matrix[firefox]`, which failed in the
  earlier run and passes now. That failure was load: the Phase 1 suite was driving
  about twenty Chromium processes concurrently at the time. Re-run on its own, all
  three browsers passed, and it has passed in every run since.
* **−1 failing then fixed** — `test_full_execute_tests_endpoint_against_local_mock`
  went red when the §4.4 fix made a dropped assertion loud. That is how the
  `status_code` defect was found; both are fixed and the test is green.

**The two remaining failures are the absent external tools, not defects:**

| Test | Why |
|---|---|
| `tests/test_runners.py::test_zap_runner` | No OWASP ZAP daemon on this machine. The scan correctly returns `status: "error"` / `INFRASTRUCTURE_ERROR`; the test wants `completed` or `warning`. **The runner is behaving correctly — the test has no guard for an absent daemon** |
| `tests/test_production_architecture.py::test_async_runs_endpoint_lifecycle_and_observability` | Asserts `engine_mode == "k6_cli"`. The k6 CLI is not installed, so the run used `native_http_fallback` — a real native HTTP load test, honestly labelled |

Neither assertion was weakened. Installing k6 and running a ZAP daemon would make
both green; `GET /health/ready` reports `k6_cli: "unavailable"` and
`zap_configured: false` so the gap is visible without reading a test.

`flake8 . --select=E9,F63,F7,F82` (this service's own CI gate): **0**.

### 7.4 Classification, as the brief asks

* **Passed** — everything in 7.1 not named below.
* **Failed** — **two, both in Phase 2, and both because an external tool is not
  installed on this machine.** They *fail* rather than skip, because neither test
  guards on the tool's presence:
  * `tests/test_runners.py::test_zap_runner` — no OWASP ZAP daemon, so the scan
    returns `status: "error"` and the test wants `completed` or `warning`.
  * `tests/test_production_architecture.py::test_async_runs_endpoint_lifecycle_and_observability`
    — asserts `engine_mode == "k6_cli"`; the k6 CLI is absent, so the run uses
    `native_http_fallback`.

  Both are honest reports of an absent tool, not defects. If you want a clean
  Phase 2 suite here, install k6 and run a ZAP daemon; I did not weaken either
  assertion to make them pass.
* **Skipped** — the symlink-escape case (§7.2) and, in Phase 1, 24 pre-existing
  environment-conditional skips. Phase 2 now has **none**: the six that were
  skipping are the cross-phase contract tests of §4.1.
* **Blocked by a missing credential** — all live Gemini work (§3). Nothing else
  needed a credential.
* **Verified manually rather than automatically** — the three-browser smoke
  through the live service, the API-assertion reproduction, the Phase 1 → Phase 2
  HTTP dispatch, the async queue and report, and the Gemini ListModels probe. The
  scripts are in this session's scratchpad and are named in §10.5.
* **Not verified** — OCR, video/XLSX/CSV/HTML inputs (no adapters),
  `documents.storage_path` (never written), Redis-backed HITL transport (memory
  backend used here), and any claim about Google Cloud billing, which only
  Google's invoice can settle.

---

## 8. Remaining blockers

1. **Gemini access — the only hard blocker.** Google Cloud project
   `118508277519`: billing/spend cap, the Generative Language API, and the key's
   API restrictions. §3 has the exact steps. Until then, no flow reconstruction
   and no test generation.

2. **The budget ceiling is not in force, and the ledger is far past it.**
   `GET /api/v1/budget` **[VERIFIED]**:

   | | |
   |---|---|
   | spent | **₹1,047.76** |
   | reserved | ₹23.26 |
   | ceiling | ₹400.00 |
   | calls made / allowed | **482 / 400** |
   | `enforced` | **false** |

   `LLM_BUDGET_ENFORCED=false` is the master switch: every ceiling is measured
   and reported, and **none refuses a call**. So the moment the 403 is fixed,
   runs resume with no guard — and turning enforcement on at ₹400 today would
   refuse everything, since the ledger is already 2.6× past it. You chose to
   leave this as is and watch it; it is recorded here because it is the next
   thing that will bite. The figure is this application's arithmetic over
   recorded tokens, not Google's invoice.

3. **A leaked budget reservation.** ₹23.26 and 60,000 output tokens held by a run
   no longer in flight. You chose not to have me write to the database. The
   project's own tool settles it:
   `.venv\Scripts\python.exe -m app.llm.sweep` (with
   `LLM_STALE_RESERVATION_ACTION=charge`, the default, the held amount is
   committed as spent rather than released).

4. **`alembic check` reports drift on the development database — not a code
   problem.** `ai_testing_agent` carries `source_segment_url_backup` (55 rows,
   all stamped 2026-10-19), which no model and no migration declares, so Alembic
   proposes to drop it. It looks like a hand-made backup of original segment
   URLs; **I left it alone** — dropping it is destructive. Migrations and models
   do agree: `tests/test_migration_roundtrip.py` runs every migration up, down to
   base, up again and `alembic check` on a throwaway database, and passes. The
   database is at head `f1c9a2e7b5d3`, which is this codebase's head.

5. **`EXECUTION_MODE=local` runs an older engine than `http`** (§4.2). `http` is
   the default and the verified production path.

6. **Playwright version skew** between the two environments (§5.2). Harmless
   beyond a duplicate browser download.

7. **External tools absent here:** k6 CLI and an OWASP ZAP daemon. Both are
   reported honestly as unavailable; neither is faked.

8. **One security assertion still unverifiable on this machine** — the evidence
   path-escape case that needs a *symlink* to escape through, which requires
   administrator or Windows Developer Mode (§7.2). The other eight checks in that
   module, including every `..` traversal case, now run and pass; before this
   session all nine errored.

---

## 9. MCP integration status

**There is no MCP integration in this project. [VERIFIED]**

No `.mcp.json`, no MCP server configuration, and no MCP client or server code in
`app/`, `backend-execution/` or `frontend/`. The only matches for "mcp" anywhere
under the repository are inside `.venv/.../anthropic/` — the vendored Anthropic
SDK's own MCP helpers, which nothing in this codebase imports.

The MCP servers available in my Claude Code session (Adobe, Figma, Vercel, Google
Drive, Claude Docs) belong to that session, not to this application. **Nothing
here is "operational" or "broken" — the integration does not exist.** If MCP was
expected, it is unbuilt work rather than a regression.

---

## 10. Manual testing — exact steps and URLs

Four terminals. Ports are **8001 / 8010 / 3000**; do not put the API on 8000.

### 10.1 Start the services

```powershell
# 1 — Phase 2 execution service
cd C:\Users\shiva\OneDrive\Desktop\ai-testing-agent-manager-phase2-ui\ai-testing-agent\backend-execution
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8010

# 2 — Phase 1 API
cd C:\Users\shiva\OneDrive\Desktop\ai-testing-agent-manager-phase2-ui\ai-testing-agent
.\.venv\Scripts\python.exe -m uvicorn app.main:app --reload --port 8001

# 3 — frontend
cd C:\Users\shiva\OneDrive\Desktop\ai-testing-agent-manager-phase2-ui\ai-testing-agent\frontend
npm run dev
```

Next.js takes the next free port when 3000 is busy and prints the one it chose — on this machine 3000 was occupied and it used **3002**. It also warns that it inferred the workspace root from a stray `C:\Users\shiva\package-lock.json`; that is cosmetic, and silenced by removing that file or setting `outputFileTracingRoot`.

### 10.2 Confirm each service before using the UI

| URL | Expect |
|---|---|
| http://127.0.0.1:8001/health | `{"status":"ok", … "llm_provider":"gemini"}` |
| http://127.0.0.1:8001/docs | OpenAPI, with the `demo`, `flow`, `tests`, `execution` tags |
| http://127.0.0.1:8010/health/ready | `"status":"ready"`, and `browsers` **true for all three** |
| http://127.0.0.1:8001/api/v1/budget | read this **before** anything paid |
| http://127.0.0.1:8001/api/v1/llm/configuration | the resolved provider, **endpoint** and auth mode — free, and the fastest way to confirm §3 is fixed |
| http://localhost:3000 | the project list — **but read the port Next prints.** 3000 was already taken on this machine and it started on **3002** instead; the proxy works the same either way **[VERIFIED]** |

### 10.3 Phase 1 in the UI — free up to "Process"

1. http://localhost:3000 → **New project** → pick or create an application.
2. **Sources** → upload a PDF (`Testing-Material\CampusOne_UAT_Specification.pdf`
   is a good one) → the segment count should appear (137 for that file).
3. **Processing** → **Process** — ⚠️ **this is the paid Gemini call and the one
   the 403 blocks.** Expect `403 PERMISSION_DENIED` until §3 is done. When the
   failure page appears it will now name the endpoint (`ai_studio`), the auth
   mode (`api_key`) and `provider_reason_code`.
4. After access is fixed: **Flow Review** → edit → **Approve** →
   **Test Review** → **Generate** (⚠️ second paid call) → edit → **Approve** →
   **Export** → the `.xlsx` downloads.

### 10.4 Phase 1 → Phase 2 execution in the UI

5. **Execution Setup** — set a **Base URL override** to a site you are
   authorised to test. Loopback and private addresses are refused unless listed
   in `EXECUTION_ALLOWED_PRIVATE_HOSTS` (`127.0.0.1` and `localhost` are, for
   verification). Check readiness: it tells you how many cases are eligible and
   *why* each withheld one is withheld, before anything runs.
6. **Execution** → **Run**. Real browsers drive the target. Expect a mix of
   verdicts — a case that could not be driven shows `AUTOMATION_ERROR`, not a
   failure of your application.
7. **Report** → the developer report, defects separated from automation
   problems.

### 10.5 Reproducing this session's checks

Scripts are in
`C:\Users\shiva\AppData\Local\Temp\claude\C--Users-shiva-OneDrive-Desktop-ai-testing-agent-manager-phase2-ui\d6969d55-29cb-4ff8-a7d3-cf19f6b628e2\scratchpad\`
(session-scoped — copy them out if you want to keep them):

| Script | What it proves | Costs money? |
|---|---|---|
| `gemini_access_check.py` | ListModels against the configured endpoint | **No** — metadata only |
| `exec_smoke.py` | launch/navigate/click/assert/screenshot in all three browsers, plus a correctly failing assertion | No |
| `phase1_to_phase2.py` | the whole Phase 1 → Phase 2 HTTP dispatch | No |
| `queue_smoke.py` | the async queue, worker, status transitions and report | No |

Run them with the execution service up, from its venv
(`backend-execution\.venv\Scripts\python.exe`) for the two Phase 2 scripts and
from the Phase 1 venv for the other two.

### 10.6 Test commands

```powershell
# Phase 1 (needs PostgreSQL and the browsers)
cd ...\ai-testing-agent
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m ruff check app tests

# Phase 2
cd ...\ai-testing-agent\backend-execution
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m flake8 . --exclude=.venv,evidence,data --select=E9,F63,F7,F82 --count

# Frontend
cd ...\ai-testing-agent\frontend
npm run check && npm run build
```

---

## 11. What I did not do

As instructed: **no Git operation of any kind**; no migration, no schema change
and no destructive SQL; no budget or retry ceiling raised; no provider, endpoint
or model switched; no mock substituted for a real implementation; no failed
execution recorded as passed; and no existing functionality removed to make a
test pass. Every test change in §1 makes a check *run* that was skipping or
erroring, or pins behaviour this session added.

Three things worth stating precisely rather than leaving to that list:

* **Credentials.** No key was created or altered. Your existing `.env` was
  **copied** into this repository so the application would run against the same
  configuration that produced the 403. Its value was never printed, logged or
  sent anywhere but Google, and both `.env` files are covered by `.gitignore`.
  The only characterisation of the key in this report is its *shape*, to
  establish it is a Google API key.
* **Database writes to `ai_testing_agent`.** One: the execution run of §6
  (`processing_runs`), plus the `execution_configs` row it needed, which I set
  back to unset afterwards. Nothing was updated or deleted, and the leaked
  reservation and `source_segment_url_backup` were both left exactly as found.
* **A new database was created** at `backend-execution/data/perigee.db` — the
  execution service's own SQLite store, which did not exist before. It holds
  this session's queue runs. Deleting it loses nothing but those.
