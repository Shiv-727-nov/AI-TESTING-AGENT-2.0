# PROJECT CONTEXT HANDOFF — AI Testing Agent, Phase 1

**Created:** 2026-10-10 · **Author:** session handoff for DEV A
**Repository:** `C:\Users\shiva\OneDrive\Desktop\ai-testing-agent-step1`
**Branch at time of writing:** `dev-a` · **HEAD:** `1361e62` (= `origin/dev-a`)

Every claim below carries one of four labels:

| Label | Meaning |
| --- | --- |
| **[VERIFIED]** | Checked in this session against the repo, the DB, or a command's real output. |
| **[HISTORICAL]** | Recorded from an earlier session or written earlier; true when written, not re-proved. |
| **[INFERENCE]** | A conclusion drawn from verified evidence, not itself directly observed. |
| **[UNRESOLVED]** | Open question, missing evidence, or a known gap. |

No secrets appear in this file. Environment variables are named, never valued.

---

## 0. Update, 2026-12-08: the production-readiness review [VERIFIED]

Sections 1-16 below are the 2026-10-10 handoff and are now **[HISTORICAL]**
where they disagree with this section. The review and its item numbers
(R-xx, R-Rxx) are in `AI_QA_AGENT_MASTER_PLAN_v1.2.md`, section 21; its status
table (21.2) is the current list of what is done and what is not.

What changed, by area:

- **Security.** Bearer-token authentication on every route except `/health`
  and `/api/v1/me` (`AUTH_REQUIRED`, `AUTH_TOKENS`; on by default outside
  development). Actors on approvals and edits come from the token, not the
  request body. SSRF guards on every URL the app or the execution service
  fetches; the `/demo` router is off outside development; upload size, PDF
  page, DOCX unpacked-size and audio-duration limits.
- **Budget.** Each LLM reservation is a row in `llm_budget_reservations`, so a
  crashed call's reservation is settled by a sweeper (`python -m app.llm.sweep`)
  instead of leaking. Per-model INR pricing (`LLM_MODEL_PRICES`); audio
  transcription is budgeted; input estimates count dense scripts and the
  response schema.
- **Review rules.** Version races are 409s. A suite edit or approval may cite
  only the segments its generation prompt listed. Exports need the flow
  approval to still stand. Human flow edits and flow approvals run the same
  completeness guard as the AI path. Approvals advance `projects.status`.
- **Execution.** A run holds a per-project advisory lock on its own
  connection, not a transaction; the read transaction ends before dispatch;
  a run that loses the service or passes its deadline keeps the cases that
  finished and is recorded as `partial`. Failure records carry locator match
  counts and evidence links.
- **API.** List endpoints page (`?limit=&offset=`, `X-Total-Count`) and no
  longer query once per row. Both generation routes share one failure
  contract (`app/api/failures.py`).
- **Defaults.** `APP_DEBUG` defaults to false.
- **Migrations.** Head is `f1c9a2e7b5d3`. A test runs every migration up,
  down to base and up again, then `alembic check`.

Test commands are as in section 12 (the browser tests also need Playwright
browsers installed). The suite needs PostgreSQL:

```bash
DATABASE_URL=postgresql+psycopg://postgres:postgres@localhost:5432/ai_testing_agent python -m pytest -q
```

---

## 1. Product overview and Phase 1 boundaries

**Purpose.** Turn website requirements, specifications, QA transcripts and recorded
walkthroughs into structured, traceable software test cases, with a human in the loop
at two gates.

**Pipeline (as implemented). [VERIFIED]**

```
inputs (paste, txt, md, pdf, docx, vtt/srt transcript, walkthrough capture, json, audio)
  -> input adapters (app/ingestion/adapters/*)
  -> normalization + segmentation (app/ingestion/normalize.py, segmentation.py)
  -> SourceSegment rows (source_segments table, canonical seg_* IDs)
  -> flow reconstruction, LLM (app/flow/service.py, staged.py, transcript.py)
  -> Flow JSON (flow_versions.artifact)
  -> HUMAN review / edit / approve (app/flow/review_service.py, approval_service.py)
  -> test generation, LLM (app/testgen/service.py)
  -> TestSuite JSON (test_case_versions.artifact)
  -> HUMAN review / edit / approve (app/testgen/review_service.py, approval_service.py)
  -> Excel export (app/testgen/export.py, openpyxl)
```

**Out of Phase 1 scope. [VERIFIED — `docs/ARCHITECTURE.md` §12 "Deferred"]**
Playwright/k6/ZAP execution and reports are deferred. Nothing in `app/` executes a
generated test. `app/walkthrough/record.py` is a *recorder* for input capture (optional
`[walkthrough]` extra), not a test runner.

**Non-negotiables carried by the code. [VERIFIED]**
one common `SourceSegment` representation; `source_refs` traceability on every downstream
claim; explicit `confidence: inferred` + `inference_reason` marking; human approval gates
before test generation and before export; shared-component fixes rather than per-sample
patches; transcript and walkthrough pipelines kept separate.

---

## 2. Architecture and module map [VERIFIED — read in this session]

```
app/
  main.py                FastAPI app factory; mounts api_router, demo_router (gated)
  config.py              Settings (pydantic-settings); ~90 fields; the budget/limit surface
  db.py                  engine/session
  core/{errors,ids}.py   AppError hierarchy, LLMError, TestSuiteSizeError; canonical seg IDs

  ingestion/
    registry.py          default_registry(): PDF, Docx, Walkthrough, JSON, Markdown,
                         Transcript, Txt, Paste  (most specific first; Paste = fallback)
    adapters/*.py        one adapter per format
    normalize.py         text normalization (incl. NUL-byte sanitation, d855ea1)
    segmentation.py      segment splitting; markdown list items preserved (b873666)
    service.py           ingest -> persist documents + source_segments
    audio.py             audio input -> transcription seam
    walkthrough.py       walkthrough capture -> segments

  flow/
    service.py           single-call reconstruction
    staged.py            two-call reconstruction (screens then navigation)
    transcript.py        transcript pipeline: extract -> second look -> synthesis ->
                         navigation -> coverage repair -> representation
    scope.py / completeness.py / traceability.py   coverage + citation gates
    budget.py            RunBudget: per-run call + output-token ceilings
    telemetry.py         per-call cost telemetry written OUTSIDE the transaction
    review_service.py    human flow edits -> new flow_version
    approval_service.py  flow approval
    prompt.py            flow system prompt; owns TRACEABILITY_RULES, LANGUAGE_RULES,
                         OBSERVED_SOURCE_RULES (shared with testgen)

  testgen/
    prompt.py            test-generation prompt, PROMPT_VERSION = 7, SuiteLimits
    schemas.py           GeneratedTestSuite (generation-only, both sections required)
    service.py           generate -> validate (size, screen coverage, flow, quality,
                         traceability) -> bounded repair -> persist version
    quality.py           deterministic executable-case gate (rules 19-25)
    traceability.py      source_refs validation
    versioning.py        append_version / is_current pointer
    review_service.py    human suite edits -> new test_case_version
    approval_service.py  suite approval + approved_suite() lookup
    export.py            openpyxl workbook: QA, developer, summary sheets
    flow_pin.py          pins the suite to the approved flow version

  artifacts/{review,traceability,versioning}.py   generic artifact core (67967bd)
  schemas/               API + persisted contracts (flow, testing, source, enums, common)
  models/                SQLAlchemy ORM
  llm/
    base.py              LLMProvider seam, LLMResult/LLMUsage, REPAIRABLE_OUTPUT
    factory.py           provider selection + BudgetedProvider wrapping
    gemini.py            Gemini/Vertex client, response-schema translation
    anthropic.py         Anthropic provider
    openrouter.py        OpenRouter (OpenAI-compatible) provider
    budgeted.py          per-call guard at the seam
    ledger.py            project-wide spend ledger (own connection, committed immediately)
    pricing.py           token -> INR pricing
  transcription/         Gemini audio transcription (its own client, own reservation)
  demo/router.py         /demo ingestion + inspection endpoints (gated by DEMO_API_ENABLED)
  api/v1/{flow,review,tests,tests_review}.py   the /api/v1 surface
```

**Key architectural seam. [VERIFIED]** Every provider is wrapped by `BudgetedProvider`
in `app/llm/factory.py`, so a new caller inherits the project budget guard by using the
provider rather than by remembering to ask. `app/transcription/gemini.py` reserves around
its own direct call.

---

## 3. Git branch, commit, and working-tree state [VERIFIED 2026-10-10]

```
branch:        dev-a
HEAD:          1361e620d8e382d739a58355c01c68935df84e6b  "Complete M6 test suite review and export workflow"
origin/dev-a:  1361e620d8e382d739a58355c01c68935df84e6b   (identical — HEAD is pushed)
remote:        https://github.com/Shiv-727-nov/ai-testing-agent.git
```

Working tree: **no tracked modifications.** `git diff --check` clean. Untracked, all
**preserved untouched**:

| File | What it is |
| --- | --- |
| `m6_test_suite_edit_v2.json` | 79 KB — the human-edited M6 suite payload (matches `test_case_versions` v2) [INFERENCE] |
| `shopsphere_english_chunk1.pdf` | 47 KB transcript chunk, ingestion input [HISTORICAL] |
| `shopsphere_qa_transcript_english.pdf` | 73 KB full English QA transcript [HISTORICAL] |
| `test_vertex.py` | ad-hoc Vertex connectivity probe; **makes a live provider call when run** |

Also present and untracked-or-ignored: `flow-debug/`, `flow-debug-final/`,
`flow-telemetry/`, `login.walkthrough.json`, `long_10page_walkthrough.walkthrough.json`,
`.env`. Do not delete any of these — `flow-telemetry/` is the only cost record that
survives a rolled-back run.

### Branches [VERIFIED]

| Branch | Content | Relationship |
| --- | --- | --- |
| `main` | backend only, no `frontend/` | base |
| `dev-a` | **this branch** — backend engine through M6 | 25 commits not in `dev-b` |
| `dev-b` | backend (older) **+ `frontend/` Next.js app** | 8 commits not in `dev-a` |
| `dev-c` | M1/M2 history (`38802ec`, `1068b2b`, `db048bb`) | historical |

---

## 4. Milestone history [VERIFIED from git log on dev-a/dev-b/dev-c]

| MS | Goal | Evidence | Status |
| --- | --- | --- | --- |
| M1 | Foundation: core errors, canonical segment IDs, LLM seam | `38802ec` | committed |
| M2 | Input ingestion: adapters, normalization, segmentation, persistence | `1068b2b`; demo walkthrough `db048bb` | committed |
| M3 | Flow reconstruction: config, service, API, bounded repair, Anthropic provider + factory, staged generation, validation hardening | `5788a19`, `0a26f24`, `a559443`, `8fdb028`, `14d9024`, `d82c811`, `5f7c40e`, `d8fb54f`, `9060f6a`, `c4a74dc` | committed |
| M3+ | Walkthrough & audio ingestion; generic artifact core; transcript reconstruction + routing; 150-segment transcript pipeline; NUL-byte fix | `bc2728b`, `67967bd`, `804e9e2`, `d316729`, `d855ea1` | committed |
| M4 | Human flow review + approval (schemas, service, traceability validation, API, approval, docs) | `d4d9d50`, `29d5248`, `81e8ef4`, `f9f952d`, `85fd5b8`, `f84b447` | committed |
| M5 | Test generation: foundations, service, API, hardening, deterministic quality gate | `ba2fcb6`, `ec944e5`, `a0964f7`, `2e081c7`, `d87d33b` | committed |
| M6 | Test suite review, edit, approval, Excel export | `1361e62` (HEAD) | committed + pushed |
| FE | Frontend UI, M3 flow API integration, Next.js migration | `e00b89b`, `366e729`, `0154f12`, `bf496a6`, `1e7915a`, `42adf48` — **`dev-b` only** | not merged |

**[UNRESOLVED]** No earlier conversation transcripts are available in this session.
Milestone *intent* beyond what commits, code and `docs/ARCHITECTURE.md` state cannot be
recovered.

---

## 5. Input formats and pipeline status

Registered adapters, most specific first. [VERIFIED — `app/ingestion/registry.py:54`]

| Input | Adapter | Test coverage | Status |
| --- | --- | --- | --- |
| Pasted text | `PasteAdapter` (fallback) | `test_ingestion_adapters.py`, `test_demo_api.py` | implemented + tested |
| TXT | `TxtAdapter` | `test_ingestion_adapters.py` | implemented + tested |
| Markdown | `MarkdownAdapter` | `test_ingestion_adapters.py` (+ list-item regression `b873666`) | implemented + tested |
| PDF | `PDFAdapter` (pypdf) | `test_ingestion_adapters.py`, `test_pipeline_e2e.py` | implemented + tested |
| DOCX | `DocxAdapter` (python-docx) | `test_ingestion_adapters.py` | implemented + tested |
| VTT / SRT transcript | `TranscriptAdapter` | `test_ingestion_adapters.py`, transcript suites | implemented + tested |
| Walkthrough capture (`*.walkthrough.json`) | `WalkthroughAdapter` | `test_ingestion_walkthrough.py` | implemented + tested |
| Structured JSON envelope/records | `JSONAdapter` | `test_ingestion_adapters.py` | implemented + tested |
| Audio | `app/ingestion/audio.py` + `app/transcription/gemini.py` | `test_ingestion_audio.py`, `test_transcription.py` (mocked) | implemented; **provider-backed, never exercised live offline** |
| Video | `SourceType.VIDEO` exists in the enum | — | **[UNRESOLVED]** no adapter claims it; enum value only |
| XLSX / CSV / HTML | enum values exist | — | **planned / unsupported** — no adapter |

Language coverage: English, Hinglish and Tamil transcripts are handled by the *same*
transcript pipeline with language rules in the shared prompt. [VERIFIED — `LANGUAGE_RULES`
in `app/flow/prompt.py`, imported by `app/testgen/prompt.py`] Live Hinglish/Tamil results
are **[HISTORICAL]**, not re-verified here.

### Two reconstruction pipelines — keep them separate [VERIFIED]

* **Pipeline A — transcript/document** (`app/flow/transcript.py`): chunked evidence
  extraction -> second look -> synthesis -> navigation -> coverage repair ->
  representation. Each stage has its own output-token ceiling and thinking level
  (`TRANSCRIPT_*` settings), plus input-rate throttling
  (`transcript_max_input_tokens_per_minute`, `transcript_min_call_interval_seconds`).
* **Pipeline B — walkthrough/document, single or staged** (`app/flow/service.py`,
  `app/flow/staged.py`): one or two calls, with `OBSERVED_SOURCE_RULES` telling the model
  how to read a recording.
* `flow_mixed_transcript_enabled = False` **[VERIFIED current value]** — mixed-input
  projects still get the plain reconstruction. Off deliberately: enabling it adds
  extraction and representation calls to runs that make one today.

---

## 6. API workflow and endpoint map [VERIFIED — routes read in this session]

### Safety classification

| Class | Meaning |
| --- | --- |
| **R** | read-only |
| **W** | DB mutation, no LLM |
| **$$** | **triggers a billable provider call** |

| Method | Path | Class | Notes |
| --- | --- | --- | --- |
| GET | `/demo/status` | R | |
| GET | `/demo/sample-document` | R | |
| GET | `/demo/websites` | R | |
| POST | `/demo/websites` | W | |
| GET | `/demo/projects/{project_id}` | R | |
| POST | `/demo/projects` | W | |
| POST | `/demo/ingest/text` | W | pasted text -> document + segments |
| POST | `/demo/ingest/file` | W | upload -> adapter -> segments. **$$ for audio** [INFERENCE — audio routes through `app/transcription/gemini.py`] |
| GET | `/demo/projects/{project_id}/documents` | R | |
| GET | `/demo/projects/{project_id}/segments` | R | |
| POST | `/api/v1/projects/{project_id}/process` | **$$** | flow reconstruction; 1–30 calls depending on pipeline |
| GET | `/api/v1/projects/{project_id}/flow` | R | current flow version |
| GET | `/api/v1/projects/{project_id}/flow/versions` | R | |
| GET | `/api/v1/projects/{project_id}/flow/versions/{version_no}` | R | |
| POST | `/api/v1/projects/{project_id}/flow/versions` | W | human flow edit -> new version |
| POST | `/api/v1/projects/{project_id}/flow/approvals` | W | flow approval |
| GET | `/api/v1/projects/{project_id}/flow/approved` | R | |
| POST | `/api/v1/projects/{project_id}/tests` | **$$** | test generation; 1 call at current budget |
| GET | `/api/v1/projects/{project_id}/tests` | R | current suite |
| GET | `/api/v1/projects/{project_id}/tests/versions` | R | |
| GET | `/api/v1/projects/{project_id}/tests/versions/{version_no}` | R | |
| POST | `/api/v1/projects/{project_id}/tests/versions` | W | human suite edit -> new version |
| POST | `/api/v1/projects/{project_id}/tests/approvals` | W | suite approval |
| GET | `/api/v1/projects/{project_id}/tests/approved` | R | |
| GET | `/api/v1/projects/{project_id}/tests/export` | R | `.xlsx`; **approved version only**, 404 otherwise; no LLM |

Export semantics. [VERIFIED — `app/api/v1/tests_review.py:199`] Exports the *approved*
version, not the newest: if the suite was edited or regenerated after approval, the
signed-off artifact is what ships. Three sheets (QA, developer, summary), with
`source_refs` carried through so an exported test traces back to its segments.

---

## 7. Database schema and migration state [VERIFIED — read-only queries, 2026-10-10]

PostgreSQL reachable. `alembic_version` = **`9a1c4e7b52d8`** (head).

Migration files: `0001_core_schema.py`, `7d2f3eeb3ebd_add_project_wide_llm_budget_ledger.py`,
`70f994729c0a_price_the_llm_budget_ledger_in_inr.py`,
`9a1c4e7b52d8_add_processing_runs_test_case_version_id.py`.

| Table | Rows | Role |
| --- | --- | --- |
| `websites` | 16 | application under test |
| `projects` | 21 | one testing effort for a website |
| `documents` | 23 | one ingested source artifact |
| `source_segments` | 1966 | normalized segments, canonical `seg_*` IDs — the traceability anchor |
| `processing_runs` | 18 | one reconstruction or generation run; cols include `flow_version_id`, `test_case_version_id`, `error_message`, `error_details` |
| `processing_run_documents` | — | run <-> document join |
| `flow_versions` | 21 | `artifact` JSON, `version_no`, `parent_version_id`, `origin`, `is_current` |
| `test_case_versions` | 2 | same shape, for suites |
| `approval_records` | 3 | `artifact_type` (`flow`/`test_cases`), `artifact_version_id`, `action`, `actor`, `comment` |
| `llm_calls` | 96 | per-call audit: provider, purpose, status, tokens, `request_metadata` |
| `llm_budget_ledger` | 1 | project-wide cumulative spend |

**Run status distribution: 18 succeeded, 0 failed. [VERIFIED]**
`_fail_run` (`app/testgen/service.py:1153`) flushes rather than commits, so a caller that
rolls back loses the row. **[INFERENCE]** This is why the most recent test-generation
failure left no `processing_runs` row and no partial `test_case_versions` row — invalid
generation persists nothing, which is the intended transaction boundary, at the cost of
the failure not being recoverable from the DB afterwards.

### Versioning and approval semantics [VERIFIED]

* Edits never mutate: `append_version` writes a new row with `parent_version_id` and moves
  the single `is_current` pointer (`app/artifacts/versioning.py`, `app/testgen/versioning.py`).
* Approval names an exact `artifact_version_id`, so approving v2 never blesses v3.
* `flow_pin.py` pins a generated suite to the approved flow version it was built from.

### Current live artifacts [VERIFIED]

Project `50c754ac-0b94-435d-b2a9-3f7b65d6cb22` — the English M3/M5/M6 project:

| When | What |
| --- | --- |
| 2026-10-08 20:17 | flow version `d96d95b6…` approved by `shivansh` — "Approve English M3 flow for M5 test generation" |
| 2026-10-09 21:34 | test suite v1 by `ai:gemini-3-flash-preview` — **55 QA + 6 developer cases** |
| 2026-10-10 10:38 | test suite v2 by `human:qa-lead` — 55 QA + 6 developer, `is_current = true` |
| 2026-10-10 10:41 | suite v2 approved by `human:qa-lead` — "Reviewed and approved for M6 export validation." |

Project `b4d5c129-dddb-4958-adcb-9f94861bd132` — the e-commerce smoke test:

| When | What |
| --- | --- |
| 2026-10-10 11:58 | flow version `ad79bd24-33e3-4ca1-a314-0c3d3752ad90` approved by `human:qa-lead`, approval `6cce1369-bac6-4cc9-b9d7-fec7aba4e0be` — "Reviewed the edited flow and corrected the checkout-to-payment navigation." |
| ~12:00 | test generation attempted -> **502, empty `steps`** (see §11). No suite row exists for this project. |

This confirms the historical IDs in the master context and dates the failure precisely.

---

## 8. Traceability and approval requirements [VERIFIED]

Chain: `document -> source_segments (seg_*) -> flow claim (source_refs) -> test case (source_refs)`.

* `SourceRefs` is mandatory on every `QATestCase` and `UnitTestCase`
  (`app/schemas/testing.py`). A ref with `confidence: "inferred"` must carry an
  `inference_reason` — enforced by the schema and restated in the repair prompt.
* `app/testgen/traceability.py` rejects refs naming segments outside the catalogue the
  prompt actually rendered; `app/testgen/prompt.py` rules 1–5 (imported
  `TRACEABILITY_RULES`) close the segment set, and rule 8 closes the `screen_id` set to the
  approved flow's screens.
* `app/flow/completeness.py` and `app/flow/scope.py` carry the flow-side coverage gates;
  `app/testgen/service.py:605 _check_screen_coverage` reports shortfalls **screen by
  screen** rather than as one total.
* **Structural validity is not semantic support.** The gates prove a ref points at a real
  segment; whether that segment *supports* the claim is a human-review question. Do not
  report "traceability verified" on the strength of the validators alone.

---

## 9. Provider configuration and budget safeguards [VERIFIED — resolved `Settings`, 2026-10-10]

### Routing — the historical Vertex/ADC discrepancy is RESOLVED

| Setting | Resolved value |
| --- | --- |
| `llm_provider` | `gemini` |
| `gemini_use_vertex` | **`True`** |
| `gemini_vertex_auth` | `adc` (Application Default Credentials) |
| `gemini_project` | set (value withheld) |
| `gemini_location` | `global` |
| `gemini_api_key` | **not set** |
| `llm_api_key` (Anthropic) | **not set** |
| `gemini_model_flow` / `_tests` / `_transcription` | `gemini-3-flash-preview` |
| `llm_model_flow` / `llm_model_tests` (Anthropic defaults) | `claude-opus-5` — **dead config**, unused while `llm_provider = gemini` |

**[INFERENCE]** Calls now go to **Vertex AI via ADC**, which matches the 502's own
"Gemini through Vertex AI" and contradicts the older note that runs were hitting AI Studio.
`app/llm/gemini.py` records `ENDPOINT_VERTEX`/`ENDPOINT_AI_STUDIO` and the auth mode on
every call precisely so a wrong-endpoint run is visible in the audit log.

**[UNRESOLVED]** The untracked `test_vertex.py` still reads `GOOGLE_CLOUD_PROJECT` /
`GOOGLE_CLOUD_LOCATION`, while the app reads `GEMINI_PROJECT` / `GEMINI_LOCATION`. Harmless
as a probe; misleading as a reference. **Running it makes a live billable call.**

### Call, token and money ceilings

| Setting | Value | Effect |
| --- | --- | --- |
| `llm_max_retries` | **0** | no invisible second billable generation |
| `llm_timeout_seconds` | 600 | |
| `llm_max_output_tokens` | 16,000 | default per-call ceiling (covers thinking on Gemini 3) |
| `flow_repair_attempts` | **0** | flow repair disabled |
| `flow_max_provider_calls_per_run` | 30 | transcript pipeline headroom |
| `flow_max_output_tokens_per_run` | 120,000 | |
| `flow_staged_generation` | False | |
| `flow_mixed_transcript_enabled` | False | |
| `testgen_max_provider_calls_per_run` | **1** | **single-call generation; repair unaffordable** |
| `testgen_max_output_tokens` / `_repair_` / `_per_run` | 16,000 each | |
| `testgen_thinking_level` / repair | `low` | |
| Suite limits | min 5 / max 8 QA per screen, 1–12 developer, 100 total, 6 steps, 5 assertions | |
| `llm_project_budget_enabled` | **True** | |
| `llm_project_max_cost_inr` | **400.0** | hard money ceiling |
| `llm_project_max_calls` | 400 | secondary |
| `llm_project_max_output_tokens` | 1,400,000 | secondary |
| `llm_budget_scope` | `project` | |
| `flow_telemetry_dir` | `flow-telemetry` | survives a rolled-back run |
| `flow_debug_capture_dir` | `flow-debug-final` | rejected-output captures |

### ACTUAL SPEND — `llm_budget_ledger`, read 2026-10-10 [VERIFIED]

```
calls_made:              173
input_tokens:          1,155,954
output_tokens:           382,436
thinking_tokens:           4,053
cost_inr:               172.5285        <-- spent
cost_inr_reserved:        1.3780        <-- outstanding reservation
output_tokens_reserved:    4,000
ceiling (max_cost_inr): 400.00
updated_at:             2026-10-10 12:00:52 +05:30
```

Against the **₹500 project-wide budget**: approximately **₹172.53 recorded as spent, so on
the order of ₹327 of the ₹500 notionally remains** — and only about ₹227 under the ₹400
ceiling the ledger actually enforces. **[VERIFIED as ledger arithmetic; [UNRESOLVED] as
money]** — this is the ledger's own pricing of recorded tokens via `app/llm/pricing.py`,
not a Google Cloud billing figure. Confirm against real billing before treating it as the
balance.

`llm_calls` (96 committed rows, **all `succeeded`**) by purpose:

| Purpose | Calls | Input tok | Output tok |
| --- | --- | --- | --- |
| `flow_transcript_extract` (gemini) | 18 | 85,485 | 37,385 |
| `flow_transcript_extract_second_look` | 15 | 57,827 | 7,400 |
| `flow_reconstruction_stage1_actions` | 12 | 25,225 | 38,955 |
| `flow_reconstruction_stage1` | 11 | 69,225 | 66,421 |
| `flow_reconstruction_stage2` | 11 | 46,119 | 44,895 |
| `flow_transcript_represent` | 8 | 210,841 | 16,849 |
| `flow_transcript_navigation` | 3 | 23,199 | 1,345 |
| `flow_transcript_reconstruct` | 3 | 34,343 | 15,231 |
| `flow_reconstruction` | 2 | 17,145 | 9,752 |
| `test_generation` | **1** | 17,087 | 6,305 |
| 4 `*_repair` purposes | 1 each | — | up to 15,853 |
| `fake` provider (offline) | 9 | — | — |

**173 ledger calls vs 96 `llm_calls` rows. [VERIFIED]** The gap is the point of the
ledger's design: it commits on its own connection, so calls from rolled-back runs are
still charged and still counted, while their `llm_calls` rows vanish. Never use
`llm_calls` as the spend record.

**[UNRESOLVED] Leaked reservation.** `cost_inr_reserved = 1.378` / 4,000 tokens is non-zero
with no run in flight. `reserve()` adds and `record()`/release subtracts
(`app/llm/ledger.py:238,375`), so one reservation was never settled — consistent in time
with the ~12:00 failed test generation. It permanently consumes ₹1.38 of headroom because
the guard tests `cost_inr + cost_inr_reserved + worst-case <= max_cost_inr`. Small, but it
is a real leak and it will recur once per failure of that kind. Not fixed in this session;
correcting the row is a DB write, which is not authorized.

### Gemini response-schema translation — important and non-obvious [VERIFIED]

`app/llm/gemini.py:85 _SUPPORTED_SCHEMA_KEYS` keeps
`type, format, title, description, enum, items, minimum, maximum, anyOf, oneOf, properties, additionalProperties, required, $id/$defs/$ref/$anchor`
and **deliberately drops `minItems`/`maxItems`**: a large `minItems` was rejected
semantically with a bare `400 INVALID_ARGUMENT`. Consequences:

* `required` **does** reach the decoder.
* `description` **does** reach the decoder.
* `min_length` on a list **does not** — Pydantic enforces it on parse instead, so a short
  list is a *repairable output failure*, not a refused request.

This is the mechanism behind §11.

---

## 10. Transcript pipeline findings [VERIFIED unless noted]

* Stage-specific ceilings and thinking levels exist for every transcript stage
  (`TRANSCRIPT_*_MAX_OUTPUT_TOKENS`, `TRANSCRIPT_*_THINKING_LEVEL`), all set in `.env`.
  The single global 16,000 limit is no longer the only control — the historical
  output-token issue has been addressed at the configuration layer.
* Input-rate throttling exists (`transcript_max_input_tokens_per_minute`,
  `transcript_min_call_interval_seconds`).
* `transcript_evidence_batch_max_items` and `transcript_max_representation_batches` bound
  the representation fan-out — `flow_transcript_represent` is the most input-expensive
  purpose in the ledger (210,841 input tokens over 8 calls).
* Thinking tokens: the ledger records only **4,053** thinking tokens against 382,436 output
  tokens. **[INFERENCE]** The historical "~76% of output was thinking" observation no
  longer describes current runs — consistent with `thinking_level` now being set per stage,
  mostly `low`. **[UNRESOLVED]** whether the provider reports thinking tokens for every
  call or only some; a near-zero share could also mean under-reporting.
* Test coverage is extensive and offline: `test_flow_transcript*.py` (11 files),
  `test_flow_staged.py` (117 KB), `test_flow_completeness.py`, `test_flow_mixed_transcript.py`.

---

## 11. The empty-QA-`steps` test-generation failure

**Problem.** `POST /api/v1/projects/b4d5c129…/tests` returned **502**. Six QA cases came
back with `steps: []` — `qa.20`, `qa.39`, `qa.40`, `qa.42`, `qa.44`, `qa.49`. Model
`gemini-3-flash-preview` via Vertex, purpose `test_generation`, stop reason `STOP`,
8,562 in / 5,228 out of a 16,000 ceiling, thinking `low`. **[HISTORICAL]** — the report
comes from the earlier session; the run rolled back, so no `llm_calls` or `processing_runs`
row survives to re-read. The *timing* is corroborated: that project's flow was approved at
11:58 and the ledger last moved at 12:00:52.

**Status: the fix is NOT present. [VERIFIED]**

**Root cause — a three-part chain, all parts verified:**

1. **The schema's minimum never reaches the model.** `app/schemas/testing.py:53` declares
   `steps: list[QATestStep] = Field(min_length=1, …)`, but `app/llm/gemini.py:85` strips
   `minItems` from the schema sent to Gemini. The decoder is therefore free to emit
   `"steps": []`.
2. **The prompt never says it in words.** Searched `app/testgen/prompt.py` for a minimum:
   rule 9 (line 341) says steps are "in execution order, one action per step"; rule 15
   (line 407) caps them at "**at most** `max_qa_steps`"; the user-prompt TASK block
   (line 742) restates only maximums. The only "at least one" statements concern
   `source_refs` (line 809, repair prompt) and the `developer` section (line 523). **No
   rule, and no field description, states that a QA case needs at least one step or that an
   empty array is rejected.** The `steps` description that *does* reach the model is the
   bare `"In execution order."`.
3. **No repair call was affordable.** `MAX_REPAIR_ATTEMPTS = 1`
   (`app/testgen/service.py:140`) but `testgen_max_provider_calls_per_run = 1`
   **[VERIFIED current value]**, and `_generate_valid_suite` checks the remaining budget
   before repairing (`service.py:407-440`, whose own comment calls this "the branch every
   repairable failure takes"). So the error was classified `repairable: true` and then never
   repaired. `repairable` describes the error class, not something that happened.

Pydantic rejected the suite at the provider boundary, the run rolled back, and nothing was
persisted — correct behaviour, not a second bug.

**Proposed fix — smallest shared change, prompt only.** Not applied; awaiting
authorization.

1. `app/testgen/prompt.py` rule 9 — add the floor beside the existing shape statement:
   *"Every QA case has **at least one** step: `steps` is never `[]` and never omitted, and a
   suite containing an empty `steps` array is rejected in full."*
2. Rule 15, first bullet — change "at most {max_qa_steps} `steps`" to "**at least 1 and at
   most {max_qa_steps} `steps`**", so the per-case shape list carries the floor next to the
   ceiling.
3. The user-prompt TASK block (`build_test_suite_prompt`, ~line 742) — add the floor to the
   sentence that currently states only maximums.
4. The repair instruction (~line 809) — extend the "still needs" list to name non-empty
   `steps`, so a repair cannot reintroduce the defect.
5. Bump `PROMPT_VERSION` 7 -> 8 with a version-8 note in the module docstring, matching the
   convention every previous change followed, and update `tests/test_testgen_prompt.py:86`
   (whose name is already stale at 7).
6. New focused offline tests in `tests/test_testgen_prompt.py` asserting the rendered system
   prompt, the user prompt and the repair prompt each state the floor.

**Explicitly not part of the fix:** no change to `app/schemas/testing.py` validation; no
fabricated steps in application code; no silently dropped cases; no change to
`testgen_max_provider_calls_per_run`; no coverage requirement weakened.

**Residual risk, stated plainly.** This improves instructions; it cannot guarantee
compliance. At a one-call budget with strict validation, a non-compliant response still
fails the run and still costs money. Two complementary options, each needing a decision:

* **(a)** Add a `steps` field description on a *generation-only* override in
  `app/testgen/schemas.py` (the layer that already overrides `qa`/`developer` for exactly
  this reason). `description` **is** forwarded to the decoder, so the requirement would
  reach the model through the schema as well as the prose. Leaves `app/schemas/testing.py`
  untouched.
* **(b)** Raise `testgen_max_provider_calls_per_run` to 2 and
  `testgen_max_output_tokens_per_run` to 32,000 to make the one repair round affordable.
  **Doubles the worst-case cost of a generation run** and needs explicit authorization.

---

## 12. Test commands and verified results

```powershell
# full offline suite
.venv\Scripts\python.exe -m pytest -q

# focused
.venv\Scripts\python.exe -m pytest tests/test_testgen_prompt.py -q
.venv\Scripts\python.exe -m pytest tests/test_testgen_service.py tests/test_schemas_testing.py -q

# lint
.venv\Scripts\python.exe -m ruff check app tests
.venv\Scripts\python.exe -m ruff check .

git diff --check
```

**Results, this session, 2026-10-10:**

* **`pytest -q` -> `3338 passed, 3 warnings in 117.97s`, exit code 0. [VERIFIED]**
  0 failed, 0 skipped, 0 errors. This matches the historical 3,338/3 baseline exactly, so
  that baseline is now re-verified rather than inherited. The 3 warnings are pre-existing
  and unrelated to app code: an `anyio.abc.BlockingPortal` DeprecationWarning from
  Starlette's `testclient`, an Alembic `path_separator` DeprecationWarning, and a
  `SAWarning: transaction already deassociated from connection` at `tests/conftest.py:157`
  in `test_telemetry_survives_a_rolled_back_run`.
* `ruff check app tests` -> **All checks passed.** [VERIFIED]
* `ruff check .` -> **16 errors**, all pre-existing and none in `app/` or `tests/`: 15 in
  the three Alembic migration templates (`UP035`, `UP007`, `I001` — autogenerated style)
  and 1 `I001` in the untracked `test_vertex.py`. [VERIFIED] Left alone: migrations are
  applied history and `test_vertex.py` is the user's untracked probe.
* `git diff --check` -> clean. [VERIFIED]
* **No live provider call was made in this session.** [VERIFIED]

Test inventory: **~100 test modules**, offline by design — provider seams are faked
(`tests/fakes.py`; the `fake` provider is visible in `llm_calls`). No test makes a live
provider call. DB-backed tests exist (`test_ingestion_service_db.py`,
`test_processing_runs_test_case_version.py`) and use the configured database.

---

## 13. Frontend integration status [VERIFIED — `origin/dev-b` inspected]

The UI is **in this same repository, on branch `dev-b`**, at `frontend/`. It was not
missing and must not be rebuilt.

* **Stack:** Next.js (App Router) + TypeScript + Tailwind/PostCSS, oxlint. Migrated from a
  Vite-style app in `0154f12`.
* **Pages:** `/`, `projects/new`, and per project: `processing`, `flow-review`,
  `test-review`, `export`, `execution-setup`, `execution`, `report`.
* **API layer:** `src/api/client.ts` (shared fetch helpers, `ApiError`, FastAPI
  `detail`-shape error extraction, `BASE_URL = '/api/v1'`) with `services/projectService.ts`
  and `services/flowService.ts`. `flowService` calls `GET /flow`, `GET /flow/versions`,
  `GET /flow/versions/{n}`, `POST /process`.
* **Gaps [VERIFIED by absence]:** there is **no test-generation service** — nothing calls
  `POST /tests`, `/tests/versions`, `/tests/approvals`, `/tests/approved` or
  `/tests/export`, and no flow-approval call either. `src/mock/data.ts` exists.
  **[INFERENCE]** the `test-review` and `export` pages are still on mock data, and the
  `execution*` / `report` pages are UI for deferred Phase 2 features.
* **Branch divergence [VERIFIED]:** `dev-a` has **25 commits** `dev-b` lacks (the whole
  transcript pipeline, M5 and M6); `dev-b` has **8** `dev-a` lacks (all frontend). The
  frontend is integrated against an M3-era backend.
* **[UNRESOLVED]** How `/api/v1` is proxied in dev (Next rewrites vs. same-origin) is not
  confirmed; `next.config.mjs` was not read.

---

## 14. Known bugs, risks and unresolved decisions

| # | Item | Status | Impact |
| --- | --- | --- | --- |
| 1 | QA cases with empty `steps` fail generation with no repair affordable | **[VERIFIED]** root cause; fix proposed, not applied | A generation run can be lost at full cost |
| 2 | Leaked ledger reservation: `cost_inr_reserved = 1.378`, 4,000 tokens, no run in flight | **[UNRESOLVED]** | Permanently consumes budget headroom; recurs per failure |
| 3 | `llm_model_flow` / `llm_model_tests` default to `claude-opus-5` while `llm_provider = gemini` | **[VERIFIED]** dead config | None today; a provider switch would use unvalidated model IDs |
| 4 | `test_vertex.py` uses `GOOGLE_CLOUD_*`, the app uses `GEMINI_*`; running it bills | **[VERIFIED]** | Misleading reference; live-call hazard |
| 5 | `SourceType.VIDEO`, `XLSX`, `CSV`, `HTML` exist in the enum with no adapter | **[VERIFIED]** | Do not advertise these as supported |
| 6 | Frontend is 25 backend commits behind and has no testgen integration | **[VERIFIED]** | M5/M6 unreachable from the UI |
| 7 | 15 pre-existing Ruff findings in Alembic migration templates | **[VERIFIED]** | Cosmetic; `ruff check .` is not green |
| 8 | Ledger ₹ figure is computed from configured rates, not Google billing | **[UNRESOLVED]** | Budget decisions rest on an estimate |
| 9 | Thinking tokens recorded are ~1% of output; historical runs showed ~76% | **[UNRESOLVED]** | Either genuinely improved or under-reported |
| 10 | A failed run leaves no `processing_runs` row (rollback discards the flush) | **[VERIFIED]** by design | Post-hoc debugging depends on `flow-debug-final/` and `flow-telemetry/` |
| 11 | No earlier conversation history is available in this session | **[UNRESOLVED]** | Milestone intent beyond code/commits is lost |

---

## 15. Prioritized next actions

1. **Apply the §11 prompt fix** (4 prose edits, `PROMPT_VERSION` 7->8, stale test name
   updated, new focused prompt assertions). Needs a go-ahead. Offline only.
2. **Decide on option (a)** — the generation-only `steps` description in
   `app/testgen/schemas.py`. It is the only part of the fix that reaches the decoder through
   the schema rather than the prose, and it costs nothing.
3. **Re-run focused tests, the full offline suite, `ruff check app tests`, and
   `git diff --check`.** Report real counts.
4. **Decide the budget posture for retrying project `b4d5c129` generation** — one call, or
   two with repair enabled. Nothing live happens without explicit authorization.
5. **Investigate the leaked reservation (#2)** read-only: find the settlement path an
   exception skips. Any correction to the row is a DB write and needs authorization.
6. **Then, and only then, frontend integration** — add a `testService.ts` mirroring
   `flowService.ts` and move `test-review`/`export` off mock data. This needs a
   `dev-a` <-> `dev-b` merge strategy decision first; it is a separate milestone.

Do not: raise retries or token ceilings as a reflex; change provider routing; weaken the
schema; or commit anything without being asked.

---

## 16. Resuming in a future session — exact procedure

```powershell
cd C:\Users\shiva\OneDrive\Desktop\ai-testing-agent-step1
git branch --show-current          # expect dev-a
git status --porcelain             # expect only the 4 untracked files of §3
git log --oneline -5               # expect 1361e62 at HEAD unless work has landed
.venv\Scripts\python.exe -m ruff check app tests
.venv\Scripts\python.exe -m pytest -q
```

Then read §11 and §15 of this file, and re-verify before acting:

* `app/testgen/prompt.py` — does a rule state the per-QA-case **minimum** of one step? If
  yes, the §11 fix has landed and `PROMPT_VERSION` should be >= 8.
* The resolved settings, by running the §9 check — `testgen_max_provider_calls_per_run`,
  `flow_mixed_transcript_enabled` and `gemini_use_vertex` are the three that change meaning.
* The ledger (`select cost_inr, cost_inr_reserved, calls_made from llm_budget_ledger`) —
  **read this before proposing any paid experiment.**

**Hard boundaries that survive every session.** No live provider call, no Swagger request
that triggers LLM processing, no DB write or migration, no `.env` or credential change, no
budget or retry increase, no `git add`/`commit`/`push`/`reset`/`rebase`/`checkout`, no
deletion of untracked files — unless DEV A authorizes that specific action in the current
conversation. Read-only inspection, offline tests and static analysis need no permission.

**Before proposing a paid experiment, state:** how many provider calls it can trigger, the
per-call input/output ceilings, whether retries or repair can multiply them, which guard
bounds it, what the experiment proves, and the ledger reading at that moment. Then ask.
