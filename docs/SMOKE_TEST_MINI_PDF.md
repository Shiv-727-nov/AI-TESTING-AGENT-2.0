# Mini-PDF end-to-end smoke test — runbook

A manual, operator-driven run of the whole paid pipeline against one small
document: **`CampusOne_Mini_E2E_Test_Spec.pdf`**. Ingestion → flow
reconstruction → review/approval → test generation, with a cost checkpoint
between the two paid steps and a hard stop before either of them can overspend.

Nothing in this document is automated and nothing here runs by itself. Every
paid step is a request you make.

---

## 1. What this document actually is

Parsed offline from the file itself (no ingestion, no database write, no provider
call):

| | |
|---|---|
| pages | 3 |
| characters of text | 6,385 |
| **segments after segmentation** | **31** |
| average segment | 206 characters |
| screens it describes | 4 (`S-01` sign-in … `S-04`) |

31 segments is below `FLOW_DOCUMENT_BATCH_MAX_SEGMENTS` (60), so the
reconstruction takes the **single-call** document path: one screens call, then
one navigation call. It is also far below `FLOW_MAX_SEGMENTS` (400), the
configurable input limit that refuses an oversized document before any call.

Four screens means test generation needs 4 × 5 + 1 = **21 cases**, against a
100-case backstop and a 16,000-token response ceiling (21 × ~200 = ~4,200
tokens). Both checks pass, so a whole-flow request is accepted — no screen
subset is needed for this document.

---

## 2. What it should cost

Priced from the **real prompt sizes** for this file, through the same
`app.llm.pricing` rates the budget enforces with:

| call | estimated input | output ceiling | worst case | expected |
|---|---|---|---|---|
| document screens | 5,537 tok | 16,000 | ₹5.08 | ₹1.63 |
| navigation | 2,129 tok | 16,000 | ₹4.91 | ₹0.65 |
| test generation | ~8,500 tok | 16,000 | ₹5.23 | ₹2.08 |
| one repair *(only if the gate rejects the suite)* | ~17,000 tok | 16,000 | ₹5.65 | ₹2.50 |
| **total** | | | **₹20.86** | **₹6.85** (₹4.35 with no repair) |

**Worst case** is every call emitting output right up to its ceiling. It is what
the preflight prices and what each reservation claims, so it is the number the
guard actually works with. **Expected** scales output from the one real document
batch this deployment has recorded (60 segments → 10,980 output tokens).

### On the "about ₹50" target

₹50 is comfortable: the hard worst case is ₹21, less than half of it. But a
target cannot be guaranteed from a PDF's size, and this application does not
claim to. What it enforces is a **ceiling**, in three places (§4), and what it
reports is an **estimate** — its own arithmetic over the token counts the
provider reported, against a rate card in configuration. It cannot see cache
discounts, preview-model pricing, exchange-rate movement, or any call made before
the ledger existed. **Google Cloud billing is the only authority on what was
billed.** Every budget payload says so, in `cost_basis`.

---

## 3. Before you start: the blocker

The deployment ledger is at **₹389.76 committed + ₹6.44 reserved of a ₹400
ceiling → ₹3.80 remaining**. That is less than one call's reservation, so with
`LLM_PREFLIGHT_ENABLED=true` the reconstruction will be refused outright, before
any call, with `stage: "budget_preflight"`.

Check it yourself first — this costs nothing:

```
GET /api/v1/budget
```

To run the smoke test the deployment ceiling has to be raised past what the plan
needs. **This is your decision, not something the backend should do for you**, and
nothing in this change raises it automatically. The arithmetic:

```
396.20 already committed + 20.86 worst case = 417.06
```

so `LLM_PROJECT_MAX_COST_INR=430` (or the clearer `LLM_DEPLOYMENT_MAX_COST_INR=430`)
leaves ₹13 of margin. Note that ₹6.44 of the current total is reservations held
by two to four calls whose outcome was never known — a timeout leaves no proof it
was not billed, so the ledger deliberately keeps the claim. That is dead weight
in the ceiling and will not come back.

### Recommended `.env` for this run

```ini
# Raise the DEPLOYMENT ceiling past the plan. Your call, not the backend's.
LLM_PROJECT_MAX_COST_INR=430

# Hard-cap each of the two runs. Two runs x 25 = 50 across the smoke test,
# enforced rather than estimated.
LLM_MAX_COST_INR_PER_RUN=25

# Optional: cap what this one project may ever spend, whatever else happens.
LLM_PER_PROJECT_MAX_COST_INR=60

# Keep this on. It is what refuses a plan before the first call.
LLM_PREFLIGHT_ENABLED=true
```

Do not edit anything else. In particular, leave the model, the endpoint, the
rate card and `LLM_MAX_OUTPUT_TOKENS` alone: a smoke test that changed them
would not be testing the configuration you run.

---

## 4. What stops an overspend

Four independent controls, in the order they fire:

1. **Plan preflight** (`LLM_PREFLIGHT_ENABLED`) — before the *first* call of a
   run, the whole plan is priced at its ceilings and the run is refused if the
   remaining allowance cannot cover it. `stage: "budget_preflight"`,
   `nothing_was_spent: true`. This is the control that did not exist: a 346-segment
   PDF once paid for batch 1 of 6 and was refused at batch 2, leaving a third of a
   flow and no budget to finish it.
2. **Per-run ceiling** (`LLM_MAX_COST_INR_PER_RUN`) — in memory, reset per run,
   checked both by the preflight and before each individual call. Refuses with
   `level: "run"`.
3. **Per-project ceiling** (`LLM_PER_PROJECT_MAX_COST_INR`, optional) — the
   project's own cumulative ledger row. Refuses with `level: "project"`.
4. **Deployment ceiling** (`LLM_PROJECT_MAX_COST_INR`) — the cumulative total
   across every project, ever. Refuses with `level: "deployment"`.

All four are evaluated in **one atomic reservation** taken immediately before the
provider is contacted: every level is claimed or none is, and a refusal happens
with nothing sent and nothing billed. A reservation is then reconciled against
the provider's reported usage; an unknown outcome (a timeout, a dropped
connection) deliberately **keeps** its claim, because nothing proves it was not
billed.

---

## 5. The Swagger sequence

Open `/docs`. Use a **fresh project** — do not reuse the existing CampusOne
project, whose 346-segment document and failed run are evidence worth keeping.

### Step 0 — check the budget (free)

```
GET /api/v1/budget
```

Read `safe_remaining`. If it is below ~₹21, stop: §3.

### Step 1 — create the website and the project

The demo router is where ingestion lives; it is mounted at `/demo` (enabled by
`DEMO_API_ENABLED`). A project belongs to a website, so the website comes first.

```
POST /demo/websites
{ "name": "CampusOne Mini", "base_url": "https://campusone-mini.test" }
```

```
POST /demo/projects
{ "website_id": "<id from above>", "name": "CampusOne Mini E2E" }
```

Keep the returned project `id` — every step below is `{project_id}`.

### Step 2 — ingest the PDF (free: no provider call)

`multipart/form-data`, not JSON:

```
POST /demo/ingest/file
  project_id = <project_id>
  file       = CampusOne_Mini_E2E_Test_Spec.pdf
  (leave language_hint and input_format alone - this is a specification, not a
   transcript, and the PDF adapter is chosen by file type)
```

### Step 3 — confirm the segment count before spending anything

```
GET /demo/projects/{project_id}/segments
```

**Expect 31 segments.** If you see 3, the paragraph splitter did not run and the
reconstruction would be asked about three page-sized blobs — stop and say so
rather than paying for it. If you see far more than 31, the file is not the one
this runbook was measured against. `FLOW_MAX_SEGMENTS` (400) is the configurable
input limit that refuses an oversized document before any call.

### Step 4 — reconstruct the flow (PAID: 2 calls, ~₹2.3 expected, ₹9.98 worst case)

```
POST /api/v1/projects/{project_id}/process
{}
```

The response carries a `budget` block: this run's own spend, the deployment
total, this project's total, and `safe_remaining`. Read
`flow_version.screen_count` — expect 4.

A 422 with `stage: "budget_preflight"` means **nothing was spent**; the payload
says what the plan would have cost and what was left.

### Step 5 — THE COST CHECKPOINT (free)

```
GET /api/v1/projects/{project_id}/budget
```

This is the stop-and-look point. You have a reconstructed flow and have not yet
paid for tests. `project.cost` is what this project has cost; `safe_remaining` is
what may still be committed.

**You may stop here.** Inspect the flow and go no further:

```
GET /api/v1/projects/{project_id}/flow
GET /api/v1/projects/{project_id}/flow/versions
GET /api/v1/projects/{project_id}/evidence/flow/versions/1
```

Nothing further happens until you ask for it.

### Step 6 — review and approve (free)

Test generation reads the flow a **human approved**, which is not necessarily the
current version. Optionally edit first (`POST .../flow/versions`), then:

```
POST /api/v1/projects/{project_id}/flow/approvals
{ "version_no": 1, "action": "approved", "actor": "<you>" }
```

### Step 7 — preflight the generation (free)

```
GET /api/v1/projects/{project_id}/tests/preflight
```

No provider call. Expect `satisfiable: true`, `screen_count: 4`,
`max_screens_per_request: 15`, `required_total_cases: 21`, `planned_calls: 2`,
and `estimated_cost` of about ₹10.9 (worst case, generation plus one repair).
`fits_budget` tells you whether the remaining allowance covers it.

If `satisfiable` were false — which it will be for a large flow, not this one —
this response carries `suggested_screen_subsets`: the flow's screens partitioned
into requests that would each be accepted.

### Step 8 — generate the tests (PAID: 1–2 calls, ~₹2.1–4.6 expected, ₹10.88 worst case)

```
POST /api/v1/projects/{project_id}/tests
{}
```

The response carries `coverage_scope` (expect `kind: "whole_flow"`,
`partial: false`) and a `budget` block. For a flow too large for one suite you
would instead name the screens:

```
{ "screen_ids": ["S-01", "S-02"] }
```

which is recorded on the stored version (`generation_scope`), so a partial suite
can never be read as covering the whole flow.

### Step 9 — final check (free)

```
GET /api/v1/projects/{project_id}/budget
GET /api/v1/projects/{project_id}/tests
GET /api/v1/projects/{project_id}/tests/versions
```

Expected cumulative project spend for the whole smoke test: **~₹4.4–₹7**, with a
hard worst case of **₹20.86** if every call emits output to its ceiling.

---

## 6. Re-running without paying twice

Completed work is checkpointed per unit in `processing_run_chunks` and reused
when the input fingerprint, the planner version and the prompt version all match.
Reuse is keyed on the **project**, not the run, so a brand-new run for the same
project reuses whatever survived — and the preflight prices only the calls that
will actually be made, so a resumption is cheaper precisely because the earlier
work survived.

What is *not* checkpointed: the navigation call on the document path, and test
generation. A failure there re-asks that one call on the next run.

Editing the PDF changes the fingerprint and correctly invalidates the
checkpoints that covered the changed text.

---

## 7. If something goes wrong

A failed run now says which of five kinds of failure it was, in
`failure_reason`, with `billed` saying whether anything was charged:

| `failure_reason` | what happened | what to do |
|---|---|---|
| `budget_refused` | a ceiling said no. Nothing sent, nothing billed. | §3 |
| `output_truncated` | the response hit `max_output_tokens` mid-JSON. **It was billed.** | raise that stage's ceiling, or lower its thinking level — a re-ask buys the same truncation |
| `provider_error` | auth, quota, a block, a transport fault | usually retryable; check `GET /health` for the configured endpoint |
| `validation_failed` | an answer arrived and the application rejected it | read `problems`; a repair is what addresses it |
| `retries_exhausted` | the same, after the last allowed repair | `FLOW_REPAIR_ATTEMPTS` is the lever (it is **0** on the flow path today) |

`GET /health` reports the provider, and the budget endpoints report the rest of
the configuration that matters, without exposing a credential.
