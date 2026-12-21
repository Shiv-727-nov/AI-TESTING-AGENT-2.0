# Architecture — Phase 1

Reference for all three developers. It records the pipeline, the module
boundaries, and the rules that are expensive to rediscover later.

Roles: **Dev A** AI/Agent · **Dev B** Product/Frontend · **Dev C** Execution/Backend.

---

## 1. Pipeline

```
INPUTS
  ↓
INPUT ADAPTERS          PDF · DOCX · XLSX · CSV/TSV · HTML · TXT · markdown ·
                        pasted text · VTT/SRT transcript · walkthrough capture ·
                        structured JSON · audio
  ↓
NORMALIZATION           one plain-text representation per document
  ↓
SOURCE SEGMENTS         addressable slices, each with a canonical seg_ ID
  ↓
LLM / AI                schema-constrained generation
  ↓
STRUCTURED FLOW JSON    app.schemas.Flow  →  flow_versions.artifact
  ↓
HUMAN REVIEW → APPROVE  edits → new human_edited FlowVersion; verdicts → approval_records
  ↓
TEST GENERATION         app.schemas.TestSuite  →  test_case_versions.artifact
  ├── QA TESTS          QATestCase
  └── DEVELOPER TESTS   UnitTestCase
  ↓
HUMAN REVIEW → APPROVE
  ↓
EXCEL / JSON EXPORT
  ↓
EXECUTION (Phase 2)     app.testgen.phase2 converts the APPROVED suite; app.execution
                        dispatches the eligible cases to the Playwright runner and records
                        a verdict beside the suite — never inside it
```

The adapters named above are the ones that exist, in
`app/ingestion/adapters/`. `SourceType` also carries `VIDEO`; **no adapter
claims it**, so video is an enum value rather than a supported input — see
section 12.

Every AI-generated claim carries `source_refs` back to the segments it came
from, so any reviewer can ask "where did this come from?" at any stage.

### Domain model

| Table | Means |
|---|---|
| `websites` | The application or site under test |
| `projects` | **A testing scope within that application**, not a whole application |
| `documents` | Source inputs belonging to that testing scope |
| `source_segments` | Normalized, individually addressable pieces of those documents |

One application commonly holds several testing scopes — "Authentication
Screens" and "Checkout and Payment" can be two projects under the same
website.

## 2. Modules

| Package | Responsibility | Owner / milestone |
|---|---|---|
| `app/main.py` | FastAPI factory, `/health`, mounts `/api/v1` and `/demo` | Done |
| `app/config.py` | All settings via `pydantic-settings`; nothing else reads `os.environ` | Done |
| `app/db.py` | Engine, `SessionLocal`, `Base`, `get_db()`, `session_scope()` | Done |
| `app/models/` | SQLAlchemy ORM — storage shape only | Done (Step 2) |
| `app/schemas/` | Pydantic contracts — payload shape only | Done (Step 3) |
| `app/core/` | Error hierarchy, canonical segment IDs | Done (M1) |
| `app/llm/` | Provider-agnostic LLM seam, Anthropic, Gemini and OpenRouter providers, factory | Done (seam M1; Anthropic M3; Gemini, OpenRouter added) |
| `app/ingestion/` | Adapters, normalization, segmentation, persistence | Done (M2) |
| `app/flow/` | Flow reconstruction + traceability validation; human review and approval | Done (M3; review/approval M4) |
| `app/testgen/` | QA and unit test generation | Dev A — **M5** |
| `app/demo/` | `/demo` walkthrough router; calls the services above, owns no logic | Done (demo) |
| `app/api/` | Production HTTP routers under `/api/v1` | Flow endpoints done (M3), review/approval endpoints done (M4); rest Dev C |
| `app/export/` | Excel / JSON export | Dev C |

Dependency direction is one-way: `api → services → (schemas, core, llm, models)`.
Nothing in `schemas/`, `core/` or `llm/` imports a service or a router.

## 3. Dev A boundaries

Dev A owns everything from a raw input file to an approved artifact: adapters,
normalization, segmentation, the LLM provider implementation, prompts, flow
reconstruction, test generation, and traceability enforcement.

Dev A does **not** own HTTP routers, Excel export, or frontend state; those
consume Dev A's schemas. When Dev A needs a new stored field, it is a schema
change coordinated with Dev C, not a direct migration edit.

## 4. Traceability contract

`SourceRef` (in `app/schemas/source.py`) is the unit of traceability:

| Field | Meaning |
|---|---|
| `segment_id` | Canonical ID of the cited segment (section 5) |
| `confidence` | `explicit` — the segment states the claim; `inferred` — derived from it |
| `inference_reason` | Optional, and only allowed when `confidence` is `inferred` |

**Policy.** Every *meaningful AI-generated claim* must carry at least one
`source_ref`. A "meaningful claim" is a `Screen`, `Element`, `Action`, `Rule`,
`NavigationEdge`, `Validation`, `QATestCase` or `UnitTestCase` produced by the
model. Human-edited artifacts may contain items without refs, but refs that
came from the AI must never be silently dropped when an artifact is edited or
re-saved.

**Where it is enforced.** The schemas *permit* an empty `source_refs` list so
human edits validate. The policy is therefore enforced at the service boundary,
where the origin is known:

* On any artifact generated with `origin = ai_generated`, before it is
  persisted, the service checks that each claim has ≥1 `source_ref` and that
  every cited `segment_id` exists for that project, raising
  `app.core.errors.TraceabilityError` otherwise.
* `Flow.referenced_segment_ids()` and `TestSuite.referenced_segment_ids()`
  collect every cited ID.

**Status: enforced for flows since M3, for test suites since M5.**
`app/flow/traceability.py` implements the check and `FlowReconstructionService`
runs it before anything is written; `TestGenerationService` runs the same check
over a generated `TestSuite`. Since M4 the same check also gates human edits and
approvals of flows (section 11).

The validator walks the whole artifact, yielding a JSON path such as
`screens[0].elements[1]` alongside each claim's refs, because
`iter_source_refs()` alone discards *where* a reference lives, and both a
reviewer and a repair prompt need that. It collects every problem in one pass
rather than failing fast. `ProblemKind` has five kinds:

| Kind | Meaning |
|---|---|
| `missing_refs` | A meaningful claim carries no `source_refs` |
| `malformed_segment_id` | The cited ID is not a canonical segment ID (section 5) |
| `unknown_segment` | Canonical, but not a segment of this project |
| `missing_inference_reason` | `confidence` is `inferred` with no reason given |
| `dropped_refs` | A human edit removed a valid ref that the same item carried in the parent version (M4) |

`dropped_refs` is reported only by `app/flow/review.py`. It is about a *change*,
so it needs the parent version, which a single-artifact check cannot see.
`check_traceability()` itself reports only the first four kinds.

### 4a. Three provenance axes, and why `confidence` is not enough

`SourceRef.confidence` answers *claim* provenance: does the cited segment state
the claim, or was the claim derived from it. Two other questions are
independent of it and of each other, and conflating any two of them has cost
real defects:

| Axis | Question | Where |
|---|---|---|
| `SourceRef.confidence` | Does the segment **state** the claim, or was it derived? | `app/schemas/source.py` |
| `asserted_by` | Which pipeline **stages** produced or carried the reference? | `app/evidence/provenance.py` |
| `EvidenceModality` | What **kind of evidence** is the segment — a recording of the application, or a description of it? | `app/evidence/modality.py` |

All three can take any combination. An explicitly-stated claim from a PDF
carried by stage 2 is `explicit`, stage-2 asserted and `document_specified`.

**What the third axis fixed.** `app/testgen/phase2/evidence.py` builds a
`Locator` two ways: one reads a role and an accessible name off a recorded DOM
control, the other chooses a role from a flow element's declared `element_type`
via `ELEMENT_ROLES`. Both produce `role=textbox[name="Tracking number"]`, with
the same fields and the same `seg_xxx` citations, so a selector derived from a
sentence in a specification was indistinguishable from one a browser had
answered to. The cost was concrete: a quoted literal in an expected result was
treated as displayed text wherever it appeared, which is sound for a
walkthrough and unsound for a document, and five ParcelPilot cases reached
`text_contains "fresh quote and"` — a fragment of a specification sentence
asserted as though it were a label.

`EvidenceModality` has four values, ordered weakest-last:
`browser_observed`, `document_specified`, `user_supplied`, `inferred`.
`modality_of(segment)` is the **only** function that decides which a segment
is, so reconstruction, generation and conversion cannot drift into three
answers; it reads the metadata the ingestion adapters write and nothing else —
never the filename, never `source_type` (a walkthrough is stored as `html`, and
so is an uploaded page nobody ran). An unrecognised segment defaults to
`document_specified`, because treating an unknown segment as observed is the
one error that produces a false claim about the application.

The modality travels with the `Locator`, onto each `Phase2Step` and
`Phase2Expectation`, and is reported in the conversion report's `evidence`
block beside the segment citations — never inside the runner payload, which
carries only keys the runner reads. A combined piece of detail takes the
*weakest* warrant behind it (`weakest`), because a step is only as grounded as
its weaker half; `EvidenceIndex.text_modality` takes the *strongest* available,
because "is this string known to be displayed" is settled by the best evidence
there is.

### 4b. A readiness diagnostic cannot disagree with the conversion

`ConversionProblem` (`app/testgen/phase2/problems.py`) answers five questions,
four of them machine-readable: `kind`, `path` (and `part` read from it),
`responsible_stage`, `limitation`, and `blocks_execution`.

`responsible_stage` is the **earliest** stage that could have prevented the
problem, not the one that noticed it. A case pointed at an element the approved
flow declares nowhere surfaces in the conversion, and the conversion could not
have prevented it — the generator wrote a target no evidence supports.
Reporting the conversion sends a reader to fix the wrong thing, which is why 54
ParcelPilot cases were all described as `missing_locator` when they had six
causes owed to four different people. `DIAGNOSIS` lists the stages each kind
may legitimately name; a stage outside that set is refused at construction
rather than recorded, because a reader acts on this field.

`blocks_execution` is **derived, never declared.** It was a constructor
argument, so a call site could declare a *step* problem non-blocking — and one
did: an unaddressable inspection, on the reasoning that an inspection performs
no action. The case was then emitted with a canonical step that had produced no
runner step, `canonical_steps_converted` rose, and nothing new had been
expressed. The answer now follows from `part_of(path)`: a case's URL,
preconditions and steps are what it needs to **run**; its assertions and
expected result are what it needs to **verify**. An unrecognised path root is
treated as blocking, because an unknown fault is not a demonstrated non-fault.

This also lets one kind give two answers where that is the truth:
`unsupported_capability` on `steps[1]` stops the case running, and the same kind
on `assertions[0]` does not. A rule keyed on the kind would have to pick one and
be wrong about the other.

**Three layers, not one — and the validator above is the last of them.** The
check described so far runs *after* a response has been parsed, which means a
bad citation costs every provider call the run was allowed. A live generation
returned a QA case whose `source_refs[2].segment_id` was the literal string
`"segment_id"` — the field's own name as its value. It passed Pydantic, because
`SourceRef.segment_id` is an `Identifier` and that string matches the generic
identifier pattern; it was then refused as `malformed_segment_id` after both
calls of the run had been paid for, and the whole suite was rolled back.

So `app/testgen/references.py` moves the same two rules earlier, as far toward
the decoder as each can go, and changes nothing about the validator:

| Layer | What it refuses | When |
|---|---|---|
| `enum` in the provider schema | an ID outside *this request's* catalogue | the decoder cannot emit it at all |
| `CitedSourceRef` (parse time) | a non-canonical ID, at an exact JSON path | when the response is parsed, before any artifact exists |
| `check_traceability` | both, over the assembled artifact | before anything is persisted |

The `enum` is the only one of the three that makes a bad ID *impossible* rather
than detected, and it works because `enum` is one of the few keywords
`gemini_response_schema` keeps — `pattern` and `minItems` are stripped, so a
tightened regex would never have reached the decoder and prose in the prompt
never constrained it. It is applied only up to `TESTGEN_SOURCE_REF_ENUM_MAX`
(120), because a schema is also a request the provider must accept and this
deployment has evidence that large constraint values draw a bare
`400 INVALID_ARGUMENT`. Above that bound the behaviour is exactly the two lower
rows, which is what existed before.

Both generation-only contracts are **subclasses**, for the reason section 5
gives for `DeclaredScreen`: the *stored* `SourceRef` keeps `Identifier`, so
every historical artifact stays readable, while the contract asked of a model
is as narrow as the request allows. The same narrowing applies to QA and
developer cases alike, and a repair is held to the same catalogue as the call
that rejected it — a repair told to fix a citation must never be handed a wider
contract than the one that refused it.

Which rules apply depends on origin. `missing_refs` and
`missing_inference_reason` are checked only for `ai_generated` artifacts, since
human-edited ones may carry unsourced items (above). `malformed_segment_id` and
`unknown_segment` are checked for both: a citation that points nowhere is broken
data whoever wrote it.

`check_traceability()` returns a report and never raises — that is what the
repair round consumes. `validate_traceability()` wraps it and raises
`TraceabilityError`, whose `details` carry the structured problem list, capped,
JSON-safe, and containing IDs, paths and counts only — never source text.

### Four coverage questions, and the catalogue a generation is given

A validator that reports "every claim has a reference" answers less than it
appears to. Four measurements are kept apart, because each can be high while
another is low:

| metric | question | where |
|---|---|---|
| claim coverage | of the claims the artifact *contains*, how many cite a segment? | `app/artifacts/traceability.py` |
| segment citation coverage | of the segments *available*, how many are cited at least once? | same |
| requirement coverage | of the *substantive requirements in the source*, how many does the flow represent? | `app/flow/source_coverage.py` |
| test coverage | of those requirements, how many do the generated tests exercise? | `app/testgen/quality.py`, `analysis.py` |

An audited approved flow reported **38/38 claims cited (100%), 17/31 segments
cited (54.84%), and 14/14 requirement coverage (100%)**. All three are true at
once, and only the third says anything about whether the flow omitted a
requirement. Driving segment coverage to 100% would mean citing a page footer as
an application rule, which is fabrication — so `source_coverage` classifies each
segment by the role its text plays (requirement, rule, workflow, test
constraint, negative scope, interpretation, acceptance, metadata, duplicate) and
reports an uncited segment as a *gap* only where the role means the flow owed
something. It is advisory and **cannot fail a run**: a missing requirement is a
review finding, and review is where it belongs. `GET
/projects/{id}/flow/source-coverage` answers it for any version, including an
already-approved one, with no provider call.

**The catalogue question is separate, and is decided by
`app/testgen/source_scope.py`.** A generation's input scope has always been the
approved flow's own citations, which is right for evidence and was measured:
sending a whole project's 281 segments spent a third of the input budget on 142
the flow never used. But the same audit found six uncited segments that were
neither requirements nor noise — the document's own QA and developer coverage
targets, its quality requirements, its in/out-of-scope boundaries, its statement
that certain behaviours have no requirement. None can be a screen, an element or
an action, so the flow had nowhere to put them and citing them would have been
fabrication; the flow is not defective. They were simply invisible to the
generator.

`TESTGEN_INCLUDE_TEST_RELEVANT_SEGMENTS` (**default false**) admits exactly the
`test_constraint` and `negative_scope` segments, reusing `source_coverage`'s
classification rather than restating it, and splits the request in two:

* **evidence** — the flow's cited segments, under `SOURCE SEGMENTS`. Unchanged,
  and still the only thing that establishes application behaviour.
* **directives** — under `TEST-GENERATION DIRECTIVES`, with their own contract:
  they choose and bound coverage, they add no screens, and a directive naming a
  feature *in order to exclude it* is never evidence that the feature exists.

That split is the safety property, and it is enforced structurally rather than
by prose alone: the approved flow, its screen set, `_check_against_flow` and the
screen-coverage gate all read the flow, not the catalogue, so a case for an
undeclared screen is refused exactly as before — including under a screen
subset, where directives are visible but cannot justify reaching outside the
selection. Directives *do* enter the citable set, because a case written because
the document asked for it should be able to say so, and they are held to the
canonical-ID and membership checks on identical terms, enum included.

With the policy off the prompt is byte-identical, which is why `PROMPT_VERSION`
does not move; `TestGenPrompt.directive_ids` distinguishes a run that carried
them. Because directives lengthen the prompt they change what a generation
costs, so `GET /projects/{id}/tests/preflight` is built from the same scope and
reports `directive_segment_count` and `source_scope` — an estimate taken before
the switch is stale, not merely approximate.

### 4c. Which recorded screen a reconstructed screen is about

**Evidence conservation has a second half.** Section 4 makes every claim cite a
segment. It does not make every *recorded observation* reach a claim.

**What this section fixes, and what it does not.** This was written in response
to a walkthrough refused with `screens[].actions — the interaction recorded in
… is cited by no action`, on the diagnosis that the screen had been mis-paired
with the wrong recorder key. That diagnosis was wrong, and section 4d has the
real one: the screen was absent from the evidence's screen set altogether, so
there was no key to mis-pair. The positional pairing described below was
nonetheless a genuine latent defect, found while investigating, reproducible,
and fixed here — it simply was not the reported failure. Both sections are
needed; only 4d explains the report.

**The positional contract.** Stage 1b paired the model's screens with the
recorder's screen keys by list index, `zip(..., strict=False)`. That holds only
while the two lists are the same length in the same order, and the stage-1
contract permits neither: `build_stage1_model` sets `min_length` to the number
of observed screens and deliberately no `max_length`, because "a model
describing one observed screen as two would have no way to say so and no repair
path". Stage 1 is also batched, and stage 1b zipped the concatenation of every
batch's answer against the *global* requirement list, so one batch answering
with a different count shifted every pair after it.

The same list fed five places, and a shift damaged three of them differently:

| Consumer | Damage when the list is shifted |
|---|---|
| `_reconstruct_actions` | a screen's interactions asked against another screen's elements — or, past the end of the draft, never asked at all |
| `app.flow.screen_refs` | screen A's observation segment cited on screen B: a reference that does not support its claim |
| `completeness._element_candidates` | a correctly-cited element represents nothing, so a present control is reported missing |

**So identity is resolved from evidence** — `app.flow.screen_binding`. A screen
observation *is* the record that a screen exists, and `SourceEvidence.screens`
maps each canonical recorder key to the segments that recorded it. A
reconstructed screen citing one of those segments is about that screen, whatever
position it occupies and whatever the model named it. That is a fact about the
capture, so it survives batching, reordering, continuation and checkpoint
recovery.

Three bases, strongest first, each recorded per bond so a reader can tell which
carried a given screen:

| Basis | Established by |
|---|---|
| `citation` | the screen cites a segment that recorded this screen |
| `screen_id` | the model's own `screen_id` folds to this recorder key |
| `position` | the key the prompt listed at this index, unclaimed by any stronger bond |

Position is kept rather than removed: it is correct whenever unambiguous, and
keeping it means an aligned reconstruction binds exactly as it did before. What
changed is that it can no longer overrule evidence or claim a key another screen
has proved it owns. The binding is one-to-one and never invents a key; a
recorded screen nothing can be shown to be about stays `unbound_keys`.

**The invariant, and where it is enforced.** Every recorded screen carrying
interactions must be asked about. `_reconstruct_actions` refuses to proceed
while one is unplaced, naming the screen keys and how much evidence they carry
— rather than letting `strict=False` drop them and the run fail later blaming
the model for an omission it was never offered the chance to avoid. A key with
*no* interactions being unplaced is not an error: there is nothing to ask.

Two layers remain, deliberately. Where the unplaced screen has recorded
controls, stage 1's `check_control_coverage` refuses the answer earlier and more
precisely; this guard is the backstop for the case that check cannot see — a
screen that was used without any control being recorded on it.

**A source with no screen observations is untouched.** A document or a
transcript records no visits, so there is nothing to resolve against and the
caller's own ordering is returned unchanged. The two pipelines keep their
different provenance and their different behaviour; see section 4a.

The chosen bases are recorded on the run as `screen_binding`, so a reconstruction
carried entirely by `position` is visible rather than merely working.

### 4d. A screen the capture used is a screen the capture observed

**The actual cause of the reported failure.** Two structures in
`SourceEvidence` were built from different observation kinds:

| Structure | Built from | Used for |
|---|---|---|
| `interaction_groups` | `action` observations | what `check_interaction_coverage` **demands** |
| `screens` | `screen` observations **only** | what `screen_requirements` **asks about** |

So a screen could be demanded and never asked about, and the difference was
invisible: `interactions_by_screen` seeds itself from `screens` and then
`setdefault`s each interaction's own key, quietly returning a screen the
requirements had no entry for.

**A real recorder produces exactly that shape.** The recorder polls to describe
the screen it is on; if the operator clicks before the first poll, the capture
*opens with an action on a screen that is never described*. A walkthrough did
this: observation 0 was a link click on the landing screen, and the capture held
no `screen` observation for it anywhere. Its interaction was therefore demanded
of nobody — no stage-1 slot, no stage-1b call, and not even a key the screen
binding of 4c could fail to bind. 35 interactions recorded, 1 unrepresentable,
and the run refused with a single problem naming a segment that had nowhere to
go. No prompt, model, continuation or binding change could have fixed it.

The asymmetry was visible in `from_segments` itself: `recorded_keys` already
counted an `action` as establishing a screen and `screens` did not.

**The rule.** A screen an interaction is recorded on is a screen the capture
observed, and gets a slot. Nothing is invented: the segment text names the
screen the user acted on, so it is recorded evidence. `screen_requirements`
already yields `(key, 0, …)` for a screen with no recorded controls, which is
what lets such a screen be asked for without demanding elements it never had.
`screens` is ordered by first sighting across both kinds, so the screen a
walkthrough started on comes first, as it happened.

**A screen keeps the evidence it had.** Only a screen with no description of its
own falls back to citing its interactions, so `app.flow.screen_refs` still
grounds every previously-working screen in a record of *the screen* rather than
in an interaction performed on it.

**The invariant**, asserted over forty generated observation orderings in
`tests/test_flow_evidence_conservation.py`: every screen key
`check_interaction_coverage` can demand is a key `screen_requirements` asks
about. Stated over the two structures rather than over a scenario, because the
shape that broke production was simply an ordering nobody had written down.

**Why the offline suite missed it.** Every capture fixture in the repository
called `Walk().screen(...)` before `.act(...)`, and three test-side builders —
`_screens_and_elements`, `screen_action_responses` and `covering_responses` —
each re-derived the screen set from `observation_kind == "screen"`, the same
rule the production code had wrong. The fixtures therefore agreed with the bug.
They now derive the screen set from `SourceEvidence`, so a fixture cannot
disagree with the pipeline about which screens exist.

**The twin, now closed — see section 4e.** The same asymmetry applied to
movements: a screen the walkthrough merely passed *through* was named by a
movement and asked about by nobody.

### 4e. Global screen identity, per-batch ownership

**The movement half of 4d.** `check_navigation_coverage` requires an edge per
recorded movement and `Flow` requires an edge's endpoints to be declared
screens. A screen named *only* as a navigation endpoint had no identity, so
`navigation_requirements` produced

    MovementRequirement(from_screen_id='a', to_screen_id=None, to_screen_key='b')

and stage 2 was asked for an edge to a screen the flow did not contain. No
answer could satisfy the validator.

**Why the obvious fix was wrong.** Adding endpoints to each *batch's* evidence
makes a screen described in batch A an endpoint in batch B, so both batches were
required to return it and the combined draft carried duplicate `screen_id`s.
Seventeen long-walkthrough tests failed. The mistake was treating one set as the
answer to two questions.

**The two questions, separated** in `SourceEvidence`:

| Field | Question | Scope |
|---|---|---|
| `screens` | which screens exist, and what evidences them | the whole capture, merged into every batch via `known_screens` |
| `owned_screens` | which screens *this slice* must reconstruct | one batch; only these become `screen_requirements` |

`known_screens` is threaded exactly as `primary_host` already is, and for the
same reason: identity belongs to the capture, not to the slice looking at it. A
batch can therefore *name* a screen another batch describes — which is what
makes a cross-batch movement expressible — without being asked to describe it.

**Ownership is the plan's.** `plan_screen_batches` already guaranteed "every
screen lands in exactly one batch"; what was missing was anyone reading it as
the authority on who reconstructs what. No new mechanism, and
`evidence.owned()` is the single accessor so no caller has to remember which of
the two sets it wanted.

**Identity is not a description.** An endpoint-only screen requires nothing
inside it — `screen_requirements` yields `(key, 0, 0)` — and cites the movement
that names it, which is recorded evidence. Its controls, elements and actions
stay empty because nothing was observed; no placeholder is fabricated to make
validation pass, and a movement whose end cannot be resolved is reported with
`screen_id = None` and the recorder's own key rather than attached to whichever
screen is nearby.

**A whole capture passes neither parameter** and is unchanged, which is what
leaves the single-pass, document and transcript paths exactly as they were.

**The fixtures had the same blind spot**, again: `merged_actions_draft_data` and
`_screens_and_elements` re-derived the screen set per batch, so a batch's
scripted draft declared screens another batch owned. They now take `owned` and
`known` and mirror the production contract. A local `service_for` that scripted
one stage-2 movement batch while the service planned two also failed this way —
the shared `tests.test_flow_long_walkthrough.service_for` keeps the script and
`flow_movement_batch_max_items` consistent, and is reused rather than
reimplemented.

## 5. Canonical segment IDs

```
seg_<doc-short-id>_<ordinal>        e.g. seg_7f3a91_0004
```

* `doc-short-id` — first 6 hex characters of the document UUID, so the ID is
  deterministic for a given document.
* `ordinal` — zero-based position in the document, zero-padded to 4 digits and
  widening beyond 9999 (`0004`, `12345`).
* Maximum 64 characters, matching `source_segments.segment_id VARCHAR(64)` and
  the `Identifier` type used by the schemas.

Helpers live in `app/core/ids.py`: `make_segment_id`, `parse_segment_id`,
`is_valid_segment_id`, `doc_short_id`.

**Global uniqueness.** `segment_id` is UNIQUE across the entire table, not per
document. Two documents sharing a `doc-short-id` would therefore collide on
insert. `IngestionService._resolve_short_id_length` handles this: it checks the
derived prefix against existing segments and widens `length` until it is free.

## 6. Version promotion

`flow_versions` and `test_case_versions` are append-only, enforced by database
triggers: an UPDATE may change only `is_current` (and `updated_at`). Any other
change raises. A partial unique index (`UNIQUE (project_id) WHERE is_current`)
allows at most one current version per project, and it is **not deferrable**.

So promoting a version must, **in one transaction and in this order**:

1. Clear `is_current` on the currently-current row for that project.
2. Set `is_current = true` on the new row.

Doing it in the other order trips the unique index. Correcting content means
inserting a new version row — never updating an existing one.

**Transaction ownership.** Services flush and never commit, so both statements
land in the caller's transaction. Who that caller is depends on the entry
point:

| Entry point | Owns commit / rollback |
|---|---|
| HTTP request | The router. `get_db()` yields a session and closes it *without* committing, so a write endpoint commits once after the service returns (`app/api/v1/flow.py`, `app/api/v1/review.py`, `app/demo/router.py`). Read endpoints never commit. |
| Script, job, anything non-HTTP | `session_scope()`, which commits on success and rolls back on any exception. |

Either way a failed reconstruction leaves nothing behind: the `FlowVersion`,
the `ProcessingRun` and the `llm_calls` rows are rolled back together.

## 7. Schemas vs ORM

They are deliberately separate and must stay that way.

| | `app/schemas/` (Pydantic) | `app/models/` (SQLAlchemy) |
|---|---|---|
| Describes | Payloads: LLM output, API bodies, JSONB artifacts | Storage: tables, constraints, indexes |
| Used by | LLM layer, services, API, frontend contract | Database access only |
| Rule | Never imports `app.models` | Never imports `app.schemas` |

Importing `app.schemas` pulls in no SQLAlchemy — a test asserts this.
`SourceType` is intentionally defined in both layers, with a test that fails if
the two ever drift. `Flow` and `TestSuite` are stored as JSONB in
`flow_versions.artifact` and `test_case_versions.artifact`; services validate
with `Flow.model_validate(row.artifact)` when reading back.

**Artifact contract.** `flow_versions.artifact` holds *exactly* the `Flow`
dump and nothing else — no envelope, no traceability report, no provider or
repair metadata. This is not a style preference: the artifact is read back
through `Flow`, which forbids extra keys, so any envelope would make a stored
version unreadable. Generation metadata therefore lives in
`processing_runs.input_summary` and `llm_calls`, and the M3 and M4 request/response
envelopes in `app/flow/schemas.py` are wire contracts that are never stored.

The same mirroring rule as `SourceType` applies wherever a pure module needs a
closed value set the ORM owns: `Origin` and `RunStatus` are defined in
`app/flow/` rather than imported from `app/models/enums.py`, which would drag
SQLAlchemy into them. Drift tests pin each to its ORM counterpart.

## 8. LLM provider abstraction

`app/llm/base.py` defines the seam only: `LLMProvider` (a Protocol with
`generate_structured(schema, prompt) -> LLMResult`), plus `LLMResult` and
`LLMUsage`. It imports no vendor SDK and handles no credentials.

`AnthropicProvider` (`app/llm/anthropic.py`) implements it, and
`get_provider()` (`app/llm/factory.py`) selects one from `LLM_PROVIDER`, so no
service names a vendor. The rules it follows:

* Accept a Pydantic model class as the output schema and return a validated
  instance — it uses `client.messages.parse(output_format=...)`, the SDK's
  schema-constrained path, rather than parsing free text.
* Raise `app.core.errors.LLMError`; never leak vendor exceptions upward.
* Let the SDK client handle retries and timeouts, configured from
  `llm_timeout_seconds` and `llm_max_retries`. No hand-rolled retry loop.
* Record every call in `llm_calls`. `LLMResult` mirrors that table's columns.
* Default model is `claude-opus-5` for both flow and test generation
  (`llm_model_flow`, `llm_model_tests`). Sampling parameters are not sent:
  `temperature`, `top_p` and `top_k` are rejected by that model.

**Gemini.** `GeminiProvider` (`app/llm/gemini.py`, the official `google-genai`
SDK) is a second implementation of the same Protocol, selected with
`LLM_PROVIDER=gemini`. Anthropic remains the default and is unchanged.

* Its settings are separate: `GEMINI_API_KEY`, `GEMINI_MODEL_FLOW` and
  `GEMINI_MODEL_TESTS` (default `gemini-3.8-flash`). It never reads
  `LLM_API_KEY`, so switching provider cannot send one vendor's key to the
  other. Timeout, retries and max output tokens are shared.
* Structured output uses `response_mime_type="application/json"` plus
  `response_json_schema`. Gemini accepts only a subset of JSON Schema, so the
  schema *sent* is a reduced copy: `pattern`, lengths and defaults are dropped,
  `const` becomes a one-value `enum`, and `$ref` loses its siblings. The
  response text is then validated with `schema.model_validate_json` against
  the full Pydantic model, which remains the authority. Invalid JSON or a
  schema violation is marked `REPAIRABLE_OUTPUT`, exactly as with Anthropic.
* A blocked prompt, a safety or recitation stop, or a `MAX_TOKENS` truncation
  raises a non-repairable `LLMError`. SDK and transport failures map to the
  same controlled messages as Anthropic's. The SDK's own error text is never
  copied.
* **A truncation keeps what it produced.** `MAX_TOKENS` is the most expensive
  outcome a call has — generated and billed in full — and it used to record
  only that it had happened, so "raise the stage's ceiling" was advice with no
  number attached. `app/llm/truncation.py` now measures the partial text and
  puts the measurement on `details`: which top-level keys completed
  (`salvage_completed_keys`), which one it stopped inside
  (`salvage_incomplete_key`), and how many elements of each list are finished
  (`salvage_completed_items`). The text itself travels as `LLMError.raw_output`,
  outside `details`, so `app/flow/capture.py` can write it to the
  rejected-attempt file while a stored `error_details` never holds model text.

  Nothing is repaired, closed or accepted *at the provider boundary*: the call
  still fails there and is still not repairable, because a short collection
  made syntactically valid is still short. What uses the preserved output is
  one layer up — see **Multi-part continuation** in section 10.
* The SDK client owns retries (`attempts = LLM_MAX_RETRIES + 1`) and the
  timeout, which it takes in milliseconds.

**OpenRouter.** `OpenRouterProvider` (`app/llm/openrouter.py`) is a third
implementation, selected with `LLM_PROVIDER=openrouter`. It drives OpenRouter's
OpenAI-compatible API with the official `openai` SDK, pointed at
`https://openrouter.ai/api/v1`.

* Its settings are `OPENROUTER_API_KEY`, `OPENROUTER_MODEL_FLOW` and
  `OPENROUTER_MODEL_TESTS`. The models have **no default**, because OpenRouter
  fronts many vendors. A call with no model raises a non-repairable `LLMError`
  before any request is sent. As with Gemini, it reads only its own key: never
  `LLM_API_KEY` and never `OPENAI_API_KEY`.
* Structured output is `response_format={"type": "json_schema", ...}` with the
  full Pydantic schema, plus `provider.require_parameters: true`. That makes
  OpenRouter route only to upstreams that honour `response_format`. `strict`
  is off: OpenAI-style strict mode requires every property to be required,
  which `Flow` is not. The reply is validated with `schema.model_validate_json`,
  the same contract step as Gemini's. Invalid JSON or a schema mismatch is
  marked `REPAIRABLE_OUTPUT`. A single Markdown code fence around the JSON is
  unwrapped before validation.
* OpenRouter can report failures inside an HTTP 200: an `error` body with no
  `choices`, or `finish_reason: "error"`. Both raise a non-repairable
  `LLMError`, as do `length` truncation, `content_filter` and a refusal. HTTP
  errors map to controlled messages, including 402 (insufficient credits) and
  503 (no upstream satisfies the routing). The upstream's own error text is
  never copied.
* The SDK client owns retries and the timeout (`LLM_MAX_RETRIES`,
  `LLM_TIMEOUT_SECONDS`).

Whichever provider is selected, the flow service is unchanged: its `Flow`
re-check, traceability validation, bounded repair and `llm_calls` audit apply
to every provider.

**Vendor-free import boundary.** `import app.llm` must not import any vendor
SDK. The package resolves `AnthropicProvider`, `GeminiProvider`,
`OpenRouterProvider` and `get_provider` lazily (PEP 562), the factory imports its builder inside the
function, and each provider imports its SDK inside `_build_client` — after
validating that a key is configured, so a misconfigured environment fails
without loading the package at all. A test asserts session-wide that
`anthropic` never reaches `sys.modules`, which is why tests needing the real
SDK run it in a subprocess. The Gemini and OpenRouter tests follow the same
rule for `google.genai` and `openai`.

No orchestration framework (LangChain, LangGraph) and no broker (Kafka, Redis,
Celery) is used in Phase 1. The pipeline is ordinary Python calls inside one
process.

### 8a. What a provider refusal means

**The failure this exists for.** A 30-page PDF reconstruction was refused with
`provider rejected the credentials`. The credentials were fine: Application
Default Credentials loaded, Google accepted a token refresh, the ADC-discovered
project matched the configured one, and a live call had succeeded one second
earlier in the same run. What Vertex actually said was

    Spend cap breached for project: projects/… for service: aiplatform.googleapis.com

which arrives as HTTP 403 `PERMISSION_DENIED`. Two defects compounded:

1. `app.llm.gemini` mapped **every** 401 and 403 to a credential rejection;
2. it then skipped `_provider_reason` for that message — so the one sentence
   naming the real remedy was discarded by the code that had mislabelled it.

The operator was sent to check a credential that was never in question, and the
actual fix (raise the project's spend cap) appeared nowhere.

**The contract.** `app.llm.provider_auth` decides what a refusal means, once,
for every provider. `RejectionCause` has one value per *operator action* —
`missing_credential`, `invalid_credential`, `expired_credential`,
`wrong_auth_mode`, `insufficient_permission`, `billing_blocked`,
`service_disabled`, `invalid_project`, `invalid_location`, `unsupported_model`,
`rate_limited`, `network`, `timeout`, `service_failure`, `bad_request`,
`unknown` — and `AUTH_FAILURE_CAUSES` is the subset that is genuinely about who
is calling. A 403 is **never** in it by default: the caller *was* identified,
so what failed is what they may do or who can be billed.

| Input | Supplied by | Used for |
|---|---|---|
| status code, status name, provider prose | the provider's own response | the cause |
| exception class names | the SDK | transport failures, which have no status |
| `credential_configured` | `Provider.credential_configured(settings)` | refines `invalid` to `missing`, and nothing else |

Prose only **subdivides** an already-ambiguous status; it never overrides one.
`credential_configured` is a refinement rather than a short circuit — checked
first, it reported "no credential is configured" for a rate limit, a timeout and
a server error alike.

**Why one module.** The three clients had three opinions about the same codes:
`openrouter` separated billing (402) from permission (403) from authentication
(401); `anthropic` treated 401 as credentials and said nothing about 403;
`gemini` called both credentials. A refusal's meaning is a property of the
refusal, not of which client received it. Each provider still supplies only what
it alone knows — its exception shapes, and in Gemini's case that AI Studio
reports a bad key as `400 INVALID_ARGUMENT` / `API_KEY_INVALID`. Provider-
specific *wording* is kept where it is better than a generic sentence
(OpenRouter's "insufficient credits" at 402, "no provider endpoint available" at
503); what is shared is the cause.

**Secrets.** The provider body is now kept for every refusal, which is strictly
safer than the rule it replaces. `redact` removes the deployment's own secret by
equality and known credential shapes by pattern; `mentions_credential` withholds
the message entirely when it names a key, whatever the cause; and an
authentication cause withholds it regardless. A generic "40+ word characters"
pattern was tried and removed — it replaced whole messages with `[redacted]`,
destroying the diagnosis. Breadth in a redactor is paid for in exactly the
information an operator needs.

**Diagnostics.** `app.diagnostics._AUTH_GUIDANCE` turns the cause into a summary
and a next step, per cause, keyed by the string value so the API layer pulls in
no provider package. The `billing_blocked` entry deliberately says nothing about
checking credentials.

**Known gap, not fixed here.** A failed call leaves no `llm_calls` row. The
service builds `LLMCall(status=FAILED)` and `flush`es it inside the run's
transaction, which the router rolls back; `record_failed_run` then writes
`processing_runs.error_details` on a second connection. So the diagnosis
survives in full — provider, model, auth mode, project, location, status,
`rejection_cause`, `auth_failure` — and the per-call audit row does not: 251
`succeeded` rows and 0 `failed` rows across 5 failed runs. Closing it means
carrying the call payload on `_FailedRun` and writing it beside the run update,
which is a change to the failure-persistence path rather than to authentication.

## 9. Ingestion (M2)

```
RawInput → InputAdapter → NormalizedDocument → segmentation → SourceSegment rows
```

| Module | Responsibility |
|---|---|
| `base.py` | `RawInput`, `TextBlock`, `NormalizedDocument`, the `InputAdapter` Protocol |
| `normalize.py` | Decoding (with encoding fallback and binary rejection), Unicode NFC, newline and whitespace normalization, paragraph splitting |
| `segmentation.py` | Sentence splitting and deterministic grouping into `SegmentDraft`s |
| `registry.py` | Ordered, first-match adapter selection |
| `adapters/` | One module per input type. **Pure text processing — no SQLAlchemy, no session** |
| `service.py` | The only DB-aware module: `Document` + `SourceSegment` persistence |

**Adapters.** Each declares `can_handle(raw)` and `normalize(raw)`. Selection
order is pdf → docx → json → markdown → transcript → txt → paste, with paste
as the fallback for text with no stronger signal. Evidence is weighed in the
order: file extension, media type, caller-declared type, content sniffing.

**Audio input.** Transcribing is a network call, so audio has no adapter
either — for the same reason a walkthrough does not. `app.transcription` owns
the seam: an `AudioTranscriber` turns bytes plus a media type into a
`TranscriptionResult`, and `app.ingestion.audio` turns that into one *atomic*
block per utterance, keeping `start_time`, `end_time`, any `speaker` the
provider reported and the detected `language`. `IngestionService.ingest_audio`
transcribes before writing anything, so a failure leaves nothing behind.

`source_type` is `AUDIO`, which the enum already had, so no migration.

The first provider is Gemini, built from `app.llm.gemini.build_gemini_client` —
the same function the flow provider uses, so Vertex-vs-AI-Studio, the project,
the location and the key are configured once. The model is
`GEMINI_MODEL_TRANSCRIPTION`. The transcription seam is deliberately *not*
`LLMProvider`: that contract is "prompt in, schema-constrained model out",
which says nothing about bytes, media types or timestamps.

**Languages.** The transcript is the source material, so it is never
translated: Tamil stays in Tamil script and Hindi/English code-switching stays
mixed. `LanguageHint` (`auto`, `english`, `hinglish`, `tamil`) is an
*application-level* hint that steers the transcription prompt — `hinglish` is
not a provider language code and is not presented as one. Detected language is
kept per segment in metadata, falling back to the document's dominant language
with `language_scope: "document"` so the distinction survives. `speaker` and
`end_time` are left null rather than guessed; an invented timestamp or identity
would be cited as evidence. M3's prompts carry a shared `LANGUAGE_RULES`
section so the model reasons across languages without translating a segment or
weakening `source_refs`; IDs it mints stay ASCII slugs, because `Identifier` is
ASCII-only.

**Live walkthrough input.** A browser walkthrough cannot be an adapter —
adapters are pure functions of bytes, and driving a browser is interactive and
stateful. It is therefore split at a file boundary: a recorder (Playwright,
outside `app/ingestion/`) writes a `*.walkthrough.json` capture, and
`WalkthroughAdapter` ingests that capture like any other upload. The capture is
the seam, so everything from capture to `SourceSegment` is testable with no
browser installed.

A capture holds three kinds of ordered observation — `screen` (URL, identity,
headings, form controls, buttons, links, visible text), `action` (verb plus
target role and name) and `navigation` (transition plus the action that caused
it). Each becomes one *atomic* block rendered to a deterministic sentence by
template, never by a model. `screen_key` normalises the URL path (query
dropped, record ids masked) so revisiting a screen yields one identity.

The recorder is `app/walkthrough/` and is the only place Playwright appears.
It launches a headed Chromium, injects an observer script that reports clicks,
changes and submissions through an exposed binding — event-driven, so nothing
is polled or inferred — and identifies controls by ARIA role and accessible
name, which is what future test execution would locate by. Playwright is an
optional dependency:

```bash
pip install -e ".[walkthrough]"
python -m playwright install chromium
python -m app.walkthrough.record --url https://example.com/login \
    --out login.walkthrough.json
```

Then upload `login.walkthrough.json` to `POST /demo/ingest/file`. Recording and
ingestion are separate processes joined only by that file, which is why the
whole ingestion path is tested without a browser. **Test execution against
approved cases is a separate future capability; the recorder only observes.**

Segments are `source_type = html` with `input_format: "walkthrough"` in
metadata, for the same reason JSON reuses an existing type: `source_type` is a
native PostgreSQL enum, so a new value would need a migration.

**Privacy.** The capture contracts have no field for a typed value, cookie,
token or header, and forbid unknown keys — so a recorder cannot persist a
password even by mistake. `fill` records *that* a field was filled, never what
was typed.

**What each adapter preserves:** PDF keeps 1-based page numbers; DOCX keeps
paragraph styles and table rows; Markdown keeps the enclosing heading, keeps
fenced code whole, and keeps each list item whole with its own marker;
transcripts keep speaker and timestamps, filling `end_time` from the next
utterance; JSON keeps every unrecognized record field as metadata.

Headings, Markdown list items, DOCX table rows and fenced code are `atomic`
blocks: segmentation keeps them whole rather than splitting them into
sentences. A list item needs this because its marker is part of the claim —
collapsed into prose, `"3. "` reads to the sentence splitter as a boundary,
which would leave one segment ending on a bare numeral and the item's text
beginning the next.

**Segmentation.** Deterministic, no model involved. Blocks are segmented
independently, so a segment never spans two pages or two utterances. Within a
block, prose is split into sentences (abbreviations and initials guarded) and
packed greedily into segments of 1-3 sentences and 50-300 characters; an
over-long sentence is split on word boundaries; a short trailing segment is
merged back when it fits; blocks marked atomic (code, table rows, headings)
stay whole. Ordinals run 0..n-1 across the document in reading order.

**Persistence.** `IngestionService.ingest()` normalizes and segments *before*
writing anything, so a bad input leaves no `Document` row. It mints IDs with
`app/core/ids.py`, never by formatting strings, and implements the short-ID
collision rule from section 5: it widens the doc-short-id until no other
document owns that prefix. It flushes but never commits — the caller owns the
transaction via `session_scope()`. Passing `document_id` re-ingests a
document, replacing its segments.

**JSON and `source_type`.** The enum has no `json` value, because JSON is a
container rather than a kind of source material, and adding one would mean a
migration to an approved schema. The JSON adapter therefore treats the payload
as an envelope: the envelope or each record names an existing `source_type`
(default `text`), and `input_format: "json"` is recorded in metadata.

**Not part of M2:** file upload endpoints and on-disk storage of the original
file. `storage_path` currently records a logical `inline://<adapter>/<name>`
locator; the upload API (Dev C) will supply real paths.

## 10. Flow reconstruction (M3)

```
SourceSegments → prompt → LLM → Flow → traceability → FlowVersion
```

| Module | Responsibility |
|---|---|
| `prompt.py` | System prompt, segment rendering, deterministic ordering, the segment budget, the repair prompt. **Pure** |
| `traceability.py` | The path-aware walker and the single-artifact checks in section 4 (all kinds except `dropped_refs`). **Pure** |
| `schemas.py` | M3 request/response envelopes, plus the M4 review/approval envelopes. Never stored. **Pure** |
| `service.py` | Reconstruction: runs, LLM calls, and the AI-generated version |
| `versioning.py` | Shared `flow_versions` lineage and promotion (`append_version`), used by both M3 and M4, plus the M4 `require_current_version` precondition and `version_summary` |
| `review.py` | M4 edit validation: traceability under `human_edited` + the `dropped_refs` rule. **Pure** (section 11) |
| `review_service.py` | M4: validates a human edit and appends it as a new version (section 11) |
| `approval_service.py` | M4: records verdicts in `approval_records`; reads the approved flow (section 11) |
| `scope.py` | M4: project lookup and the project's allowed segment IDs, shared by both review services |

The HTTP layer is `app/api/v1/flow.py` (M3) and `app/api/v1/review.py` (M4).

Importing any of the pure modules pulls in no SQLAlchemy, no FastAPI and
no vendor SDK; tests assert this in a clean interpreter.

**Prompting.** The catalogue renders each segment as `[id] (type, ordinal,
page, timing, speaker) text`, with the text verbatim — it is the evidence a
`source_ref` points at. Ordering is deterministic (by document, then position),
so the same project always produces the same prompt. `PROMPT_VERSION` is
recorded in `llm_calls.request_metadata` so a stored flow can be traced to the
prompt that produced it.

**Budget.** `FLOW_MAX_SEGMENTS` (default 400) caps the catalogue. Over the cap
the prompt layer *raises* rather than truncating: silently dropping segments
would produce a flow whose `source_refs` no longer describe the whole input.

**Output ceilings are per purpose, and one of them is derived.** Each stage
chooses its own `max_output_tokens` — the generic `LLM_MAX_OUTPUT_TOKENS` is
only the fallback for a call that selects nothing. Two of them must agree:
a test-generation repair returns the **whole corrected suite**, not a patch, so
its ceiling has to be at least what the first call was allowed to produce.

That relationship used to be a comment. `TESTGEN_REPAIR_MAX_OUTPUT_TOKENS` was an
independent setting carrying its own literal 16,000, described as "equal to the
initial ceiling" — two numbers documented as one, with nothing making them one.
Raising `TESTGEN_MAX_OUTPUT_TOKENS` to 40,000 desynchronised them silently, and
a live run on 2026-10-23 paid for it: the generation went out at 40,000, the
repair at 16,000, and the repair truncated at 15,983 with `MAX_TOKENS`.
Truncation is not repairable, so that call was unrecoverable the moment it was
sent. Both were billed.

The repair ceiling is now `int | None`, resolved once in
`Settings._resolve_output_ceilings`: unset it follows the generation ceiling, and
an explicit value still wins so a deliberate deviation stays available.
`Settings.testgen_repair_output_ceiling` is the typed accessor every caller
uses, because re-applying the fallback at each call site is how the two numbers
drifted in the first place.

**`LLM_MAX_OUTPUT_TOKENS_SUPPORTED` bounds all of them.** Every per-purpose
ceiling is checked against it at construction, so a ceiling the provider would
refuse fails at startup naming the offending setting rather than on a call that
has already been priced, reserved and sent — this project has seen the provider
reject a large constraint value with a bare `400 INVALID_ARGUMENT` and no
explanation. It is **refused, never clamped**: clamping would make
`GET /api/v1/llm/configuration` and preflight report a ceiling the provider was
never asked for, which is the class of mismatch the setting exists to prevent.
Its default is the highest value this deployment has a *recorded* success at
(40,000, from that same failed run's generation call, which the provider
accepted and answered normally), not a vendor figure taken on trust.

Both endpoints report the effective per-purpose ceilings — `/llm/configuration`
for the deployment and `GET /projects/{id}/tests/preflight` as
`output_token_ceilings` for the calls a generation will actually make.

**Money is bounded at three levels, in one reservation.** They are different
promises, and a forensic audit found them being read as one:

| level | scope | ceiling | where it lives |
|---|---|---|---|
| deployment | every project, every modality, forever | `LLM_PROJECT_MAX_COST_INR` (or the clearer `LLM_DEPLOYMENT_MAX_COST_INR`) | `llm_budget_ledger` row named by `LLM_BUDGET_SCOPE` |
| project | one project id | `LLM_PER_PROJECT_MAX_COST_INR` (optional; accounting-only when unset) | row `<scope>:<project uuid>` |
| run | one reconstruction or one generation | `LLM_MAX_COST_INR_PER_RUN` | in memory, `app.llm.context` |

`app.llm.ledger.ProjectBudgetLedger.reserve` checks all three in a single
transaction with every row locked `FOR UPDATE`, so a call is refused by whichever
binds first and nothing is claimed anywhere when one of them refuses. Which
project and which run come from `app.llm.context`, not from arguments: the guard
lives at the provider seam (`app.llm.factory` wraps every provider) precisely so
no caller has to remember it, which means no caller can be asked to pass them.

**The secondary envelopes are derived from the money ceiling, for the same
reason the repair ceiling is.** Alongside the three money ceilings, the
deployment level carries a call envelope and an output-token envelope
(`LLM_PROJECT_MAX_CALLS`, `LLM_PROJECT_MAX_OUTPUT_TOKENS`). They are **not** the
budget: money binds first in every priced scenario, and these exist for the one
configuration where it cannot — a rate card misconfigured to zero, where cost is
structurally incapable of refusing anything and they are the only guard left.

That made their sizing a relationship, not a number: a backstop belongs just
*above* what the money ceiling buys outright. Far beyond it and it is dead
weight (3,000,000 against a ₹400 ceiling enforced nothing, which is why it was
lowered). Below it and the backstop becomes the guard that binds first, which
inverts which ceiling is in force.

That relationship was also only a comment. Both settings carried literals sized
against ₹400 — 400 calls and 1,400,000 tokens — while describing themselves as
sized against "what the money ceiling can buy". Raising the ceiling to ₹1,000
desynchronised them exactly as `TESTGEN_REPAIR_MAX_OUTPUT_TOKENS` had
desynchronised from the generation ceiling: ₹1,000 admits 3,333,333 output
tokens, the envelope still stopped at 1,400,000, and every call made after the
raise was held to a backstop 1,933,333 tokens below the ceiling it was reported
against. Nothing failed, because enforcement was off — the inversion was silent
and would have surfaced as an unexplained refusal.

Both are now `int | None`, resolved once in `Settings._resolve_budget_envelopes`:

| unset | derived from |
|---|---|
| `LLM_PROJECT_MAX_OUTPUT_TOKENS` | the ceiling's affordable quantity × 1.05 — ₹1,000 ⇒ 3,500,000 |
| `LLM_PROJECT_MAX_CALLS` | one call per unit of currency — ₹1,000 ⇒ 1,000 |

`Settings.llm_project_output_token_envelope` and
`Settings.llm_project_calls_envelope` are the typed accessors the ledger reads,
so no layer re-applies the fallback. Three details are deliberate:

- **Which money ceiling** they size against is resolved once too, in
  `Settings.deployment_max_cost_inr`. `LLM_DEPLOYMENT_MAX_COST_INR` is the same
  allowance under an accurate name and wins when set, and a second copy of that
  precedence rule in the ledger would be the original drift in a new disguise.
- **An explicit value is honoured, not refused** — unlike a per-purpose output
  ceiling above the model's maximum. A deployment may genuinely want token
  exposure to bind before cost. But that is the state in which every cost figure
  reads as headroom that cannot be spent, so it is reported:
  `GET /api/v1/budget` carries `envelope_basis`, whose `binds_before_cost` is
  the field to read and whose `*_derived` flags say which numbers follow the
  ceiling.
- **A zero output price falls back to the historical literals**, because it is
  the one case the derivation cannot express — nothing divided by a zero rate is
  finite — and also the only case these envelopes exist for. The guard meant to
  catch that misconfiguration must not be unbounded by it.

Derivedness is tracked in private attributes rather than `model_fields_set`:
assigning the resolved value inside the validator *adds* the field to
`model_fields_set`, so after resolution a configured envelope and a derived one
are indistinguishable by that route — the same trap, in a different disguise, as
the one `_resolve_output_ceilings` documents keying off `None` to avoid.


**A whole plan is priced before its first call.** `LLM_PREFLIGHT_ENABLED` makes a
run whose shape is known - a batched document reconstruction, a chunked
transcript, a test generation - price every call it intends to make at that
call's output ceiling and refuse the run if the remaining allowance cannot cover
it (`stage: "budget_preflight"`, `nothing_was_spent: true`). Call-by-call
admission cannot do this by construction: it only ever knows about the call in
front of it, which is how a six-batch reconstruction once paid for batch 1 and
was refused at batch 2. Checkpointed units that will be *reused* are deliberately
not priced, so a resumption is cheaper because the earlier work survived.

**Enforcement is a separate switch from accounting**, and it is currently
**off**: `LLM_BUDGET_ENFORCED=false`, a deliberate development decision while
the priority is working reconstruction and test generation, with Google Cloud
Console billing managed separately. While it is off, no ceiling at any level may
refuse a call and the plan preflight cannot refuse a run - but every reservation
is still taken and reconciled, so the ledger keeps accumulating real token counts
and estimated cost both deployment-wide and per project, and `llm_calls`,
`flow-telemetry`, the run summaries and the budget endpoints are unaffected.

It **overrides every other budget setting**, which is the point: a stale ceiling
left in an `.env` must not be able to block a run by surprise.
`llm_budget_enforced` is read in exactly one place per level -
`ProjectBudgetLedger._claims` passes every ceiling as `None` when it is off, and
`RunCostEnvelope.claim(enforce=False)` records without refusing - so there is no
second code path to drift. To restore protection, set it to `true`; the ceilings
are still configured and nothing else changes.

**Every figure is an estimate, not an invoice.** It is `app.llm.pricing` applied
to the token counts the provider reported, against a rate card in configuration.
`GET /api/v1/budget`, `GET /api/v1/projects/{id}/budget` and
`GET /api/v1/llm/configuration` report it read-only, each payload carrying
`cost_basis` to say so, and `safe_remaining` withholds
`LLM_BUDGET_SAFETY_RESERVE_INR` on top.

**Response-schema size is measured per request, not assumed.** Two staged
requests build their response schema at runtime and both grow with the input,
so both can be refused outright by the provider with `400 INVALID_ARGUMENT` —
which costs the whole run, every earlier batch already paid for. Each has a
planner that builds both candidate schemas, profiles the reduced form each
would post (`app/llm/request_guard.py`), prefers the stricter one whenever it
measures inside what this deployment has *observed* the provider accept, and
keeps the other built so a refusal costs no extra measurement:

| stage | strict schema | compact alternative | planner |
|---|---|---|---|
| stage 2, navigation | `oneOf` per screen — refuses a cross-screen `action_id` while decoding | flat shared enums | `app/flow/navigation_schema.py` |
| stage 1b, actions | `enum` of the screen's element ids — refuses an undeclared `element_id` while decoding | `element_id` as a plain `Identifier` | `app/flow/action_schema.py` |

In both cases the compact schema changes only *when* a bad reference is caught:
the closed set is still closed, enforced on the parsed response, and a
violation is a repairable output failure the stage's own bounded repair
handles. **Neither ever reduces what is asked for** — the compact stage-1b
schema drops the enum, not the elements, so every element a 222-wide screen
declares stays in the prompt and stays legal. Narrowing the list to fit a
request would make a wide screen unreconstructable, which is the failure the
planner exists to prevent.

`SchemaBudget` carries observations with their provenance, never vendor limits.
Its `max_enum_values` bound exists because the four aggregate bounds missed a
real refusal: a YouTube Music `watch` screen's stage-1b request was 5,225 bytes
with 3 `anyOf`, 2 `enum` keywords and depth 8 — inside every one of them — and
one enum of 222 values. The same run had the same request accepted at 125 and
73 values, which is a controlled comparison and is why the bound sits between.

**Multi-part continuation.** A stage whose answer does not fit one response is
finished in parts rather than lost. `app/flow/continuation.py` owns it and
`_run_stage` opts a stage in by passing a `ContinuationContract`; the two loops
nest in the order that makes sense — continuation handles "the answer did not
fit" inside one attempt, bounded repair handles "the answer was wrong" across
attempts.

| stage | collection(s) | identity | also contributed |
|---|---|---|---|
| stage 1, screens | `screens` | `screen_id` | `rules`, `source_refs` |
| stage 1b, actions | `actions` | `action_id` | — |
| document stage 1 | `screens` | `screen_id` | `rules`, `source_refs`, `supporting_quotes` |
| **test generation** | `qa` **and** `developer` | `test_id` | — |

Test generation is declared by `app/testgen/service.py::SUITE_CONTINUATION`
rather than in `CONTINUABLE_STAGES`, because its loop is its own
(`_generate_valid_suite`, with the draft-resume path `app/testgen/drafts.py`
already in it). It is the case that needed two *identified* collections: a
suite answers with `qa` and `developer`, both keyed by `test_id`, and neither
is subordinate to the other — so `developer` is an `also` and not a
`secondary_collection`, because a secondary is unioned by value, which
de-duplicates an exact repeat and would silently accept a *revised* case under
an id already held. `test_id` is unique across the whole suite, so an id
arriving in the other list is the same case moved rather than a new one, and
`ContinuationState.holds` checks across both.

It is also where the cost is highest: a suite is the largest single output in
the system, and on 2026-10-23 a live run's generation went out at 40,000
tokens, its repair at 16,000, and the repair truncated at 15,983 —
unrecoverable the moment it was sent, with every case it had written discarded.

A stage absent from both declarations is not continued and behaves exactly
as it did before. Stage 2's navigation is deliberately absent: an edge has no
id of its own, so an exclusion list would have to carry whole edge bodies —
which is the size problem a continuation exists to escape. A navigation answer
that does not fit needs a smaller batch, which `_batched_navigation` provides.

**No provider here exposes a resume**, so a continuation is an ordinary
structured call whose *prompt* carries an exclusion list
(`build_continuation_prompt`): the same system prompt and the same catalogue,
plus the identities already accepted and an instruction not to repeat them. It
is explicitly not a repair prompt — telling a model its truncated answer was
"rejected" and resending the whole request is how the first six screens get
paid for twice and the answer runs out of room in the same place.

Seven properties it is built around:

* **Nothing completed is asked for twice**, and the accumulator does not trust
  that instruction to have been followed: an item whose identity is already
  held is discarded, so a model that re-sends everything cannot inflate the
  result.
* **Nothing incomplete is accepted.** `extract_complete_items` finds each
  element's offsets and re-parses that exact slice, so a half-written item is
  absent rather than guessed; each one is then validated through the stage's own
  item model, and a failure is recorded as that part's problem.
* **The combined result faces the whole contract.** `merge` rebuilds one
  instance of the response model, so the schema, the minimums and the
  cross-reference rules apply to the total — and the stage's own `finalize`
  (traceability, `validate_completeness`, the coverage checks) runs on the
  merged artifact without knowing a continuation happened.
* **A continuation part is asked against the collection alone**
  (`continuation_part_model`), because the real model carries
  `min_length=len(requirements)` and a correct answer of two screens would
  otherwise fail on arrival. Nothing is weakened: that model never judges the
  answer, `merge` does.
* **Disagreement is a conflict, not last-write-wins.** Two parts giving
  different bodies under one identity, or different values for one field, stop
  the continuation and say which.
* **Progress is the bound, not a part count.** There is deliberately no
  `max_parts` — a cap on parts is a cap on output. The loop ends when a part
  adds no new item, which is what makes it total, and what bounds spend is the
  run's own configured budget, enforced where every other call is:
  `_call_provider` reserves before each part and `BudgetExceededError`
  propagates untouched.
* **It survives the process dying.** Each part is written through
  `CheckpointStore.record_continuation` as a **`PENDING`** chunk, on its own
  transaction. `PENDING` is the safety argument: every restore path
  (`reusable`, `reusable_index`, `reusable_for_project`) filters on
  `COMPLETED`, so no partial collection can be mistaken for a finished batch,
  and only `continuation_for` reads it — gated on a fingerprint of the request
  (segments **plus** prompt version), because continuing an answer to a
  different question is worse than starting over. When the unit finishes,
  `record_completed` upserts the same row to `COMPLETED` with the real
  artifact, so the envelope is superseded rather than garbage-collected.

A continuation that cannot finish raises `IncompleteOutput`, an `LLMError`
subclass — so the router's 502 mapping, `app/diagnostics.py` and
`app/flow/failures.py` all treat it as the provider failure it is
(`output_truncated`, billed, neither retryable nor repairable). It carries the
accepted items on `state`, flat `continuation_*` counts for the API, and the
per-part history on `details` for the run's own `error_details`.

**Bounded repair.** When an attempt produces unusable *output*, the service may
re-ask at most `FLOW_REPAIR_ATTEMPTS` times (default 1, `0` disables). The
bound is a `range`, never an open loop, so the total number of provider calls
is always `FLOW_REPAIR_ATTEMPTS + 1`. The repair prompt resends the catalogue —
the seam is single-shot and carries no conversation state — plus the rejected
flow and the structured problem list, so the JSON paths resolve to something
the model can see. Problems come from the validator's report, never from a
scraped exception string.

Only bad output is repaired:

| Repaired | Not repaired |
|---|---|
| Traceability failures | Auth, rate limits, timeouts, connection failures |
| Output that fails `Flow` validation, including the cross-reference rules a JSON schema cannot express | A refusal, or a `max_tokens` truncation — asking again cannot fix either, and the repair prompt is *larger* |

A `max_tokens` truncation on a **continuable** stage is handled before it
reaches this table: it becomes a part, and only a continuation that cannot
finish arrives here as `IncompleteOutput` — still not repaired, for the same
reason.

The provider marks the difference with `REPAIRABLE_OUTPUT` in
`LLMError.details` (`app/llm/base.py`), keyed on a pydantic `ValidationError`
rather than on SDK exception names, so the service never inspects vendor types.

**Persistence.** Every provider call is audited in `llm_calls` — returned calls
as `succeeded`, raised ones as `failed` — with `purpose` distinguishing
`flow_reconstruction` from `flow_reconstruction_repair`. The service owns the
`ProcessingRun`, flushes without committing (section 6), and writes the
`FlowVersion` only after both validators pass, so no invalid version is ever
stored or promoted.

**A failed run's terminal state.** A *staged* run commits its `processing_runs`
row before batching, so that `processing_run_chunks` has something to reference
(`app/flow/checkpoints.py`). That row therefore **outlives** a failure the
router rolls back — and for a while nothing finished it off, so a refused run
stayed `status = 'running'` with `error_message` and `completed_at` null
indefinitely, which is the processing status the API serves.

`CheckpointStore.record_run_failed` closes that, and three things about how are
load-bearing:

* **It is called by the router, not the service.** `reconstruct` parks the
  facts on `_pending_failure` and `app/api/v1/flow.py` calls
  `service.record_failed_run()` after `db.rollback()`. The write must be on a
  second connection — the first is the one being rolled back — and the
  reconstruction's session holds the `processing_runs` row lock until it ends,
  so writing from inside `reconstruct` makes the request wait on a lock it is
  itself holding. It deadlocks; this ordering is what avoids it.
* **Both updates are conditional**, so the operation is idempotent and safe to
  reach twice: the run moves only from `running`/`queued`, so a `succeeded` run
  can never be relabelled failed, and the project's status is restored only
  while it still reads `flow_generating`, so a project a later run has already
  carried forward is left alone.
* **The project is restored, not failed.** `ProjectStatus` has no failure value
  and inventing one would mean a native-enum migration plus every reader
  deciding what it means. A failed reconstruction returns the project to the
  status it held before the run, so the run carries the failure and nothing
  downstream learns a new state.

A failed run still writes no `FlowVersion` and clears no `is_current`, so a
flow that was already current survives untouched —
`tests/test_flow_api.py::test_a_failed_run_does_not_hide_the_flow_that_was_already_current`.
`GET .../flow` answering 404 after a failed run therefore means "this project
has no flow", never "the flow was lost".

**API.** `POST /api/v1/projects/{id}/process` reconstructs;
`GET .../flow`, `.../flow/versions` and `.../flow/versions/{version_no}` read
back. The router is thin: it validates scope, calls the service, maps errors
(404 not found, 422 traceability/validation, 502 provider) and commits once.

**Not part of M3:** human review and approval of a flow (M4, section 11), and
test generation (M5). An AI-generated version becomes `is_current` on write so
the flow is retrievable. Being current does not mean it is approved: approval
is a separate, explicit act (section 11).

## 11. Human review and approval (M4)

**Status: implemented.** Human edits and approvals of flows are live.

```
FlowVersion (current)
  ↓
human review / edit          whole Flow submitted, based on base_version_no
  ↓
deterministic traceability   app/flow/review.py — no model involved
  ↓
new FlowVersion              origin = human_edited, parent = the edited version, promoted to current
  ↓
human verdict                approved · rejected · changes_requested, on one exact version_no
  ↓
approval_records             append-only audit row; the artifact is untouched
  ↓
approved Flow                GET .../flow/approved — what the next phase consumes
```

Editing and approving are separate steps. A reviewer may approve the current
version as it is, or edit it first and then approve the new version.

**API** (`app/api/v1/review.py`):

| Endpoint | Does | Success |
|---|---|---|
| `POST /api/v1/projects/{project_id}/flow/versions` | `FlowEditRequest` (`flow`, `base_version_no`, optional `created_by`) → a new `human_edited` version | 201 `FlowVersionDetail` |
| `POST /api/v1/projects/{project_id}/flow/approvals` | `ApprovalRequest` (`version_no`, `action`, `actor`, optional `comment`) → one `approval_records` row | 201 `ApprovalResponse` |
| `GET /api/v1/projects/{project_id}/flow/approved` | The most recently approved version, with its approval | 200 `ApprovedFlowDetail` |

The router is thin, like M3's. It calls `FlowReviewService` or
`FlowApprovalService` and maps domain errors by type: `NotFoundError` → 404,
`VersionConflictError` → 409, and `TraceabilityError` or any other `AppError` →
422. Each write endpoint then commits once. It does not catch `ValueError`
broadly, because a corrupt stored artifact raises a pydantic `ValidationError`,
which is a `ValueError`. Catching it would report that artifact as "not found"
instead of failing loudly. The read endpoint never commits. `created_by`
defaults to `human` when a request gives none.

**Invariants.**

* **FlowVersions stay immutable.** A human edit never updates a row. It
  appends a new `FlowVersion` with `origin = human_edited` through the same
  `append_version` that M3 uses, so `version_no` is `max + 1` and
  `parent_version_id` points at the edited version. Only `is_current` moves on
  the parent, following the clear-then-promote order in section 6. Lineage is
  always a chain.
* **Stale writes are rejected.** Edits and approvals share
  `require_current_version`. A version number that does not belong to the
  project gives 404; one that exists but is no longer current gives 409, with
  `current_version_no` in the details. A reviewer can therefore never
  overwrite, or pass a verdict on, a version that has since been superseded.
* **AI traceability cannot be silently dropped.** `validate_edit` runs
  `check_traceability` with `origin = human_edited`, which keeps the
  exemptions for unsourced items and missing inference reasons. It adds the
  `dropped_refs` rule: an item present in both the parent and the edit may not
  lose a valid ref it already had. Items are matched by identity, not by
  position. Deleting an item, adding refs, and removing a ref that was invalid
  in the parent are all still allowed. A failing edit gives 422 and nothing is
  written.
* **Approval creates no version.** A verdict writes one row to the
  append-only `approval_records` table and nothing else. No version is created,
  promoted or demoted, the artifact is unchanged, and the project status is
  left alone. Repeating a verdict appends another row. A later rejection does
  not undo an earlier approval.
* **Only approval vouches for the artifact.** `approved` requires the stored
  artifact to parse as a `Flow` and to pass `validate_traceability` under its
  own origin. If the artifact is untraceable, the request fails with 422. If it
  is corrupt, the `ValidationError` is raised rather than mapped. In both cases
  no row is written.
* **Rejections always record.** `rejected` and `changes_requested` do not
  require the artifact to parse or to be traceable, since a reviewer must be
  able to reject a flow *because* it is broken. For an unreadable artifact the
  response's version summary reports zero counts.
* **The approved flow may not be the newest.** `GET .../flow/approved` returns
  the version from the latest `approved` record, ties broken by `version_no`.
  That version may have been edited or regenerated since; what is returned is
  the version a human signed off.
* **No LLM.** Review and approval are decided by rules. Neither calls a
  provider, and neither creates a `ProcessingRun` or an `LLMCall`. The
  endpoints need no API key.

## 12. Deferred

### Landed since this table was written

Kept rather than deleted, because a reader who knew the old table needs to see
that these moved rather than wonder whether they were dropped.

| Item | Where it landed |
|---|---|
| Adapters for `SourceType.XLSX`, `CSV`, `HTML` | `app/ingestion/adapters/{xlsx,csv,html}.py`, with `app/ingestion/limits.py` guards and `tests/test_ingestion_tabular_markup.py` |
| Test generation service | `app/testgen/service.py` (M5) |
| Traceability enforcement for `TestSuite` | `app/testgen/traceability.py`; section 4 now covers suites as well as flows |
| `processing_runs.test_case_version_id` | Migration `9a1c4e7b52d8`; a generation run records the artifact it produced |
| Excel export, remaining API routers | `app/testgen/export.py` (M6); `app/api/v1/` carries flow, review, tests, test-review, evidence, budget and execution |
| Execution of an approved suite | `app/execution/` — `EXECUTION_MODE=http` against `backend-execution/`, or `local` against the vendored runner |

### Still deferred

| Item | Note |
|---|---|
| File upload endpoints and real `storage_path` values | Ingestion accepts bytes and does not write uploads to disk. `Settings.storage_uploads_path` exists and nothing calls it, so `documents.storage_path` is `NULL` on every row |
| OCR for scanned PDFs | A PDF with no extractable text is rejected, not OCR'd (`app/ingestion/adapters/pdf.py`) |
| Adapter for `SourceType.VIDEO` | The enum value exists; no adapter claims it, so video is **not** supported. `tests/test_ingestion_registry.py::test_unsupported_input_raises_adapter_error` pins the refusal |
| k6 and OWASP ZAP as part of a Phase 1-driven run | `app/execution` dispatches functional cases only. The execution service runs k6 and ZAP, reached directly or through `POST /runs` |
