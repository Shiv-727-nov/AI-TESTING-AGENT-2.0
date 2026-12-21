"""End-to-end pipeline tests: real ingestion into staged M3 reconstruction.

    RawInput -> IngestionService -> real adapter -> normalization
      -> SourceSegment rows in PostgreSQL
      -> FlowReconstructionService (staged) -> Flow -> traceability -> FlowVersion

The M2 and M3 suites each cover their own half thoroughly, but they meet
nowhere: every M3 test consumes `tests/flow_fixtures.ingested_segments()`,
which is hand-written data shaped *like* ingestion output. These tests close
that gap by running the real adapters and asserting that what M3 validates
against is exactly what ingestion persisted.

**Nothing here constructs a `SourceSegment`.** Segment IDs are not knowable in
advance — they embed the document's UUID — so each test ingests first, reads
the persisted rows, and only then builds the model *output* that cites them.
That output is the one thing faked: `FakeProvider` stands in for the LLM
boundary, so no API key, no network and no vendor SDK is involved, and the runs
are deterministic.

One case per property that reaches M3 differently: pasted text (no optional
metadata at all), PDF (page numbers), transcript (timings and speaker),
Markdown (headings, atomic list items, fenced code) and DOCX (atomic table
rows). JSON is deliberately absent — once segmented it presents nothing to M3
that these do not, and it is already covered at adapter and database level.
"""

import re
import uuid
from collections.abc import Sequence
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.flow.schemas import ReconstructResponse
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    DOCUMENT_STAGE2_PURPOSE,
    PURPOSE,
    STAGE1_PURPOSE,
    STAGE1B_PURPOSE,
    STAGE2_PURPOSE,
    TRANSCRIPT_EXTRACT_PURPOSE,
    TRANSCRIPT_FLOW_PURPOSE,
    TRANSCRIPT_NAVIGATION_PURPOSE,
    FlowReconstructionService,
)
from app.flow.staged import FlowDraft
from app.ingestion.base import RawInput
from app.ingestion.service import IngestionResult, IngestionService
from app.models import FlowVersion, SourceSegment
from app.schemas.enums import SourceType
from app.schemas.flow import Flow
from app.transcription.models import LanguageHint, TranscriptionResult
from tests.completeness_fixtures import (
    covering_responses,
    has_recorded_observations,
    screen_action_responses,
)
from tests.fakes import FakeProvider
from tests.ingestion_fixtures import make_docx_bytes, make_pdf_bytes
from tests.transcript_flow_fixtures import transcript_script
from tests.transcription_fixtures import (
    FAKE_MP3,
    FakeTranscriber,
    english_transcription,
    hinglish_transcription,
    tamil_transcription,
)
from tests.walkthrough_fixtures import capture_bytes

# --- inputs -------------------------------------------------------------------

PASTED_TEXT = """\
Login Screen

The user enters their email and password. The user clicks the Login button.
The system validates the credentials.

If the credentials are valid the user is redirected to the Dashboard. Invalid
credentials show an error message on the Login screen.

Dashboard

The Dashboard shows the account information. A Logout control returns the user
to the Login screen.
"""

PDF_PAGES = [
    (
        "Login Screen\n"
        "The user enters their email and password on the login screen.\n"
        "The user clicks the Login button and the system validates the credentials."
    ),
    (
        "Dashboard\n"
        "The dashboard shows the account information for the signed-in user.\n"
        "A Logout control returns the user to the login screen."
    ),
]

#: A WebVTT cue file. The WEBVTT header, the cue numbers and the `-->` ranges
#: carry no words and are skipped; each utterance line supplies its own
#: bracketed timestamp and speaker, which is what the adapter reads.
TRANSCRIPT_VTT = """\
WEBVTT

1
00:00:12.000 --> 00:00:20.000
[00:00:12] Alice: The user enters their email and password on the login screen.

2
00:00:20.000 --> 00:00:31.000
[00:00:20] Bob: Then they click the Login button and the system validates the credentials.

3
00:00:31.000 --> 00:00:44.000
[00:00:31] Alice: When the credentials are valid we redirect the user to the dashboard screen.

4
00:00:44.000 --> 00:00:58.000
[00:00:44] Bob: The dashboard shows account information and a logout control returns to login.
"""

DOCX_PARAGRAPHS: list[str | tuple[str, str | None]] = [
    ("Login Screen", "Heading 1"),
    (
        "The user enters their email and password. The user clicks the Login "
        "button and the system validates the credentials."
    ),
    ("Dashboard", "Heading 1"),
    (
        "The dashboard shows the account information and offers a Logout "
        "control that returns the user to the Login screen."
    ),
]

DOCX_TABLE_ROWS = [
    ["Field", "Type", "Required"],
    ["Email", "text input", "yes"],
    ["Password", "password input", "yes"],
]

#: Headings, an ordered list, an unordered list, prose and a fenced block —
#: every Markdown block kind in one document. The lists are the reason this
#: case exists: a numbered requirement list is the commonest Markdown spec
#: shape, and its items used to be severed from their markers.
MARKDOWN_SPEC = """\
# Login Screen

The user signs in with an email address and a password.

## Steps

1. Open the login screen
2. Enter the email address and password
3. Click the Login button

## Validation rules

- Email must be a valid address
- Password must be at least eight characters

```json
{"endpoint": "/api/login", "method": "POST"}
```

## Dashboard

After a successful sign-in the dashboard shows the account information.
"""


# --- the pipeline under test ---------------------------------------------------


def staged_settings() -> Settings:
    """Staged generation on, repair off, so each stage makes exactly one call."""
    return Settings(
        _env_file=None,
        flow_staged_generation=True,
        flow_repair_attempts=0,
        flow_debug_capture_dir=None,
    )


def ingest(session: Session, project_id: uuid.UUID, raw: RawInput) -> IngestionResult:
    """Run the real ingestion service with the real adapter registry."""
    return IngestionService().ingest(session, project_id=project_id, raw=raw)


def persisted_segments(session: Session, document_id: uuid.UUID) -> list[SourceSegment]:
    """The rows ingestion actually wrote, in reading order."""
    return list(
        session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )


def staged_responses(segment_ids: Sequence[str]) -> tuple[FlowDraft, dict[str, Any]]:
    """A stage-1 draft and stage-2 plan citing the given real segment IDs.

    The only faked thing in these tests. Built from whatever ingestion produced
    — the IDs embed a fresh document UUID each run, so they cannot be literals —
    and indexed modulo the segment count so the same builder serves an input
    that yields three segments and one that yields thirty.

    Every claim carries a reference and none is `inferred`, so a clean
    traceability report is a statement about the *pipeline*, not about how
    forgiving this fixture is.
    """
    assert segment_ids, "ingestion produced no segments to cite"

    def ref(index: int) -> dict[str, str]:
        return {
            "segment_id": segment_ids[index % len(segment_ids)],
            "confidence": "explicit",
        }

    draft = FlowDraft.model_validate(
        {
            "name": "Sign in and reach the dashboard",
            "description": "Reconstructed from the ingested source",
            "entry_screen_id": "login",
            "screens": [
                {
                    "screen_id": "login",
                    "name": "Login",
                    "elements": [
                        {
                            "element_id": "email",
                            "label": "Email",
                            "element_type": "text_input",
                            "required": True,
                            "validations": [
                                {
                                    "description": "Must be a valid email address",
                                    "kind": "format",
                                    "source_refs": [ref(1)],
                                }
                            ],
                            "source_refs": [ref(1)],
                        },
                        {
                            "element_id": "login-button",
                            "label": "Login",
                            "element_type": "button",
                            "source_refs": [ref(1)],
                        },
                    ],
                    "actions": [
                        {
                            "action_id": "submit-login",
                            "description": "Click the Login button",
                            "element_id": "login-button",
                            "outcome": "The credentials are validated",
                            "source_refs": [ref(1)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "credentials-checked",
                            "description": "The system validates the credentials",
                            "source_refs": [ref(1)],
                        }
                    ],
                    "source_refs": [ref(0)],
                },
                {
                    "screen_id": "dashboard",
                    "name": "Dashboard",
                    # The control the last segment names. A screen observed
                    # carrying controls must declare at least one element,
                    # or `app.flow.completeness` rejects the draft.
                    "elements": [
                        {
                            "element_id": "logout-control",
                            "label": "Logout",
                            "element_type": "button",
                            "source_refs": [ref(-1)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "logout",
                            "description": "Use the Logout control",
                            "element_id": "logout-control",
                            "source_refs": [ref(-1)],
                        }
                    ],
                    "source_refs": [ref(-1)],
                },
            ],
            "rules": [
                {
                    "rule_id": "redirect-on-success",
                    "description": "A valid sign-in reaches the dashboard",
                    "source_refs": [ref(2)],
                }
            ],
            "source_refs": [],
        }
    )
    navigation = {
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "submit-login",
                "condition": "The credentials are valid",
                "source_refs": [ref(2)],
            },
            {
                "from_screen_id": "dashboard",
                "to_screen_id": "login",
                "action_id": "logout",
                "source_refs": [ref(-1)],
            },
        ]
    }
    return draft, navigation


def reconstruct(
    session: Session, project_id: uuid.UUID, segments: Sequence[SourceSegment]
) -> tuple[ReconstructResponse, FakeProvider]:
    """Run the real staged reconstruction over the ingested segments.

    A recorded walkthrough gets a response derived from its own observations:
    `app.flow.completeness` requires every recorded interaction, control and
    movement to be represented, which the fixed prose draft cannot do for an
    arbitrary capture. Prose formats keep that draft, since they carry no
    observation metadata and so make no such demand.
    """
    if all(segment.source_type == SourceType.TRANSCRIPT for segment in segments):
        # A conversation takes the transcript path: evidence per chunk, then one
        # synthesis from the merged evidence. Scripted from the segments, so the
        # harness needs no knowledge of which turn said what.
        provider = FakeProvider(*transcript_script(list(segments)))
    elif has_recorded_observations(list(segments)):
        draft_data, navigation = covering_responses(list(segments))
        draft = FlowDraft.model_validate(draft_data)
        # One stage-1b response per screen with recorded interactions, which is
        # what the staged path now asks for.
        actions = screen_action_responses(draft_data, list(segments))
        provider = FakeProvider(draft, *actions, navigation)
    else:
        # A document - a specification, a PDF, a Markdown or DOCX export. It
        # records no observations, so it takes the document path: two calls,
        # screens then navigation, for the reasons `app.flow.document` sets
        # out. One single-pass call had to mint an `action_id` namespace and
        # reference it in the same answer, and a real PDF came back with three
        # screens, no elements, no actions, and edges citing actions it had
        # never declared.
        #
        # The same draft and plan the harness already built, now scripted as
        # the two answers the path asks for rather than pre-assembled into one
        # - so the coverage these tests assert is unchanged.
        draft, navigation = staged_responses([segment.segment_id for segment in segments])
        # Handed over as plain data, not as a built model, so `FakeProvider`
        # validates it against the schema the path actually requested - which
        # is what a real provider does, and what makes the document draft's
        # own floor part of what these tests exercise.
        provider = FakeProvider(draft.model_dump(mode="json"), navigation)
    service = FlowReconstructionService(provider=provider, settings=staged_settings())
    return service.reconstruct(session, project_id=project_id), provider


def run_pipeline(
    session: Session, project_id: uuid.UUID, raw: RawInput
) -> tuple[IngestionResult, list[SourceSegment], ReconstructResponse, FakeProvider]:
    """Input -> ingestion -> persistence -> staged reconstruction, end to end."""
    ingested = ingest(session, project_id, raw)
    rows = persisted_segments(session, ingested.document_id)
    response, provider = reconstruct(session, project_id, rows)
    return ingested, rows, response, provider


# --- shared assertions ---------------------------------------------------------


def assert_pipeline_is_sound(
    session: Session,
    project_id: uuid.UUID,
    ingested: IngestionResult,
    rows: Sequence[SourceSegment],
    response: ReconstructResponse,
    provider: FakeProvider,
) -> Flow:
    """Every guarantee the seam has to provide, for any input format."""
    real_ids = {row.segment_id for row in rows}
    assert real_ids, "ingestion persisted no segments"
    assert set(ingested.segment_ids) == real_ids, "the result must match the rows"

    # The calls one reconstruction makes, in order. Which pipeline ran depends
    # on the input kind, and the guarantees below are the same either way.
    purposes = [call.purpose for call in provider.calls]
    if purposes[0] == TRANSCRIPT_EXTRACT_PURPOSE:
        # A conversation: one extraction call per chunk, then synthesis in two
        # stages — screens/actions, then navigation against a schema narrowed to
        # the IDs those screens declared.
        assert purposes[-2] == TRANSCRIPT_FLOW_PURPOSE
        assert purposes[-1] == TRANSCRIPT_NAVIGATION_PURPOSE
        assert set(purposes[:-2]) == {TRANSCRIPT_EXTRACT_PURPOSE}
    elif purposes[0] == DOCUMENT_STAGE1_PURPOSE:
        # A document - a specification, a PDF, a Markdown or DOCX export. It
        # records no observations, so it takes the document path: screens
        # first, then navigation against a schema narrowed to the actions
        # those screens declared. Two calls, never more: the per-screen action
        # pass is the capture path's and is driven by recorded interactions,
        # which a document has none of.
        assert purposes == [
            DOCUMENT_STAGE1_PURPOSE,
            DOCUMENT_STAGE2_PURPOSE,
        ], "a document is screens then navigation"
    elif purposes[0] == PURPOSE:
        # The single-call path, which a document still takes when
        # `flow_staged_generation` is off.
        assert purposes == [PURPOSE], "the single-call path is one call"
    else:
        # A capture: one call per stage, plus one action call per screen with
        # recorded interactions.
        assert purposes[0] == STAGE1_PURPOSE
        assert purposes[-1] == STAGE2_PURPOSE
        assert set(purposes[1:-1]) <= {STAGE1B_PURPOSE}, "only action calls in between"

    # The flow is valid against the unchanged persisted contract.
    stored = session.get(FlowVersion, response.flow_version.id)
    assert stored is not None
    assert set(stored.artifact) == set(Flow.model_fields)
    flow = Flow.model_validate(stored.artifact)

    # Traceability passed, and it was checked against the ingested segments.
    assert response.traceability.ok is True
    assert response.traceability.problems == []
    assert response.traceability.coverage.allowed_segment_count == len(real_ids), (
        "M3 must validate against exactly the segments ingestion produced"
    )

    # Every citation resolves to a row the real pipeline wrote.
    cited = flow.referenced_segment_ids()
    assert cited, "the flow cites nothing"
    assert cited <= real_ids, f"flow cites unknown segments: {sorted(cited - real_ids)}"
    assert set(response.traceability.cited_segment_ids) == cited

    # The catalogue the model was shown was built from those same segments.
    stage1_prompt = provider.calls[0].prompt
    for segment_id in sorted(real_ids):
        assert f"[{segment_id}]" in stage1_prompt

    return flow


# --- 1. pasted text ------------------------------------------------------------


def test_pasted_text_reaches_a_validated_flow(db_session: Session, project_id: uuid.UUID) -> None:
    """The baseline: no page, no timing, no speaker anywhere."""
    raw = RawInput.from_text(PASTED_TEXT, name="notes.txt")
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    assert ingested.adapter == "txt"
    assert ingested.source_type == SourceType.TEXT.value
    assert all(row.page is None for row in rows)
    assert all(row.start_time is None and row.end_time is None for row in rows)

    flow = assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)
    assert flow.entry_screen_id == "login"
    assert [screen.screen_id for screen in flow.screens] == ["login", "dashboard"]


def test_pasted_text_without_a_filename_uses_the_paste_adapter(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The registry's fallback path still reaches a validated flow."""
    raw = RawInput(name="pasted", content=PASTED_TEXT)
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    assert ingested.adapter == "paste"
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


# --- 2. PDF, two pages ---------------------------------------------------------


def test_pdf_page_numbers_survive_into_a_validated_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    raw = RawInput(name="spec.pdf", content=make_pdf_bytes(PDF_PAGES))
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    assert ingested.adapter == "pdf"
    assert ingested.source_type == SourceType.PDF.value

    # The distinguishing metadata: 1-based page numbers, both pages present.
    pages = sorted({row.page for row in rows})
    assert pages == [1, 2], f"expected segments from both pages, got {pages}"
    assert all(row.page is not None for row in rows)

    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_the_pdf_catalogue_shows_page_numbers_to_the_model(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A page is evidence a reviewer needs, so the prompt must carry it."""
    raw = RawInput(name="spec.pdf", content=make_pdf_bytes(PDF_PAGES))
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    stage1_prompt = provider.calls[0].prompt
    assert "page 1" in stage1_prompt
    assert "page 2" in stage1_prompt
    assert "(pdf, ordinal 0, page 1)" in stage1_prompt
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


# --- 3. transcript (.vtt) ------------------------------------------------------


def test_transcript_timings_and_speakers_survive_into_a_validated_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    raw = RawInput(name="kickoff.vtt", content=TRANSCRIPT_VTT)
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    assert ingested.adapter == "transcript"
    assert ingested.source_type == SourceType.TRANSCRIPT.value

    # The distinguishing metadata: timings on every utterance, speakers kept.
    assert all(row.start_time is not None for row in rows)
    timed = [row for row in rows if row.end_time is not None]
    assert timed, "at least one utterance must carry an end time"
    assert rows[0].start_time == 12.0

    speakers = {row.metadata_.get("speaker") for row in rows}
    assert speakers == {"Alice", "Bob"}

    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_the_transcript_catalogue_shows_timings_and_speakers(
    db_session: Session, project_id: uuid.UUID
) -> None:
    raw = RawInput(name="kickoff.vtt", content=TRANSCRIPT_VTT)
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    stage1_prompt = provider.calls[0].prompt
    assert "00:00:12-00:00:20" in stage1_prompt
    assert "speaker Alice" in stage1_prompt
    assert "speaker Bob" in stage1_prompt
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_transcript_cue_scaffolding_never_becomes_a_segment(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """WEBVTT, cue numbers and `-->` ranges carry no words."""
    raw = RawInput(name="kickoff.vtt", content=TRANSCRIPT_VTT)
    ingested = ingest(db_session, project_id, raw)
    rows = persisted_segments(db_session, ingested.document_id)

    assert len(rows) == 4, "one segment per utterance"
    for row in rows:
        assert "-->" not in row.text
        assert "WEBVTT" not in row.text


# --- 3b. Markdown, including lists --------------------------------------------


def test_markdown_structure_survives_into_a_validated_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    raw = RawInput(name="spec.md", content=MARKDOWN_SPEC)
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    assert ingested.adapter == "markdown"
    assert ingested.source_type == SourceType.MARKDOWN.value

    kinds = [row.metadata_.get("block_type") for row in rows]
    assert set(kinds) == {"heading", "paragraph", "list_item", "code"}

    headings = [row.text for row in rows if row.metadata_.get("block_type") == "heading"]
    assert headings == ["Login Screen", "Steps", "Validation rules", "Dashboard"]

    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_markdown_list_items_reach_the_database_intact(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The regression: an item's marker and its text stay in one segment."""
    raw = RawInput(name="spec.md", content=MARKDOWN_SPEC)
    ingested = ingest(db_session, project_id, raw)
    rows = persisted_segments(db_session, ingested.document_id)

    items = [row for row in rows if row.metadata_.get("block_type") == "list_item"]
    assert [row.text for row in items] == [
        "1. Open the login screen",
        "2. Enter the email address and password",
        "3. Click the Login button",
        "- Email must be a valid address",
        "- Password must be at least eight characters",
    ]
    assert [row.metadata_["list_type"] for row in items] == (["ordered"] * 3 + ["unordered"] * 2)
    # No persisted segment ends on a marker whose text landed elsewhere.
    for row in rows:
        assert not row.text.rstrip().endswith(("-", "*", "+"))
        assert not re.search(r"\b\d{1,9}[.)]\s*$", row.text)


def test_markdown_list_items_are_cited_whole_by_the_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """A citation must resolve to a self-contained claim, not a fragment."""
    raw = RawInput(name="spec.md", content=MARKDOWN_SPEC)
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)
    flow = assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)

    by_id = {row.segment_id: row for row in rows}
    for segment_id in flow.referenced_segment_ids():
        row = by_id[segment_id]
        if row.metadata_.get("block_type") == "list_item":
            assert re.match(r"^([-*+]|\d{1,9}[.)]) \S", row.text)


# --- 4. DOCX with a table -----------------------------------------------------


def test_docx_table_rows_survive_into_a_validated_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    raw = RawInput(
        name="requirements.docx",
        content=make_docx_bytes(DOCX_PARAGRAPHS, table_rows=DOCX_TABLE_ROWS),
    )
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    assert ingested.adapter == "docx"
    assert ingested.source_type == SourceType.DOCX.value

    # The distinguishing behaviour: each table row is one atomic segment.
    table_rows = [row for row in rows if row.metadata_.get("block_type") == "table_row"]
    assert len(table_rows) == len(DOCX_TABLE_ROWS)
    assert [row.metadata_["row_index"] for row in table_rows] == [0, 1, 2]
    assert table_rows[1].text == "Email | text input | yes", "cells joined, row kept whole"

    headings = [row for row in rows if row.metadata_.get("block_type") == "heading"]
    assert {row.text for row in headings} == {"Login Screen", "Dashboard"}

    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_a_docx_table_row_is_never_split_across_segments(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """`atomic=True` is what keeps a row's cells addressable as one claim."""
    raw = RawInput(
        name="requirements.docx",
        content=make_docx_bytes(DOCX_PARAGRAPHS, table_rows=DOCX_TABLE_ROWS),
    )
    ingested = ingest(db_session, project_id, raw)
    rows = persisted_segments(db_session, ingested.document_id)

    for expected in DOCX_TABLE_ROWS:
        joined = " | ".join(expected)
        assert any(row.text == joined for row in rows), f"row {joined!r} was split"


# --- the seam itself ----------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "content"),
    [
        ("notes.txt", PASTED_TEXT),
        ("spec.pdf", make_pdf_bytes(PDF_PAGES)),
        ("kickoff.vtt", TRANSCRIPT_VTT),
        ("spec.md", MARKDOWN_SPEC),
        ("login.walkthrough.json", capture_bytes()),
        ("requirements.docx", make_docx_bytes(DOCX_PARAGRAPHS, table_rows=DOCX_TABLE_ROWS)),
    ],
    ids=["text", "pdf", "transcript", "markdown", "walkthrough", "docx"],
)
def test_one_flow_version_is_persisted_per_format(
    db_session: Session, project_id: uuid.UUID, name: str, content: bytes | str
) -> None:
    """Whatever the input, the pipeline ends at exactly one immutable version."""
    ingested, rows, response, provider = run_pipeline(
        db_session, project_id, RawInput(name=name, content=content)
    )

    versions = list(
        db_session.execute(
            sa.select(FlowVersion).where(FlowVersion.project_id == project_id)
        ).scalars()
    )
    assert len(versions) == 1
    assert versions[0].version_no == 1
    assert versions[0].is_current is True
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_ingestion_is_deterministic_across_runs(db_session: Session, project_id: uuid.UUID) -> None:
    """Same input, same segment texts — so these tests cannot flake."""
    first = IngestionService().preview(RawInput.from_text(PASTED_TEXT, name="notes.txt"))
    second = IngestionService().preview(RawInput.from_text(PASTED_TEXT, name="notes.txt"))

    assert [draft.text for draft in first] == [draft.text for draft in second]
    assert [draft.ordinal for draft in first] == [draft.ordinal for draft in second]


def test_a_document_run_reports_the_document_strategy_in_its_audit(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The audit describes the path actually taken, over real ingested segments.

    Pasted text records no observations, so it reconstructs through the
    document path: two calls, under their own purposes and their own prompt
    version. The label is derived from the same predicate the dispatch uses,
    so a run cannot be recorded as one strategy while making another's calls.
    `tests/test_flow_staged.py::test_the_run_records_the_strategy_and_call_count`
    covers the capture side, which is unchanged.
    """
    from app.models import ProcessingRun

    raw = RawInput.from_text(PASTED_TEXT, name="notes.txt")
    ingested, _, response, _ = run_pipeline(db_session, project_id, raw)

    run = db_session.get(ProcessingRun, response.processing_run_id)
    assert run is not None
    assert run.input_summary["generation"] == "document_two_pass"
    assert run.input_summary["provider_calls"] == 2
    assert run.input_summary["segment_count"] == ingested.segment_count
    assert set(run.input_summary["prompt_versions"]) == {
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
    }
    assert "prompt_version" not in run.input_summary, (
        "the single-pass key belongs to the single-pass path"
    )


# --- 5. walkthrough capture ----------------------------------------------------


def test_a_walkthrough_capture_reaches_a_validated_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The recorder's artifact, ingested and reconstructed. No browser."""
    raw = RawInput(name="login.walkthrough.json", content=capture_bytes())
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    assert ingested.adapter == "walkthrough"
    assert ingested.source_type == SourceType.HTML.value
    assert len(rows) == 6

    kinds = [row.metadata_["observation_kind"] for row in rows]
    assert kinds == ["screen", "action", "action", "action", "navigation", "screen"]
    assert all(row.metadata_["input_format"] == "walkthrough" for row in rows)

    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_walkthrough_screens_actions_and_transitions_reach_the_database(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Everything M3 needs to rebuild a flow graph survives ingestion."""
    raw = RawInput(name="login.walkthrough.json", content=capture_bytes())
    ingested = ingest(db_session, project_id, raw)
    rows = persisted_segments(db_session, ingested.document_id)

    screens = [r for r in rows if r.metadata_["observation_kind"] == "screen"]
    assert [r.metadata_["screen_key"] for r in screens] == ["login", "dashboard"]
    assert "Fields: Email (email, required), Password (password, required)" in screens[0].text

    click = next(r for r in rows if r.metadata_.get("action") == "click")
    assert click.metadata_["target_name"] == "Log in"

    navigation = next(r for r in rows if r.metadata_["observation_kind"] == "navigation")
    assert navigation.metadata_["from_screen_key"] == "login"
    assert navigation.metadata_["screen_key"] == "dashboard"
    assert navigation.metadata_["trigger_index"] == 3


def test_a_walkthrough_catalogue_reads_as_source_material(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The prompt must show M3 screens, controls and transitions as prose."""
    raw = RawInput(name="login.walkthrough.json", content=capture_bytes())
    ingested, rows, response, provider = run_pipeline(db_session, project_id, raw)

    stage1_prompt = provider.calls[0].prompt
    assert 'Screen "Sign in" at /login' in stage1_prompt
    assert 'the user clicks the "Log in" button' in stage1_prompt
    assert 'navigates to screen "dashboard"' in stage1_prompt
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_no_walkthrough_segment_persists_a_secret(
    db_session: Session, project_id: uuid.UUID
) -> None:
    raw = RawInput(name="login.walkthrough.json", content=capture_bytes())
    ingested = ingest(db_session, project_id, raw)
    for row in persisted_segments(db_session, ingested.document_id):
        assert "hunter2" not in row.text
        assert "value" not in row.metadata_


# --- 6. audio, in three languages ----------------------------------------------
#
# The transcriber is faked, so no audio is sent anywhere and the runs are
# deterministic. What matters is that the spoken wording reaches M3 in its own
# language and script, with its timings intact.


def run_audio_pipeline(
    session: Session,
    project_id: uuid.UUID,
    result: TranscriptionResult,
    *,
    name: str = "kickoff.mp3",
    hint: LanguageHint = LanguageHint.AUTO,
) -> tuple[IngestionResult, list[SourceSegment], ReconstructResponse, FakeProvider]:
    """audio -> transcription -> SourceSegments -> staged M3."""
    ingested = IngestionService().ingest_audio(
        session,
        project_id=project_id,
        raw=RawInput(name=name, content=FAKE_MP3),
        transcriber=FakeTranscriber(result),
        language_hint=hint,
    )
    rows = persisted_segments(session, ingested.document_id)
    response, provider = reconstruct(session, project_id, rows)
    return ingested, rows, response, provider


def test_english_audio_reaches_a_validated_flow(db_session: Session, project_id: uuid.UUID) -> None:
    ingested, rows, response, provider = run_audio_pipeline(
        db_session, project_id, english_transcription(), hint=LanguageHint.ENGLISH
    )

    assert ingested.adapter == "audio"
    assert ingested.source_type == SourceType.AUDIO.value
    assert [row.start_time for row in rows] == [0.0, 7.5, 15.0]
    assert rows[-1].end_time is None, "never invented"
    assert [row.metadata_["speaker"] for row in rows] == [
        "Speaker 1",
        "Speaker 2",
        "Speaker 1",
    ]
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_hinglish_audio_reaches_a_validated_flow(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The code-switched wording must survive all the way into the prompt."""
    ingested, rows, response, provider = run_audio_pipeline(
        db_session, project_id, hinglish_transcription(), hint=LanguageHint.HINGLISH
    )

    assert rows[0].text.startswith("Pehle user login screen pe")
    assert all(row.metadata_["language"] == "hi-Latn" for row in rows)

    stage1_prompt = provider.calls[0].prompt
    assert "Pehle user login screen pe apna email aur password enter karta hai." in stage1_prompt
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_tamil_audio_reaches_a_validated_flow(db_session: Session, project_id: uuid.UUID) -> None:
    ingested, rows, response, provider = run_audio_pipeline(
        db_session, project_id, tamil_transcription(), hint=LanguageHint.TAMIL
    )

    assert all(any("\u0b80" <= char <= "\u0bff" for char in row.text) for row in rows)
    assert all("speaker" not in row.metadata_ for row in rows), "none were reported"

    stage1_prompt = provider.calls[0].prompt
    assert rows[0].text in stage1_prompt, "Tamil reaches the catalogue unchanged"
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


@pytest.mark.parametrize(
    ("transcription", "hint"),
    [
        (english_transcription, LanguageHint.ENGLISH),
        (hinglish_transcription, LanguageHint.HINGLISH),
        (tamil_transcription, LanguageHint.TAMIL),
    ],
    ids=["english", "hinglish", "tamil"],
)
def test_audio_persists_one_flow_version_per_language(
    db_session: Session,
    project_id: uuid.UUID,
    transcription: Any,
    hint: LanguageHint,
) -> None:
    ingested, rows, response, provider = run_audio_pipeline(
        db_session, project_id, transcription(), hint=hint
    )
    versions = list(
        db_session.execute(
            sa.select(FlowVersion).where(FlowVersion.project_id == project_id)
        ).scalars()
    )
    assert len(versions) == 1
    assert versions[0].version_no == 1
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_the_audio_catalogue_records_the_utterance_timings(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The prompt shows the model when each thing was said."""
    ingested, rows, response, provider = run_audio_pipeline(
        db_session, project_id, english_transcription()
    )
    stage1_prompt = provider.calls[0].prompt
    assert "00:00:00-00:00:07" in stage1_prompt
    assert "speaker Speaker 1" in stage1_prompt
    assert_pipeline_is_sound(db_session, project_id, ingested, rows, response, provider)


def test_an_audio_flow_never_needed_a_real_transcription_call(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Guard: the fake transcriber is what ran, not a provider."""
    transcriber = FakeTranscriber(english_transcription())
    ingested = IngestionService().ingest_audio(
        db_session,
        project_id=project_id,
        raw=RawInput(name="kickoff.mp3", content=FAKE_MP3),
        transcriber=transcriber,
    )
    assert transcriber.calls, "the injected fake was used"
    assert ingested.segment_count == 3
