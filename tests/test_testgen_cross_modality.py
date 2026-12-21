"""One quality contract for every input modality (M6 cross-modality audit).

The product requirement is that a suite generated from a recorded walkthrough,
a plain-text requirement, a PDF or a transcript is held to the same bar as the
strongest transcript-derived suite. The per-modality ingestion tests already
prove each adapter parses its own format; `tests/test_testgen_quality.py`
proves the quality gate cannot branch on `source_type`. What neither covers is
the **join**: that real adapter output, carried through real segmentation into
the database, reaches generation, approval and export with its provenance
intact and its claims held to one standard.

That is what this module tests, and it does so by driving the **real
adapters** over real bytes rather than hand-building `SourceSegment` rows —
because a hand-built row cannot show that `PDFAdapter` actually sets a page
number or that `WalkthroughAdapter` actually keeps one observation per segment.

**Where the pipelines converge, and where they do not.** Every adapter
produces a `NormalizedDocument`, which segmentation turns into
`SourceSegment` rows; from there generation, the quality gate, traceability,
editing, approval and export are one path with no modality branch. The one
deliberate divergence is upstream, in `app.flow.service`: an all-transcript
project gets evidence extraction, a walkthrough capture gets the observed-
source rules, and a mixed or static project gets the plain reconstruction.
Tests here pin that divergence as *intended* rather than removing it.

Offline throughout: real adapters, `FakeProvider` for generation, no network,
no provider key, no tokens.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.flow.prompt import render_segment, render_segments
from app.flow.scope import allowed_segment_ids
from app.ingestion.base import RawInput
from app.ingestion.service import IngestionService
from app.models import Document, Project, SourceSegment, Website
from app.schemas.enums import SourceType
from app.schemas.source import SourceSegment as SegmentSchema
from app.schemas.testing import TestSuite
from app.testgen.quality import Severity, check_quality, review_warnings
from app.testgen.traceability import Origin, check_traceability
from tests.ingestion_fixtures import make_pdf_bytes
from tests.walkthrough_fixtures import capture_bytes

pytestmark = pytest.mark.usefixtures("db_session")


# --- driving the real adapters ----------------------------------------------------


@pytest.fixture
def project(db_session: Session) -> uuid.UUID:
    website = Website(name=f"Site {uuid.uuid4().hex[:8]}", base_url="https://example.test")
    row = Project(website=website, name="Cross-modality", description="Audit")
    db_session.add(website)
    db_session.add(row)
    db_session.flush()
    return row.id


def ingest(db_session: Session, project_id: uuid.UUID, raw: RawInput) -> Any:
    """Real adapter, real segmentation, real rows. No provider, no network."""
    return IngestionService().ingest(db_session, project_id=project_id, raw=raw)


def segments_of(db_session: Session, project_id: uuid.UUID) -> list[SourceSegment]:
    return list(
        db_session.execute(
            sa.select(SourceSegment)
            .join(Document, Document.id == SourceSegment.document_id)
            .where(Document.project_id == project_id)
            .order_by(SourceSegment.segment_id)
        ).scalars()
    )


TRANSCRIPT_VTT = """WEBVTT

00:00:01.000 --> 00:00:06.000
<v Ravi>What happens if the password is correct but the account is locked?

00:00:06.000 --> 00:00:12.000
<v Arun>The API returns a generic authentication error rather than exposing \
whether the account is locked.
"""

TEXT_REQUIREMENT = (
    "The login screen requires an email address and a password. "
    "Email addresses are normalized to lowercase for uniqueness, and leading "
    "and trailing spaces are trimmed before validation and storage. "
    "A failed login shows a generic error that does not reveal whether the "
    "account exists."
)


# --- 1. provenance survives, per modality ---------------------------------------


def test_a_pdf_keeps_its_page_provenance_all_the_way_to_the_catalogue(
    db_session: Session, project: uuid.UUID
) -> None:
    """Requirement: a PDF preserves extracted source and page provenance.

    Driven through the real `PDFAdapter`, so this fails if the adapter stops
    setting a page number — which a hand-built `SourceSegment` could never
    detect.
    """
    raw = RawInput(
        name="requirements.pdf",
        content=make_pdf_bytes(
            ["Page one states the login rule.", "Page two states the lockout rule."]
        ),
        declared_type=SourceType.PDF,
    )

    ingest(db_session, project, raw)
    rows = segments_of(db_session, project)

    assert rows, "the PDF produced no segments"
    assert all(row.source_type == SourceType.PDF for row in rows)
    # Page numbers survived ingestion...
    pages = {row.page for row in rows}
    assert pages == {1, 2}, pages
    # ... and reach the model through the shared catalogue renderer.
    catalogue = render_segments(
        [
            SegmentSchema(
                segment_id=row.segment_id,
                text=row.text,
                source_type=row.source_type,
                ordinal=row.ordinal,
                page=row.page,
            )
            for row in rows
        ]
    )
    assert "page 1" in catalogue
    assert "page 2" in catalogue


def test_a_walkthrough_keeps_one_observation_per_segment_in_order(
    db_session: Session, project: uuid.UUID
) -> None:
    """Requirement: a live walkthrough preserves observed screens, actions,
    navigation and their ordering.

    One observation is one citable claim: never split, never merged. If
    segmentation ever began merging them, two observed interactions would
    share a segment ID and a flow could no longer cite them separately.
    """
    raw = RawInput(
        name="session.walkthrough.json",
        content=capture_bytes(),
        declared_type=None,
    )

    result = ingest(db_session, project, raw)
    rows = segments_of(db_session, project)

    assert rows
    assert all(row.source_type == SourceType.HTML for row in rows)
    # Every segment carries its observation index and kind.
    kinds = [row.metadata_.get("observation_kind") for row in rows]
    assert all(kind is not None for kind in kinds), kinds
    assert {"screen", "action", "navigation"} & set(kinds), kinds
    # Observation order is segment order: indices ascend with the ordinals.
    ordered = sorted(rows, key=lambda row: row.ordinal)
    indices = [row.metadata_.get("observation_index") for row in ordered]
    assert indices == sorted(indices), indices
    assert result.document_id is not None


def test_an_observed_segment_states_its_own_kind_in_its_text(
    db_session: Session, project: uuid.UUID
) -> None:
    """Why no catalogue attribute is needed for the observed modality.

    `app.flow.prompt._attributes` renders source type, page, timing and
    speaker — nothing about observations. That is not a provenance loss: the
    rendered claim *says* what it is, so a generator reading the catalogue can
    tell an observed screen from an observed interaction without a new
    attribute. Pinned here because the alternative — teaching the shared
    renderer about walkthroughs — would change the M3/M4 flow prompt.
    """
    ingest(
        db_session,
        project,
        RawInput(name="session.walkthrough.json", content=capture_bytes()),
    )
    rows = segments_of(db_session, project)
    texts = " ".join(row.text for row in rows)

    assert "Screen" in texts
    assert "the user" in texts, "an observed interaction names its actor"
    assert "navigates to screen" in texts


def test_a_transcript_keeps_speaker_and_timing_provenance(
    db_session: Session, project: uuid.UUID
) -> None:
    """The benchmark modality, held to the same provenance check as the rest."""
    ingest(
        db_session,
        project,
        RawInput(
            name="qa-session.vtt",
            content=TRANSCRIPT_VTT,
            declared_type=SourceType.TRANSCRIPT,
        ),
    )
    rows = segments_of(db_session, project)

    assert rows
    assert all(row.source_type == SourceType.TRANSCRIPT for row in rows)
    assert all(row.start_time is not None for row in rows)
    speakers = {row.metadata_.get("speaker") for row in rows}
    assert {"Ravi", "Arun"} <= speakers, speakers


def test_plain_text_segments_are_citable_even_with_no_extra_provenance(
    db_session: Session, project: uuid.UUID
) -> None:
    """A text requirement has no page or timestamp, and needs none.

    What it must still have is a canonical, stable `seg_` ID, because that is
    what a `source_ref` points at. "No provenance to preserve" is not the same
    as "no provenance".
    """
    ingest(
        db_session,
        project,
        RawInput.from_text(name="requirements.txt", text=TEXT_REQUIREMENT),
    )
    rows = segments_of(db_session, project)

    assert rows
    assert all(row.page is None and row.start_time is None for row in rows)
    assert all(row.segment_id.startswith("seg_") for row in rows)
    assert {row.segment_id for row in rows} <= allowed_segment_ids(db_session, project)


# --- 2. every modality's IDs are equally citable ---------------------------------


@pytest.mark.parametrize(
    ("label", "raw_factory"),
    [
        (
            "pdf",
            lambda: RawInput(
                name="r.pdf",
                content=make_pdf_bytes(["The login screen requires an email."]),
                declared_type=SourceType.PDF,
            ),
        ),
        (
            "text",
            lambda: RawInput.from_text(name="r.txt", text=TEXT_REQUIREMENT),
        ),
        (
            "transcript",
            lambda: RawInput(
                name="r.vtt",
                content=TRANSCRIPT_VTT,
                declared_type=SourceType.TRANSCRIPT,
            ),
        ),
        ("walkthrough", lambda: RawInput(name="r.walkthrough.json", content=capture_bytes())),
    ],
)
def test_every_modality_produces_canonical_citable_segment_ids(
    db_session: Session, project: uuid.UUID, label: str, raw_factory: Any
) -> None:
    """The convergence point, asserted rather than assumed.

    Whatever the adapter, the output is `SourceSegment` rows whose IDs are
    canonical and in `allowed_segment_ids` — which is the single set every
    traceability check downstream validates against. A modality that produced
    non-canonical IDs would be silently uncitable.
    """
    from app.core.ids import is_valid_segment_id

    ingest(db_session, project, raw_factory())
    rows = segments_of(db_session, project)
    allowed = allowed_segment_ids(db_session, project)

    assert rows, label
    assert all(is_valid_segment_id(row.segment_id) for row in rows), label
    assert {row.segment_id for row in rows} <= allowed, label
    # And each one renders into a catalogue entry carrying its own ID.
    for row in rows[:3]:
        entry = render_segment(
            SegmentSchema(
                segment_id=row.segment_id,
                text=row.text,
                source_type=row.source_type,
                ordinal=row.ordinal,
                page=row.page,
                start_time=row.start_time,
                end_time=row.end_time,
                metadata=row.metadata_,
            )
        )
        assert row.segment_id in entry, label


# --- 3. the shared gate does not care where a suite came from --------------------


def suite_with(**overrides: Any) -> dict[str, Any]:
    """One QA case and one developer case, parameterised by defect."""
    qa_case = {
        "test_id": "QA-1",
        "title": overrides.get("title", "login rejects a wrong password"),
        "category": "negative",
        "screen_id": "login",
        "preconditions": overrides.get("preconditions", []),
        # The baseline is deliberately clean: the password value is supplied,
        # so "wrong password" reads as the input it is rather than as a system
        # state needing a fixture. Each entry in `DEFECTIVE` then introduces
        # exactly one defect.
        "steps": overrides.get(
            "steps",
            [
                {
                    "action": "Submit the login form with the wrong password",
                    "test_data": "user@test.invalid / wrong-pass-9Z",
                }
            ],
        ),
        "expected_result": overrides.get(
            "expected_result", "A generic error is shown and no session is created."
        ),
        "assertions": [
            {"assertion": "the stated outcome holds", "verification_method": "screen text"}
        ],
        "behavior_support": "derived",
        "objective": "verifies the behaviour the approved flow states for this screen",
        "application_area": "authentication",
        "test_level": "UI",
        "priority": "high",
        "risk": {
            "impact": "the flow depends on it",
            "likelihood": "medium",
            "rationale": "the source states the behaviour",
        },
        "source_refs": overrides.get(
            "source_refs",
            [{"segment_id": "seg_abc123_0001", "confidence": "explicit"}],
        ),
    }
    unit_case = {
        "test_id": "UT-1",
        "title": "normalization trims and lowercases",
        "component": "AuthService",
        "function_under_test": "normalizeEmail",
        "framework": "pytest",
        "file_path_hint": None,
        "setup": overrides.get("setup", ["expected = 'a@b.test'"]),
        "assertions": overrides.get(
            "assertions", ["assert normalizeEmail('  A@B.test ') == expected"]
        ),
        "mocks_needed": [],
        "screen_id": None,
        "source_refs": [{"segment_id": "seg_abc123_0001", "confidence": "explicit"}],
    }
    return {"qa": [qa_case], "developer": [unit_case]}


DEFECTIVE = {
    "unreproducible_precondition": {"title": "login with a locked account"},
    "undefined_fixture_reference": {
        "steps": [{"action": "Open `record_b`", "test_data": None}],
        "preconditions": ["A fixture seeds `record_a`."],
    },
    "vague_expected_result": {"expected_result": "It works"},
    "real_time_dependency": {
        "steps": [
            {
                "action": "Wait 15 minutes before retrying",
                "test_data": "user@test.invalid / wrong-pass-9Z",
            }
        ]
    },
    "undefined_expected_value": {
        "assertions": ["assert total == original_total"],
        "setup": [],
    },
}


@pytest.mark.parametrize("kind", sorted(DEFECTIVE))
def test_one_defect_one_verdict_whatever_the_modality(kind: str) -> None:
    """Requirement: structurally equivalent defective suites are judged alike.

    The suite is the same object in every case; only the notional origin
    differs, and the gate takes a `TestSuite` and cannot see an origin at all.
    This asserts the consequence directly — one defect, one verdict — so a
    future modality-aware branch would break it.
    """
    suite = TestSuite.model_validate(suite_with(**DEFECTIVE[kind]))
    problems = check_quality(suite)

    assert [p.kind for p in problems] == [kind], [p.kind for p in problems]
    assert all(p.severity is Severity.ERROR for p in problems)


def test_a_clean_suite_passes_from_every_notional_origin() -> None:
    """The false-positive side: the baseline shape is accepted."""
    suite = TestSuite.model_validate(
        suite_with(
            title="login rejects a wrong password",
            preconditions=["`login_user` is seeded with a known password by the factory."],
            steps=[
                {"action": "Enter the credentials of `login_user`", "test_data": "u / p"},
                {"action": "Click Log In", "test_data": None},
            ],
        )
    )

    assert check_quality(suite) == []
    assert review_warnings(suite) == []


# --- 4. evidence boundaries: insufficient evidence stays insufficient ------------


def test_a_citation_the_project_does_not_own_is_a_traceability_error() -> None:
    """Requirement: incomplete evidence never becomes a source-backed rule.

    A case may not cite a segment the project never ingested, whatever
    modality it claims to come from. This is the hard floor under the whole
    contract: without it a generated claim could cite nothing checkable.
    """
    suite = TestSuite.model_validate(suite_with())

    report = check_traceability(suite, ["seg_zzzzzz_0009"], origin=Origin.AI_GENERATED)

    assert not report.ok
    assert any(p.kind.value == "unknown_segment" for p in report.problems), [
        p.kind.value for p in report.problems
    ]


def test_an_inferred_claim_needs_a_reviewable_reason_but_is_never_blocked() -> None:
    """Requirement: uncertain behaviour stays labelled and available to review.

    An inference is how a modality's limits are supposed to travel — a
    recording cannot evidence a backend rule, so a case resting on one says
    so. The marking has to be worth reading, which is a warning rather than an
    error because "long enough" is a proxy for "reviewable".
    """
    thin = suite_with(
        source_refs=[
            {
                "segment_id": "seg_abc123_0001",
                "confidence": "inferred",
                "inference_reason": "Inferred.",
            }
        ]
    )
    reasoned = suite_with(
        source_refs=[
            {
                "segment_id": "seg_abc123_0001",
                "confidence": "inferred",
                "inference_reason": (
                    "The capture records only that the UI reached the next screen; "
                    "the status code it returned is not observable from a recording "
                    "and needs product confirmation."
                ),
            }
        ]
    )

    thin_suite = TestSuite.model_validate(thin)
    assert check_quality(thin_suite) == [], "an inference must never block"
    assert [p.kind for p in review_warnings(thin_suite)] == ["thin_inference_reason"]

    reasoned_suite = TestSuite.model_validate(reasoned)
    assert check_quality(reasoned_suite) == []
    assert review_warnings(reasoned_suite) == []


def test_an_explicit_claim_carries_no_warning() -> None:
    """Source-supported claims are the normal case and stay silent."""
    suite = TestSuite.model_validate(suite_with())

    assert check_quality(suite) == []
    assert review_warnings(suite) == []


# --- 5. combined sources: both kept, conflicts left to a human -------------------


def test_combining_two_modalities_keeps_both_sets_of_segments(
    db_session: Session, project: uuid.UUID
) -> None:
    """Requirement: combined inputs preserve both sources.

    Two documents, two provenance shapes, one citable set. Neither modality's
    IDs are dropped or renumbered by the other's arrival.
    """
    ingest(
        db_session,
        project,
        RawInput(
            name="spec.pdf",
            content=make_pdf_bytes(["The login screen requires an email."]),
            declared_type=SourceType.PDF,
        ),
    )
    ingest(
        db_session,
        project,
        RawInput(name="qa.vtt", content=TRANSCRIPT_VTT, declared_type=SourceType.TRANSCRIPT),
    )

    rows = segments_of(db_session, project)
    by_type: dict[SourceType, int] = {}
    for row in rows:
        by_type[row.source_type] = by_type.get(row.source_type, 0) + 1

    assert by_type.get(SourceType.PDF, 0) >= 1
    assert by_type.get(SourceType.TRANSCRIPT, 0) >= 1
    # Both documents' segments are citable, and the ID space does not collide:
    # each document has its own short id, so ordinals can repeat safely.
    assert len({row.segment_id for row in rows}) == len(rows)
    assert {row.segment_id for row in rows} == allowed_segment_ids(db_session, project)


def test_a_mixed_project_is_not_routed_to_the_transcript_only_path(
    db_session: Session, project: uuid.UUID
) -> None:
    """Requirement: conflicting or insufficient evidence stays a review item.

    `app.flow.service` sends an **all**-transcript project through evidence
    extraction. A project mixing a conversation with a specification cannot be
    reconstructed two ways and merged, so it keeps the plain reconstruction —
    a stated limitation rather than a silent reconciliation. Pinned here
    because quietly routing a mixed project either way would be the kind of
    unsupported reconciliation this audit exists to prevent.
    """
    from app.flow.service import _is_transcript_document

    ingest(
        db_session,
        project,
        RawInput(name="qa.vtt", content=TRANSCRIPT_VTT, declared_type=SourceType.TRANSCRIPT),
    )
    ingest(
        db_session,
        project,
        RawInput(
            name="spec.pdf",
            content=make_pdf_bytes(["The login screen requires an email."]),
            declared_type=SourceType.PDF,
        ),
    )

    documents = list(
        db_session.execute(sa.select(Document).where(Document.project_id == project)).scalars()
    )

    assert len(documents) == 2
    flags = [_is_transcript_document(document) for document in documents]
    assert sorted(flags) == [False, True], "one conversation, one specification"
    assert not all(flags), "a mixed project must not route as all-transcript"


def test_a_walkthrough_document_is_never_read_as_a_conversation(
    db_session: Session, project: uuid.UUID
) -> None:
    """A capture is evidence of what was seen, not of what was said.

    Routing one through transcript evidence extraction would invite exactly
    the invented-backend-rule failure the modality boundary exists to stop.
    """
    from app.flow.service import _is_transcript_document

    ingest(
        db_session,
        project,
        RawInput(name="session.walkthrough.json", content=capture_bytes()),
    )
    document = db_session.execute(
        sa.select(Document).where(Document.project_id == project)
    ).scalar_one()

    assert document.source_type == SourceType.HTML
    assert document.metadata_.get("input_format") == "walkthrough"
    assert not _is_transcript_document(document)


# --- 6. the gate is reached from the paths that matter ---------------------------


def test_generation_and_approval_gate_on_quality_but_editing_does_not() -> None:
    """Requirement: the right validation at the right point, for every modality.

    Generation refuses to persist a suite that fails the gate; approval
    refuses to endorse one, including a suite generated before the gate
    existed; editing deliberately refuses neither, because a reviewer has to
    be able to create a version in order to fix one. None of the three reads a
    `source_type`, so this holds for every modality at once.
    """
    from pathlib import Path

    import app.testgen.approval_service as approval
    import app.testgen.service as generation
    from app.testgen import review

    for module in (generation, approval):
        body = Path(module.__file__).read_text(encoding="utf-8")
        assert "check_quality" in body, module.__name__
        # Reading a segment's `source_type` to *record* it in telemetry is
        # fine and `app.testgen.service` does exactly that. What must not
        # exist is a comparison that makes behaviour depend on it.
        for branch in ("source_type ==", "source_type is", "if source_type"):
            assert branch not in body, f"{module.__name__}: {branch}"

    assert "check_quality" not in Path(review.__file__).read_text(encoding="utf-8")


def test_the_export_carries_every_modalitys_segment_ids(db_session: Session) -> None:
    """Requirement: Excel export preserves content and source references.

    The last step a human reads. A suite whose citations vanished here would
    break traceability at the only point most readers ever see, so the IDs are
    asserted in the workbook itself rather than in the artifact behind it.
    """
    from datetime import UTC, datetime
    from io import BytesIO

    from openpyxl import load_workbook

    from app.testgen.export import QA_SHEET, SUMMARY_SHEET, build_workbook

    suite = TestSuite.model_validate(suite_with())
    book = load_workbook(
        BytesIO(
            build_workbook(
                suite,
                project_name="Cross Modality",
                suite_version_no=1,
                flow_version_no=1,
                approved_by="human:qa",
                approved_at=datetime(2026, 10, 10, tzinfo=UTC),
            )
        )
    )

    qa_text = " ".join(
        str(cell.value) for row in book[QA_SHEET].iter_rows(min_row=2) for cell in row if cell.value
    )
    summary_text = " ".join(
        str(cell.value) for row in book[SUMMARY_SHEET].iter_rows() for cell in row if cell.value
    )

    assert "seg_abc123_0001" in qa_text, "the citation reached the QA sheet"
    assert "seg_abc123_0001" in summary_text, "and the summary's cited-segment list"
    assert "login rejects a wrong password" in qa_text


# --- 7. the prompt states the modality boundary it cannot decide -----------------


def test_the_generator_is_told_that_a_recording_cannot_evidence_a_backend_rule() -> None:
    """The audit's one prompt finding, pinned.

    `OBSERVED_SOURCE_RULES` teaches a *reconstruction* to read a capture, and
    `app.testgen.prompt` deliberately does not import it. That left nothing
    telling the *generator* that a UI path which worked is not evidence of a
    status code or an API contract — so a walkthrough-derived suite could
    assert one. Rule 26 says so now.

    Asserted as prompt text because it is not decidable from the artifact: no
    validator can tell a backend claim from a UI one, which is why the rule
    says to narrow or mark rather than to omit, and why this is the honest
    place for it.
    """
    from app.testgen.prompt import SYSTEM_PROMPT

    assert "Evidence has a modality" in SYSTEM_PROMPT
    assert "cannot show a backend rule" in SYSTEM_PROMPT
    assert "narrow the assertion, or mark it `inferred`" in SYSTEM_PROMPT
    # Still inside the cost guard, and the earlier rules survive.
    assert len(SYSTEM_PROMPT) < 20_200  # moved with v22; see test_testgen_both_kinds
    for number in (24, 25, 26):
        assert f"\n{number}. " in SYSTEM_PROMPT


def test_the_quality_gate_still_claims_no_opinion_on_the_modality() -> None:
    """The counterpart: the validator does not pretend to decide rule 26.

    A deterministic check that guessed at which claims are "backend" would
    reject correct work, so `app.testgen.quality` stays modality-blind and the
    boundary is a prompt rule plus human review. This pins the division of
    labour so neither half quietly grows into the other.
    """
    from pathlib import Path

    import app.testgen.quality as module

    body = Path(module.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
    for forbidden in ("source_type", "walkthrough", "observation", "backend"):
        assert forbidden not in body, forbidden


# --- 8. mixed-input routing: the limitation, pinned rather than hidden ----------
#
# An all-transcript project gets transcript evidence extraction
# (chunks -> evidence -> flow -> navigation -> audit). A project that mixes a
# conversation with a specification or a capture gets the plain reconstruction,
# so its transcript-origin segments are NOT put through evidence extraction.
#
# That is a real quality gap and it is NOT fixed here, because the smallest
# correct fix is not small. `build_transcript_flow_prompt` and
# `build_transcript_navigation_prompt` both take findings plus a segment-ID
# allow-list and deliberately do not resend the catalogue -- the synthesis
# prompt's own instruction is to cite only the segment IDs the findings name.
# Routing a mixed project down that path would therefore make every PDF, text
# or capture segment uncitable by construction, and the flow would silently
# represent only the conversation while traceability still reported ok. The
# alternatives are worse or bigger: reconstructing twice and merging two
# `Flow` objects, or a new combined prompt contract carrying findings *and* a
# catalogue, which reverses the cost argument that evidence-only synthesis
# exists for.
#
# So the behaviour is pinned instead. These tests fail the moment the routing
# changes, which is what makes the trade-off a decision rather than a surprise.


def scope_for(db_session: Session, project_id: uuid.UUID) -> Any:
    """The loaded scope, read-only. No provider is constructed or called."""
    from app.config import Settings
    from app.flow.service import FlowReconstructionService

    service = FlowReconstructionService(settings=Settings(_env_file=None))
    return service._load_scope(db_session, project_id=project_id, document_ids=None)


def test_an_all_transcript_project_still_routes_to_evidence_extraction(
    db_session: Session, project: uuid.UUID
) -> None:
    """The no-regression anchor for the benchmark modality."""
    ingest(
        db_session,
        project,
        RawInput(name="qa.vtt", content=TRANSCRIPT_VTT, declared_type=SourceType.TRANSCRIPT),
    )

    scope = scope_for(db_session, project)

    assert scope.is_transcript is True
    assert scope.transcript_segments, "extraction has segments to chunk"


def test_a_static_only_project_still_routes_to_plain_reconstruction(
    db_session: Session, project: uuid.UUID
) -> None:
    """The other no-regression anchor: a specification is not a conversation."""
    ingest(
        db_session,
        project,
        RawInput(
            name="spec.pdf",
            content=make_pdf_bytes(["The login screen requires an email."]),
            declared_type=SourceType.PDF,
        ),
    )

    assert scope_for(db_session, project).is_transcript is False


@pytest.mark.parametrize(
    ("label", "second"),
    [
        (
            "pdf",
            lambda: RawInput(
                name="spec.pdf",
                content=make_pdf_bytes(["The login screen requires an email."]),
                declared_type=SourceType.PDF,
            ),
        ),
        ("text", lambda: RawInput.from_text(name="spec.txt", text=TEXT_REQUIREMENT)),
    ],
)
def test_transcript_plus_a_static_document_keeps_both_sources_but_loses_extraction(
    db_session: Session, project: uuid.UUID, label: str, second: Any
) -> None:
    """The gap, stated exactly: both sources survive, extraction does not.

    What is preserved -- and what a fix must not break -- is provenance: every
    segment from both documents keeps a canonical, stable ID and stays
    citable. What is lost is the transcript half's evidence extraction, so the
    conversation is reconstructed by the single-pass prompt that the
    transcript path was built to replace.
    """
    ingest(
        db_session,
        project,
        RawInput(name="qa.vtt", content=TRANSCRIPT_VTT, declared_type=SourceType.TRANSCRIPT),
    )
    ingest(db_session, project, second())

    scope = scope_for(db_session, project)

    # The gap.
    assert scope.is_transcript is False, label
    # Provenance is intact regardless, which is the part that must stay true.
    rows = segments_of(db_session, project)
    allowed = allowed_segment_ids(db_session, project)
    assert {row.segment_id for row in rows} == allowed
    assert len({row.segment_id for row in rows}) == len(rows), "no ID collision"
    kinds = {row.source_type for row in rows}
    assert SourceType.TRANSCRIPT in kinds, label
    assert len(kinds) == 2, kinds
    # And the transcript half kept the timing provenance the VTT carried, so a
    # future fix has the material it needs to chunk.
    assert [row for row in rows if row.start_time is not None], "cue timings kept"


def test_transcript_plus_a_walkthrough_is_never_read_as_a_conversation(
    db_session: Session, project: uuid.UUID
) -> None:
    """The combination that must *not* be fixed by routing to extraction.

    A capture is evidence of what was seen, not of what was said. Putting its
    observations through transcript extraction would be the invented-backend-
    rule failure the modality boundary exists to stop, so `evidence.observed`
    settles it ahead of any document metadata.
    """
    ingest(
        db_session,
        project,
        RawInput(name="qa.vtt", content=TRANSCRIPT_VTT, declared_type=SourceType.TRANSCRIPT),
    )
    ingest(
        db_session,
        project,
        RawInput(name="session.walkthrough.json", content=capture_bytes()),
    )

    scope = scope_for(db_session, project)

    assert scope.is_transcript is False
    assert scope.evidence.observed, "the capture is recognised as observed material"


def test_a_capture_mislabelled_as_a_transcript_still_routes_as_observed(
    db_session: Session, project: uuid.UUID
) -> None:
    """The adversarial case for the same guard.

    Adapters merge `raw.metadata` last, so a caller who declares a
    `.walkthrough.json` upload a transcript can overwrite the adapter's own
    `input_format`. The observation metadata on the *segments* cannot be
    overwritten that way, which is why it is the signal that decides.
    """
    ingest(
        db_session,
        project,
        RawInput(
            name="session.walkthrough.json",
            content=capture_bytes(),
            declared_type=SourceType.TRANSCRIPT,
            metadata={"input_format": "transcript"},
        ),
    )

    scope = scope_for(db_session, project)

    assert scope.evidence.observed
    assert scope.is_transcript is False, "observed material is never a conversation"


def test_the_transcript_synthesis_prompt_cannot_carry_a_static_catalogue() -> None:
    """Why the fix is not small, asserted against the prompt's own contract.

    Both transcript stages take findings plus an ID allow-list and nothing
    else, and the synthesis prompt tells the model to cite only the IDs the
    findings name. A mixed project routed here would have its PDF, text or
    capture segments uncitable by construction -- which is an architectural
    change, not a configuration change.
    """
    import inspect

    from app.flow.prompt import (
        build_transcript_flow_prompt,
        build_transcript_navigation_prompt,
    )

    for builder in (build_transcript_flow_prompt, build_transcript_navigation_prompt):
        parameters = set(inspect.signature(builder).parameters)
        assert "evidence" in parameters, builder.__name__
        assert "segment_ids" in parameters, builder.__name__
        assert "segments" not in parameters, builder.__name__

    source = inspect.getsource(build_transcript_flow_prompt)
    assert "Cite only the segment IDs the findings" in source
