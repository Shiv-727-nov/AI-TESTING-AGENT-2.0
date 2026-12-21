"""Accounting for every source segment — the fourth coverage question.

**The question this answers.** A real approved flow reported 38/38 claims cited,
100% claim coverage and **54.84% segment coverage** (17 of 31). Neither number
could tell a reviewer whether the uncited 14 were page headers or requirements,
and the two failure modes are opposite: a flow that omits a requirement still
scores 100% claim coverage, while driving segment coverage to 100% would mean
citing a footer as an application rule - fabrication.

`app.flow.source_coverage` classifies every segment by the role its text plays
and reports an uncited one only where the role means the flow owed something.

The fixture below is a **synthetic three-page specification** built to exercise
every role, not a copy of any real document: no project, document or segment ID
from any real run appears in this file, and the classifier contains no domain
vocabulary either. That is the property under test - a coverage audit that only
worked on one PDF would be worthless.

Offline: pure functions and one read-only endpoint. No provider, no network.
"""

import uuid
from typing import Any

import pytest

from app.flow.source_coverage import (
    FLOW_OWED,
    TEST_RELEVANT,
    SegmentRole,
    audit_source_coverage,
)


def seg(ordinal: int, text: str) -> dict[str, Any]:
    return {"segment_id": f"seg_abc123_{ordinal:04d}", "ordinal": ordinal, "text": text}


#: One synthetic specification, with a segment for every role the classifier
#: knows. Written generically - "the entry screen", "the list screen" - so no
#: real product's wording leaks into a test of generic document structure.
SPEC: list[dict[str, Any]] = [
    seg(
        0,
        "Sample requirements - for pipeline verification Page 1 Example Portal "
        "| Document ID EX-SPEC-01 Scope 2 screens Version 1.0",
    ),
    seg(
        1,
        "Purpose and boundaries. Use it to verify the whole path from ingestion "
        "to export, with a human review step in the middle of the run.",
    ),
    seg(
        2,
        "Treat only statements in this document as source requirements. Do not "
        "invent APIs, database behaviour, or additional screens.",
    ),
    seg(
        3,
        "In scope: sign in, view a list, submit an entry. Out of scope: real "
        "authentication, notifications, and persistence between sessions.",
    ),
    seg(
        4,
        "S-01 - Entry screen. Fields: Identifier and Secret. Both are required. "
        "Identifier must match the documented pattern.",
    ),
    seg(
        5,
        "If either field is missing, keep the user on this screen and show a "
        "field-level required message.",
    ),
    seg(
        6,
        "On success, navigate to S-02. Selecting Continue opens the list screen "
        "and shows the signed-in identifier.",
    ),
    seg(
        7,
        "RULE-01 The Secret is required. Missing fields receive required "
        "validation messages and submission is blocked.",
    ),
    seg(
        8,
        "RULE-02 A submitted entry must contain at least ten characters after "
        "trimming. A shorter trimmed entry is rejected.",
    ),
    seg(
        9,
        "Primary workflow Step Actor action Expected result 1 Open S-01 and "
        "enter the documented values. The list screen appears.",
    ),
    seg(10, "Sample requirements - for pipeline verification Page 2 Example Portal"),
    seg(
        11,
        "QA / system tests: cover the happy path, missing required fields, and "
        "an invalid identifier format.",
    ),
    seg(
        12,
        "Developer / unit tests: cover identifier format validation and trimmed "
        "length validation. Keep unit tests tied to specific rules.",
    ),
    seg(
        13,
        "Quality checks: every test has a stable ID, a level, a title, "
        "preconditions, and steps or input.",
    ),
    seg(
        14,
        "No requirement exists for review workflows, attendance effects, or duplicate detection.",
    ),
    seg(
        15,
        "Where the document does not define an implementation detail, record an "
        "explicit inference rather than presenting it as a source fact.",
    ),
    seg(
        16,
        "End-to-end pass condition. The system ingests this document and "
        "produces traceable structured data for both screens.",
    ),
]


def ref(segment_id: str) -> dict[str, str]:
    return {"segment_id": segment_id, "confidence": "explicit"}


def flow_citing(*ordinals: int) -> dict[str, Any]:
    """A minimal flow artifact citing exactly the given segments."""
    ids = [f"seg_abc123_{ordinal:04d}" for ordinal in ordinals]
    return {
        "name": "Example",
        "screens": [
            {
                "screen_id": "s-01",
                "name": "Entry",
                "elements": [
                    {
                        "element_id": "identifier",
                        "label": "Identifier",
                        "element_type": "text_input",
                        "source_refs": [ref(ids[0])],
                    }
                ],
                "actions": [
                    {
                        "action_id": "submit",
                        "description": "The user submits the form",
                        "element_id": "identifier",
                        "source_refs": [ref(i) for i in ids[1:]] or [ref(ids[0])],
                    }
                ],
                "rules": [],
                "source_refs": [ref(ids[0])],
            }
        ],
        "navigation": [],
        "rules": [],
        "source_refs": [ref(ids[0])],
    }


# --- 1. every segment is accounted for ----------------------------------------


def test_every_segment_appears_in_the_report_exactly_once() -> None:
    """Accountability, not sampling: nothing is silently skipped."""
    report = audit_source_coverage(SPEC, flow_citing(4, 5))

    assert report.segment_count == len(SPEC)
    ids = [s.segment_id for s in report.segments]
    assert len(set(ids)) == len(SPEC)
    assert ids == sorted(ids), "ordered by the document's own ordinals"
    assert all(s.role in set(SegmentRole) for s in report.segments)


def test_every_segment_carries_a_reason_for_its_classification() -> None:
    """A reviewer must be able to disagree with the classifier, which means
    seeing why it decided. An audit that only emits a verdict is unauditable."""
    report = audit_source_coverage(SPEC, flow_citing(4))

    assert all(s.reason for s in report.segments)


@pytest.mark.parametrize(
    ("ordinal", "expected"),
    [
        (0, SegmentRole.METADATA),  # title block with a page marker
        (2, SegmentRole.INTERPRETATION),  # "treat only statements ... do not invent"
        (3, SegmentRole.NEGATIVE_SCOPE),  # opens by declaring scope
        (4, SegmentRole.RULE),  # "are required", "must match"
        (6, SegmentRole.WORKFLOW),  # "navigate to", "selecting ... opens"
        (7, SegmentRole.RULE),  # named rule plus modal
        (10, SegmentRole.METADATA),  # running header
        (11, SegmentRole.TEST_CONSTRAINT),  # "QA / system tests: cover ..."
        (12, SegmentRole.TEST_CONSTRAINT),  # "Developer / unit tests: ..."
        (14, SegmentRole.NEGATIVE_SCOPE),  # "no requirement exists for"
        (15, SegmentRole.INTERPRETATION),  # "record an explicit inference"
        (16, SegmentRole.ACCEPTANCE),  # "pass condition"
    ],
)
def test_the_roles_are_read_from_generic_document_structure(
    ordinal: int, expected: SegmentRole
) -> None:
    """Repetition, modal verbs, imperative address, list markers - no domain words."""
    report = audit_source_coverage(SPEC, flow_citing(4))
    found = {s.ordinal: s.role for s in report.segments}

    assert found[ordinal] is expected


def test_the_classifier_contains_no_domain_vocabulary() -> None:
    """The property that makes the audit general rather than a fixture fitter."""
    import inspect

    from app.flow import source_coverage

    source = inspect.getsource(source_coverage).lower()
    # Domain *markers* - product names, document-specific nouns, real IDs - not
    # ordinary English that happens to appear in prose ("the flow leaves a
    # requirement uncited" is not domain vocabulary).
    for word in (
        "campusone",
        "student",
        "dashboard",
        "sign-in",
        "apply for leave",
        "seg_c9376b",
        "aa9628e5",
        "c9376b71",
    ):
        assert word not in source, word


# --- 2. the four metrics are kept apart ---------------------------------------


def test_full_claim_coverage_can_coexist_with_a_missing_requirement() -> None:
    """The distinction the old numbers could not express.

    Every claim in this flow cites a segment - claim coverage would read 100% -
    and a rule the document states is represented nowhere. One percentage is not
    a substitute for another, and this is the case that proves it.
    """
    report = audit_source_coverage(SPEC, flow_citing(4, 5, 6, 7, 9))

    missing = {s.segment_id for s in report.uncovered_requirements}
    assert "seg_abc123_0008" in missing, "RULE-02 is stated and not represented"
    assert report.requirement_coverage < 1.0
    assert report.ok is False


def test_citation_coverage_and_requirement_coverage_are_different_numbers() -> None:
    """Low citation coverage is not by itself a defect."""
    report = audit_source_coverage(SPEC, flow_citing(4, 5, 6, 7, 8, 9))

    assert report.segment_citation_coverage < 0.5, "most segments are not cited"
    assert report.requirement_coverage == 1.0, "and every owed segment is"
    assert report.ok is True


def test_metadata_and_instructions_are_never_counted_as_missing() -> None:
    """A page footer must not become a fabricated application rule."""
    report = audit_source_coverage(SPEC, flow_citing(4, 5, 6, 7, 8, 9))
    uncited_roles = {s.role for s in report.segments if not s.cited}

    assert SegmentRole.METADATA in uncited_roles
    assert SegmentRole.INTERPRETATION in uncited_roles
    assert not report.uncovered_requirements
    for role in (SegmentRole.METADATA, SegmentRole.INTERPRETATION, SegmentRole.ACCEPTANCE):
        assert role not in FLOW_OWED


def test_a_requirement_mapped_to_a_claim_is_reported_with_the_claim_path() -> None:
    """ "Represented" is evidence, not an assertion: the path is reported."""
    report = audit_source_coverage(SPEC, flow_citing(4, 8))
    by_id = {s.segment_id: s for s in report.segments}

    rule = by_id["seg_abc123_0008"]
    assert rule.cited is True
    assert rule.claims, "the flow paths that cite it"
    assert any("screens[0]" in path for path in rule.claims)


def test_an_unmapped_requirement_produces_an_actionable_warning() -> None:
    """The finding has to name the segment and say what it is."""
    report = audit_source_coverage(SPEC, flow_citing(4, 5))
    warnings = report.warnings()

    assert warnings
    assert any("seg_abc123_0008" in w for w in warnings)
    assert any("not cited by any flow claim" in w for w in warnings)


def test_an_unclassified_segment_is_flagged_for_a_human_rather_than_passed() -> None:
    """An open question is not a pass."""
    odd = [*SPEC, seg(17, "Zxqv mmbl, præt wvv nn qqz jjl tttt uuuu oooo iiii.")]
    report = audit_source_coverage(odd, flow_citing(4, 5, 6, 7, 8, 9))

    assert any(s.role is SegmentRole.UNCLASSIFIED for s in report.segments)
    assert report.needs_review
    assert report.ok is False
    assert any("needs a human read" in w for w in report.warnings())


def test_a_duplicate_segment_is_recognised_rather_than_demanded_twice() -> None:
    report = audit_source_coverage([*SPEC, seg(17, SPEC[7]["text"])], flow_citing(4, 5, 6, 7, 8, 9))
    roles = {s.ordinal: s.role for s in report.segments}

    assert roles[17] is SegmentRole.DUPLICATE
    assert not report.uncovered_requirements


# --- 3. the test-generation side of the gap -----------------------------------


def test_test_constraints_are_reported_as_relevant_to_generation() -> None:
    """The real finding behind 17/31, stated as a property.

    Test-level constraints are not flow defects - a flow has nowhere to put
    "cover the happy path" - but test generation's catalogue is the flow's own
    citations, so an uncited constraint is invisible to it. The audit says so
    rather than leaving it to be discovered.
    """
    report = audit_source_coverage(SPEC, flow_citing(4, 5, 6, 7, 8, 9))

    relevant = {s.segment_id for s in report.test_relevant_uncited}
    assert "seg_abc123_0011" in relevant, "the QA targets"
    assert "seg_abc123_0012" in relevant, "the unit-test targets"
    assert "seg_abc123_0014" in relevant, "what must not be invented"
    assert any("test generation cannot see it" in w for w in report.warnings())
    # ...and they are not counted as flow defects.
    assert not report.uncovered_requirements
    for role in TEST_RELEVANT:
        assert role not in FLOW_OWED


def test_a_cited_constraint_is_not_reported_as_a_gap() -> None:
    """Citing it in the flow is one legitimate remedy, and closes the finding."""
    # Every test-relevant segment cited: the scope declaration (3), the QA and
    # unit targets (11, 12), the quality bar (13) and the negative scope (14).
    report = audit_source_coverage(SPEC, flow_citing(4, 5, 6, 7, 8, 9, 3, 11, 12, 13, 14))

    assert not report.test_relevant_uncited
    assert report.ok is True


# --- 4. shapes, inputs and backwards compatibility ----------------------------


def test_the_audit_reads_orm_rows_contracts_and_plain_dicts() -> None:
    """One helper for every caller: a service, an endpoint, a stored artifact."""

    class Row:
        def __init__(self, payload: dict[str, Any]) -> None:
            self.segment_id = payload["segment_id"]
            self.ordinal = payload["ordinal"]
            self.text = payload["text"]

    flow = flow_citing(4, 5, 6, 7, 8, 9)
    from_dicts = audit_source_coverage(SPEC, flow)
    from_rows = audit_source_coverage([Row(s) for s in SPEC], flow)

    assert from_dicts.to_dict() == from_rows.to_dict()


def test_a_flow_with_no_citations_at_all_is_reported_not_crashed() -> None:
    """The degenerate input still produces an account of every segment."""
    report = audit_source_coverage(SPEC, {"name": "x", "screens": [], "source_refs": []})

    assert report.cited_count == 0
    assert report.segment_citation_coverage == 0.0
    assert len(report.uncovered_requirements) == len(report.substantive)
    assert report.ok is False


def test_a_document_with_no_substantive_requirements_scores_one() -> None:
    """An empty denominator is not a zero: nothing owed means nothing missing."""
    report = audit_source_coverage(
        [seg(0, "Sample requirements Page 1 Example"), seg(1, "Do not invent APIs.")],
        {"name": "x", "screens": [], "source_refs": []},
    )

    assert report.substantive == ()
    assert report.requirement_coverage == 1.0
    assert report.ok is True


def test_the_payload_names_all_four_metrics_and_never_merges_them() -> None:
    """A caller cannot accidentally read one as another."""
    payload = audit_source_coverage(SPEC, flow_citing(4, 5, 6, 7, 8, 9)).to_dict()

    for key in (
        "segment_citation_coverage",
        "requirement_coverage",
        "substantive_count",
        "uncovered_requirement_ids",
        "test_relevant_uncited_ids",
        "needs_review_ids",
    ):
        assert key in payload, key
    assert "claim coverage" in payload["metrics_note"]
    assert payload["segment_citation_coverage"] != payload["requirement_coverage"]


def test_the_summary_payload_can_omit_the_per_segment_detail() -> None:
    """The response carries counts; the endpoint carries the whole table."""
    report = audit_source_coverage(SPEC, flow_citing(4))

    assert "segments" not in report.to_dict(include_segments=False)
    assert len(report.to_dict()["segments"]) == len(SPEC)


# --- 5. over HTTP, against a stored version -----------------------------------


def test_the_endpoint_audits_a_stored_flow_without_touching_it(
    db_session: Any,
) -> None:
    """Read-only, free, and safe to run against an already approved version.

    That is the point: a coverage answer for a flow that has already been
    approved, with no provider call and no new run.
    """
    import sqlalchemy as sa
    from fastapi.testclient import TestClient

    from app.db import get_db
    from app.main import create_app
    from app.models.artifact import FlowVersion
    from tests.testgen_fixtures import seed_approved

    seeded = seed_approved(db_session)
    before = (
        db_session.execute(
            sa.select(FlowVersion).where(FlowVersion.project_id == seeded.project_id)
        )
        .scalars()
        .all()
    )
    snapshot = [(row.id, row.version_no, row.artifact) for row in before]

    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as client:
        response = client.get(f"/api/v1/projects/{seeded.project_id}/flow/source-coverage")
    app.dependency_overrides.clear()

    assert response.status_code == 200
    body = response.json()
    assert body["flow_version_no"] >= 1
    assert body["segment_count"] >= 1
    assert len(body["segments"]) == body["segment_count"]
    assert "requirement_coverage" in body and "segment_citation_coverage" in body

    after = (
        db_session.execute(
            sa.select(FlowVersion).where(FlowVersion.project_id == seeded.project_id)
        )
        .scalars()
        .all()
    )
    assert [(r.id, r.version_no, r.artifact) for r in after] == snapshot, "unchanged"


def test_the_endpoint_404s_for_an_unknown_version(db_session: Any) -> None:
    from fastapi.testclient import TestClient

    from app.db import get_db
    from app.main import create_app
    from tests.testgen_fixtures import seed_approved

    seeded = seed_approved(db_session)
    app = create_app()
    app.dependency_overrides[get_db] = lambda: db_session
    with TestClient(app) as client:
        missing = client.get(
            f"/api/v1/projects/{seeded.project_id}/flow/source-coverage?version_no=99"
        )
        unknown = client.get(f"/api/v1/projects/{uuid.uuid4()}/flow/source-coverage")
    app.dependency_overrides.clear()

    assert missing.status_code == 404
    assert unknown.status_code == 404
