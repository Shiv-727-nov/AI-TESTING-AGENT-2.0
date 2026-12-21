"""Resolving a source reference back to the evidence that supports it.

A `segment_id` in a flow artifact identified a row and nothing more: there was
no way to ask what `seg_7f3a91_0003` actually says without querying the database
by hand. These pin the read path that closes that — the stored excerpt, the
source-specific locator, the provenance, and the refusals.

Three source types are seeded on purpose, because their locators genuinely
differ: a PDF paragraph has a page and no timestamps, a transcript turn has
timestamps and no page, a captured observation has a route and a step index. The
envelope is one shape; `available` is what tells a client which coordinates this
particular segment has, so nothing has to display a fabricated zero.

Security is tested, not assumed: a second project's segments are seeded and
asked for by id.

Offline — no provider and no browser.
"""

import uuid
from collections.abc import Iterator

import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient
from sqlalchemy.orm import Session

from app.db import get_db
from app.main import create_app
from app.models import Document, FlowVersion, Project, SourceSegment, Website
from app.schemas.evidence import MAX_BULK_SEGMENTS

BASE = "/api/v1/projects"

PDF_DOC = uuid.UUID("a1a1a1a1-0000-4000-8000-000000000001")
TRANSCRIPT_DOC = uuid.UUID("b2b2b2b2-0000-4000-8000-000000000002")
CAPTURE_DOC = uuid.UUID("c3c3c3c3-0000-4000-8000-000000000003")

PDF_TEXT = "The cart must reject a quantity below one. Quantity defaults to one."
TRANSCRIPT_TEXT = "Tester: the user must enter a valid email before continuing."
CAPTURE_TEXT = "Screen /checkout shows a Continue button and an Email field."

#: A captured URL with exactly the kind of query string `safe_url` exists to
#: drop: a GET form puts whatever the user typed into it.
CAPTURED_URL = "https://shop.example.test/checkout?token=secret123&email=a@b.test#/step2"


@pytest.fixture
def api_db(db_engine: sa.Engine) -> Iterator[Session]:
    """A session whose commits become savepoints, as the other API tests use."""
    connection = db_engine.connect()
    transaction = connection.begin()
    session = Session(
        bind=connection,
        autoflush=False,
        expire_on_commit=False,
        join_transaction_mode="create_savepoint",
    )
    try:
        yield session
    finally:
        session.close()
        transaction.rollback()
        connection.close()


@pytest.fixture
def client(api_db: Session) -> Iterator[TestClient]:
    app = create_app()
    app.dependency_overrides[get_db] = lambda: api_db
    with TestClient(app) as test_client:
        yield test_client
    app.dependency_overrides.clear()


def make_project(session: Session, name: str) -> uuid.UUID:
    website = Website(name=f"{name} {uuid.uuid4().hex[:8]}", base_url="https://example.test")
    project = Project(website=website, name=name)
    session.add(project)
    session.flush()
    return project.id


def add_document(
    session: Session,
    project_id: uuid.UUID,
    document_id: uuid.UUID,
    *,
    filename: str,
    source_type: str,
) -> None:
    session.add(
        Document(
            id=document_id,
            project_id=project_id,
            filename=filename,
            source_type=source_type,
            storage_path=f"inline://test/{filename}",
            metadata_={},
        )
    )
    session.flush()


def add_segment(
    session: Session,
    document_id: uuid.UUID,
    segment_id: str,
    text: str,
    *,
    source_type: str,
    ordinal: int = 0,
    page: int | None = None,
    start_time: float | None = None,
    end_time: float | None = None,
    metadata: dict[str, object] | None = None,
) -> None:
    session.add(
        SourceSegment(
            document_id=document_id,
            segment_id=segment_id,
            text=text,
            source_type=source_type,
            ordinal=ordinal,
            page=page,
            start_time=start_time,
            end_time=end_time,
            metadata_=metadata or {},
        )
    )
    session.flush()


@pytest.fixture
def seeded(api_db: Session) -> dict[str, object]:
    """One project with three source types, plus a second project to be denied."""
    project_id = make_project(api_db, "Evidence")
    add_document(api_db, project_id, PDF_DOC, filename="spec.pdf", source_type="pdf")
    add_document(
        api_db,
        project_id,
        TRANSCRIPT_DOC,
        filename="meeting.transcript",
        source_type="transcript",
    )
    add_document(
        api_db,
        project_id,
        CAPTURE_DOC,
        filename="capture.walkthrough.json",
        source_type="html",
    )

    add_segment(
        api_db,
        PDF_DOC,
        "seg_a1a1a1_0001",
        PDF_TEXT,
        source_type="pdf",
        ordinal=4,
        page=7,
    )
    add_segment(
        api_db,
        TRANSCRIPT_DOC,
        "seg_b2b2b2_0001",
        TRANSCRIPT_TEXT,
        source_type="transcript",
        ordinal=11,
        start_time=192.5,
        end_time=197.25,
    )
    add_segment(
        api_db,
        CAPTURE_DOC,
        "seg_c3c3c3_0001",
        CAPTURE_TEXT,
        source_type="html",
        ordinal=2,
        metadata={
            "input_format": "walkthrough",
            "url": CAPTURED_URL,
            "screen_key": "shop.example.test/checkout",
            "observation_index": 5,
            "observation_kind": "screen",
        },
    )

    other_id = make_project(api_db, "Someone else")
    other_doc = uuid.UUID("d4d4d4d4-0000-4000-8000-000000000004")
    add_document(api_db, other_id, other_doc, filename="private.pdf", source_type="pdf")
    add_segment(
        api_db,
        other_doc,
        "seg_d4d4d4_0001",
        "A competitor's confidential requirement.",
        source_type="pdf",
        ordinal=0,
        page=1,
    )
    return {"project": project_id, "other": other_id, "other_segment": "seg_d4d4d4_0001"}


# --- single-segment lookup ------------------------------------------------------


def test_a_segment_resolves_to_its_exact_stored_text(
    client: TestClient, seeded: dict[str, object]
) -> None:
    """Verbatim, not summarised — the whole point of the resolver."""
    response = client.get(f"{BASE}/{seeded['project']}/evidence/segments/seg_a1a1a1_0001")

    assert response.status_code == 200
    body = response.json()
    assert body["text"] == PDF_TEXT
    assert body["char_count"] == len(PDF_TEXT)
    assert body["segment_id"] == "seg_a1a1a1_0001"
    assert body["filename"] == "spec.pdf"
    assert body["source_type"] == "pdf"
    assert body["document_id"] == str(PDF_DOC)


def test_a_document_segment_carries_its_page(client: TestClient, seeded: dict[str, object]) -> None:
    body = client.get(f"{BASE}/{seeded['project']}/evidence/segments/seg_a1a1a1_0001").json()

    assert body["location"]["page"] == 7
    assert body["location"]["ordinal"] == 4
    assert body["location"]["start_time"] is None
    assert body["location"]["available"] == ["ordinal", "page"], (
        "a PDF has no timestamps, and the client is told so rather than shown 0"
    )


def test_a_transcript_segment_carries_its_timestamps(
    client: TestClient, seeded: dict[str, object]
) -> None:
    body = client.get(f"{BASE}/{seeded['project']}/evidence/segments/seg_b2b2b2_0001").json()

    assert body["location"]["start_time"] == pytest.approx(192.5)
    assert body["location"]["end_time"] == pytest.approx(197.25)
    assert body["location"]["page"] is None
    assert body["location"]["available"] == ["ordinal", "start_time", "end_time"]


def test_a_captured_segment_carries_its_step_and_a_sanitised_url(
    client: TestClient, seeded: dict[str, object]
) -> None:
    """The privacy contract holds on the way out, not only on the way in.

    `safe_url` drops the query string wholesale because that is where a GET form
    puts whatever was typed — a passphrase, an OAuth code, a reset token. A read
    API that returned the stored URL unfiltered would undo that.
    """
    body = client.get(f"{BASE}/{seeded['project']}/evidence/segments/seg_c3c3c3_0001").json()

    url = body["location"]["url"]
    assert url == "https://shop.example.test/checkout#/step2"
    assert "token=secret123" not in url
    assert "secret123" not in response_text(body)
    assert "a@b.test" not in response_text(body)
    assert body["location"]["screen_key"] == "shop.example.test/checkout"
    assert body["location"]["observation_index"] == 5
    assert body["location"]["observation_kind"] == "screen"


def response_text(body: object) -> str:
    import json

    return json.dumps(body)


def test_an_unknown_segment_is_a_404(client: TestClient, seeded: dict[str, object]) -> None:
    response = client.get(f"{BASE}/{seeded['project']}/evidence/segments/seg_nope_0001")
    assert response.status_code == 404


def test_an_unknown_project_is_a_404(client: TestClient) -> None:
    response = client.get(f"{BASE}/{uuid.uuid4()}/evidence/segments/seg_a1a1a1_0001")
    assert response.status_code == 404


# --- authorization --------------------------------------------------------------


def test_another_projects_segment_is_not_readable_by_id(
    client: TestClient, seeded: dict[str, object]
) -> None:
    """Knowing an id is not access, and the text never appears in the response."""
    response = client.get(f"{BASE}/{seeded['project']}/evidence/segments/{seeded['other_segment']}")

    assert response.status_code == 404
    assert "confidential" not in response.text
    assert "private.pdf" not in response.text


def test_the_bulk_route_names_a_foreign_reference_without_revealing_it(
    client: TestClient, seeded: dict[str, object]
) -> None:
    """`forbidden` is actionable; it still leaks no text, filename or project."""
    response = client.post(
        f"{BASE}/{seeded['project']}/evidence/segments",
        json={"segment_ids": ["seg_a1a1a1_0001", seeded["other_segment"]]},
    )

    assert response.status_code == 200
    body = response.json()
    assert [item["segment_id"] for item in body["resolved"]] == ["seg_a1a1a1_0001"]
    assert len(body["unresolved"]) == 1
    assert body["unresolved"][0]["reason"] == "forbidden"
    assert "confidential" not in response.text
    assert "private.pdf" not in response.text


# --- bulk lookup ----------------------------------------------------------------


def test_bulk_resolution_preserves_the_requested_order(
    client: TestClient, seeded: dict[str, object]
) -> None:
    asked = ["seg_c3c3c3_0001", "seg_a1a1a1_0001", "seg_b2b2b2_0001"]
    body = client.post(
        f"{BASE}/{seeded['project']}/evidence/segments", json={"segment_ids": asked}
    ).json()

    assert [item["segment_id"] for item in body["resolved"]] == asked
    assert body["unresolved"] == []


def test_bulk_resolution_collapses_duplicates(
    client: TestClient, seeded: dict[str, object]
) -> None:
    body = client.post(
        f"{BASE}/{seeded['project']}/evidence/segments",
        json={"segment_ids": ["seg_a1a1a1_0001", "seg_a1a1a1_0001"]},
    ).json()

    assert len(body["resolved"]) == 1


def test_bulk_resolution_reports_each_miss_individually(
    client: TestClient, seeded: dict[str, object]
) -> None:
    body = client.post(
        f"{BASE}/{seeded['project']}/evidence/segments",
        json={"segment_ids": ["seg_a1a1a1_0001", "seg_missing_0001", "seg_missing_0002"]},
    ).json()

    assert len(body["resolved"]) == 1
    assert [item["segment_id"] for item in body["unresolved"]] == [
        "seg_missing_0001",
        "seg_missing_0002",
    ]
    assert {item["reason"] for item in body["unresolved"]} == {"not_found"}


def test_an_oversized_bulk_request_is_refused(
    client: TestClient, seeded: dict[str, object]
) -> None:
    """The bound is in the schema, so it is a 422 rather than a slow query."""
    response = client.post(
        f"{BASE}/{seeded['project']}/evidence/segments",
        json={"segment_ids": [f"seg_x_{i:06d}" for i in range(MAX_BULK_SEGMENTS + 1)]},
    )
    assert response.status_code == 422


@pytest.mark.parametrize(
    "payload",
    [
        {"segment_ids": []},
        {"segment_ids": ["not a valid id!"]},
        {"segment_ids": "seg_a1a1a1_0001"},
        {"wrong_key": ["seg_a1a1a1_0001"]},
        {},
    ],
)
def test_a_malformed_bulk_request_is_refused(
    client: TestClient, seeded: dict[str, object], payload: dict[str, object]
) -> None:
    response = client.post(f"{BASE}/{seeded['project']}/evidence/segments", json=payload)
    assert response.status_code == 422


def test_a_read_changes_nothing(
    client: TestClient, api_db: Session, seeded: dict[str, object]
) -> None:
    """A panel calls this on every selection; it must not be a write path."""
    before = api_db.execute(
        sa.select(SourceSegment.text).where(SourceSegment.segment_id == "seg_a1a1a1_0001")
    ).scalar_one()

    client.get(f"{BASE}/{seeded['project']}/evidence/segments/seg_a1a1a1_0001")
    client.post(
        f"{BASE}/{seeded['project']}/evidence/segments",
        json={"segment_ids": ["seg_a1a1a1_0001"]},
    )

    after = api_db.execute(
        sa.select(SourceSegment.text).where(SourceSegment.segment_id == "seg_a1a1a1_0001")
    ).scalar_one()
    assert after == before


# --- a whole flow version -------------------------------------------------------


def flow_artifact(**overrides: object) -> dict[str, object]:
    """A small flow citing the seeded segments, with a verified span."""
    explicit = {"segment_id": "seg_a1a1a1_0001", "confidence": "explicit"}
    span = {
        "segment_id": "seg_a1a1a1_0001",
        "confidence": "explicit",
        # "a quantity below one" in PDF_TEXT.
        "start_char": PDF_TEXT.index("a quantity below one"),
        "end_char": PDF_TEXT.index("a quantity below one") + len("a quantity below one"),
        "asserted_by": ["flow_transcript_extract", "flow_transcript_reconstruct"],
    }
    inferred = {
        "segment_id": "seg_b2b2b2_0001",
        "confidence": "inferred",
        "inference_reason": "The turn implies a validation on the email field.",
    }
    artifact: dict[str, object] = {
        "schema_version": 1,
        "name": "Checkout",
        "entry_screen_id": "scr_cart",
        "screens": [
            {
                "screen_id": "scr_cart",
                "name": "Cart",
                "elements": [
                    {
                        "element_id": "el_qty",
                        "label": "Quantity",
                        "element_type": "field",
                        "source_refs": [span],
                    }
                ],
                "actions": [
                    {
                        "action_id": "act_update",
                        "description": "Update the quantity",
                        "element_id": "el_qty",
                        "source_refs": [explicit],
                    }
                ],
                "rules": [
                    {
                        "rule_id": "r_min",
                        "description": "Quantity must be at least one.",
                        "source_refs": [explicit, inferred],
                    }
                ],
                "source_refs": [explicit],
            }
        ],
        "navigation": [],
        "rules": [],
        "source_refs": [explicit],
    }
    artifact.update(overrides)
    return artifact


@pytest.fixture
def versioned(api_db: Session, seeded: dict[str, object]) -> dict[str, object]:
    row = FlowVersion(
        project_id=seeded["project"],
        version_no=1,
        origin="ai_generated",
        artifact=flow_artifact(),
        created_by="ai:test",
        is_current=True,
    )
    api_db.add(row)
    api_db.flush()
    return seeded


def test_the_flow_evidence_map_resolves_every_claim(
    client: TestClient, versioned: dict[str, object]
) -> None:
    body = client.get(f"{BASE}/{versioned['project']}/evidence/flow/versions/1").json()

    kinds = {entity["kind"] for entity in body["entities"]}
    assert {"flow", "screen", "element", "action", "rule"} <= kinds
    assert body["unresolved"] == []
    assert body["unsupported_paths"] == []
    # Every reference carries its resolved segment and its stored text.
    element = next(e for e in body["entities"] if e["kind"] == "element")
    reference = element["references"][0]
    assert reference["segment"]["text"] == PDF_TEXT


def test_a_verified_span_returns_the_highlighted_excerpt(
    client: TestClient, versioned: dict[str, object]
) -> None:
    """The span is checked against the stored text before it is applied."""
    body = client.get(f"{BASE}/{versioned['project']}/evidence/flow/versions/1").json()

    element = next(e for e in body["entities"] if e["kind"] == "element")
    reference = element["references"][0]
    assert reference["span_status"] == "verified"
    assert reference["excerpt"] == "a quantity below one"
    assert reference["asserted_by"] == [
        "flow_transcript_extract",
        "flow_transcript_reconstruct",
    ]


def test_a_reference_without_a_span_is_absent_not_broken(
    client: TestClient, versioned: dict[str, object]
) -> None:
    body = client.get(f"{BASE}/{versioned['project']}/evidence/flow/versions/1").json()

    action = next(e for e in body["entities"] if e["kind"] == "action")
    reference = action["references"][0]
    assert reference["span_status"] == "absent"
    assert reference["excerpt"] is None
    assert reference["segment"]["text"] == PDF_TEXT, "still fully resolved"


def test_claim_provenance_is_reported_separately_from_the_stage(
    client: TestClient, versioned: dict[str, object]
) -> None:
    """An inferred claim keeps its reason; a stage history does not overwrite it."""
    body = client.get(f"{BASE}/{versioned['project']}/evidence/flow/versions/1").json()

    rule = next(e for e in body["entities"] if e["kind"] == "rule")
    by_confidence = {ref["confidence"]: ref for ref in rule["references"]}
    assert by_confidence["explicit"]["inference_reason"] is None
    assert (
        by_confidence["inferred"]["inference_reason"]
        == "The turn implies a validation on the email field."
    )


def test_the_map_answers_which_claims_use_a_segment(
    client: TestClient, versioned: dict[str, object]
) -> None:
    """The reverse index: one segment, every claim that cites it."""
    body = client.get(f"{BASE}/{versioned['project']}/evidence/flow/versions/1").json()

    usage = {item["segment_id"]: item["used_by"] for item in body["usage"]}
    assert "seg_a1a1a1_0001" in usage
    assert any("scr_cart" in label for label in usage["seg_a1a1a1_0001"])
    assert usage["seg_b2b2b2_0001"] == ["rule:r_min"]


def test_a_stale_span_is_reported_rather_than_applied(
    client: TestClient, api_db: Session, seeded: dict[str, object]
) -> None:
    """A span created against longer text must not highlight the wrong words."""
    row = FlowVersion(
        project_id=seeded["project"],
        version_no=1,
        origin="ai_generated",
        artifact=flow_artifact(
            screens=[
                {
                    "screen_id": "scr_cart",
                    "name": "Cart",
                    "elements": [],
                    "actions": [],
                    "rules": [],
                    "source_refs": [
                        {
                            "segment_id": "seg_a1a1a1_0001",
                            "confidence": "explicit",
                            "start_char": 10,
                            "end_char": len(PDF_TEXT) + 50,
                        }
                    ],
                }
            ]
        ),
        created_by="ai:test",
        is_current=True,
    )
    api_db.add(row)
    api_db.flush()

    body = client.get(f"{BASE}/{seeded['project']}/evidence/flow/versions/1").json()

    screen = next(e for e in body["entities"] if e["kind"] == "screen")
    reference = screen["references"][0]
    assert reference["span_status"] == "stale"
    assert reference["excerpt"] is None, "no guess is offered"
    assert reference["segment"]["text"] == PDF_TEXT, "the segment still resolves"


def test_an_unknown_flow_version_is_a_404(client: TestClient, seeded: dict[str, object]) -> None:
    response = client.get(f"{BASE}/{seeded['project']}/evidence/flow/versions/99")
    assert response.status_code == 404


# --- control-level locators for a capture ----------------------------------------
#
# The report before this one noted that a capture's locator exposed
# `observation_index` and `screen_key` but did not say *which control* an
# element-level claim was about. It turned out the recorder already persists
# that: an action observation stores `target_role` and `target_name`, and a
# navigation observation stores `from_screen_key` and `trigger_index`. Exposing
# them needed only the resolver's allowlist and the envelope that mirrors it -
# no change to the recorder, the capture prompts, the selectors or the stage
# order.


ACTION_DOC = uuid.UUID("f6f6f6f6-0000-4000-8000-000000000006")


@pytest.fixture
def captured(api_db: Session) -> dict[str, object]:
    """A capture whose observations are an action, a navigation and a screen."""
    project_id = make_project(api_db, "Capture locators")
    add_document(
        api_db,
        project_id,
        ACTION_DOC,
        filename="capture.walkthrough.json",
        source_type="html",
    )
    add_segment(
        api_db,
        ACTION_DOC,
        "seg_f6f6f6_0001",
        "Clicked the Continue button on /checkout.",
        source_type="html",
        ordinal=0,
        metadata={
            "input_format": "walkthrough",
            "observation_index": 7,
            "observation_kind": "action",
            "url": "https://shop.example.test/checkout?session=abc",
            "screen_key": "shop.example.test/checkout",
            "action": "click",
            "target_role": "button",
            "target_name": "Continue",
        },
    )
    add_segment(
        api_db,
        ACTION_DOC,
        "seg_f6f6f6_0002",
        "Navigated from /checkout to /delivery.",
        source_type="html",
        ordinal=1,
        metadata={
            "input_format": "walkthrough",
            "observation_index": 8,
            "observation_kind": "navigation",
            "url": "https://shop.example.test/delivery",
            "screen_key": "shop.example.test/delivery",
            "from_screen_key": "shop.example.test/checkout",
            "trigger_index": 7,
        },
    )
    add_segment(
        api_db,
        ACTION_DOC,
        "seg_f6f6f6_0003",
        "Screen /checkout shows Email, Quantity and Continue.",
        source_type="html",
        ordinal=2,
        metadata={
            "input_format": "walkthrough",
            "observation_index": 6,
            "observation_kind": "screen",
            "url": "https://shop.example.test/checkout",
            "screen_key": "shop.example.test/checkout",
            "control_count": 3,
            # A list of role/name pairs, which the locator deliberately does not
            # surface: a screen observation singles no control out.
            "controls": [
                {"role": "textbox", "name": "Email"},
                {"role": "textbox", "name": "Quantity"},
                {"role": "button", "name": "Continue"},
            ],
        },
    )
    return {"project": project_id}


def test_an_action_observation_names_the_control_it_acted_on(
    client: TestClient, captured: dict[str, object]
) -> None:
    """Which control an element-level claim is about, from data already recorded."""
    body = client.get(f"{BASE}/{captured['project']}/evidence/segments/seg_f6f6f6_0001").json()

    location = body["location"]
    assert location["action"] == "click"
    assert location["target_role"] == "button"
    assert location["target_name"] == "Continue"
    assert location["observation_index"] == 7
    assert "target_role" in location["available"]
    assert "target_name" in location["available"]
    # Still sanitised: the session parameter is dropped like any other query.
    assert location["url"] == "https://shop.example.test/checkout"
    assert "abc" not in response_text(body)


def test_a_navigation_observation_names_where_it_came_from(
    client: TestClient, captured: dict[str, object]
) -> None:
    body = client.get(f"{BASE}/{captured['project']}/evidence/segments/seg_f6f6f6_0002").json()

    location = body["location"]
    assert location["from_screen_key"] == "shop.example.test/checkout"
    assert location["trigger_index"] == 7
    assert location["target_role"] is None, "a navigation acts on no control"
    assert set(location["available"]) >= {"from_screen_key", "trigger_index"}


def test_a_screen_observation_reports_a_count_and_singles_no_control_out(
    client: TestClient, captured: dict[str, object]
) -> None:
    """The honest limit: a screen observation does not identify one control.

    It records a list of them, and picking one would be a guess. The count is
    surfaced; the list is not, because the controls are already named in the
    segment text a reviewer is reading.
    """
    body = client.get(f"{BASE}/{captured['project']}/evidence/segments/seg_f6f6f6_0003").json()

    location = body["location"]
    assert location["control_count"] == 3
    assert location["target_name"] is None
    assert "controls" not in location, "the raw list is not part of the locator"
    assert "Email" in body["text"], "the controls are named in the evidence itself"


# --- source to test --------------------------------------------------------------


QA_CASE = {
    "test_id": "TC-1",
    "title": "Reject a quantity below one",
    "category": "functional",
    "screen_id": "scr_cart",
    "steps": [{"action": "Set the quantity to 0"}],
    "expected_result": "An inline message appears",
    "priority": "high",
}


@pytest.fixture
def suite_versioned(api_db: Session, seeded: dict[str, object]) -> dict[str, object]:
    """A test suite citing the seeded PDF segment, with a verified span."""
    from app.models import TestCaseVersion

    span_start = PDF_TEXT.index("a quantity below one")
    case = {
        **QA_CASE,
        "source_refs": [
            {
                "segment_id": "seg_a1a1a1_0001",
                "confidence": "explicit",
                "start_char": span_start,
                "end_char": span_start + len("a quantity below one"),
                "asserted_by": ["testgen"],
            },
            {
                "segment_id": "seg_b2b2b2_0001",
                "confidence": "inferred",
                "inference_reason": "The turn implies the message wording.",
            },
        ],
    }
    row = TestCaseVersion(
        project_id=seeded["project"],
        version_no=1,
        origin="ai_generated",
        artifact={"schema_version": 1, "qa": [case], "developer": []},
        created_by="ai:test",
        is_current=True,
    )
    api_db.add(row)
    api_db.flush()
    return seeded


def test_the_test_suite_evidence_map_resolves_each_cases_citations(
    client: TestClient, suite_versioned: dict[str, object]
) -> None:
    """Source to test, through the same resolver a flow goes through."""
    response = client.get(f"{BASE}/{suite_versioned['project']}/evidence/tests/versions/1")

    assert response.status_code == 200
    body = response.json()
    cases = [entity for entity in body["entities"] if entity["references"]]
    assert cases, "the case's citations were resolved"
    references = cases[0]["references"]
    assert len(references) == 2, "multiple supporting segments per test"
    by_confidence = {ref["confidence"]: ref for ref in references}
    assert by_confidence["explicit"]["span_status"] == "verified"
    assert by_confidence["explicit"]["excerpt"] == "a quantity below one"
    assert by_confidence["explicit"]["segment"]["text"] == PDF_TEXT
    assert by_confidence["inferred"]["inference_reason"] == "The turn implies the message wording."
    assert by_confidence["inferred"]["span_status"] == "absent"


def test_the_test_evidence_map_answers_which_cases_use_a_segment(
    client: TestClient, suite_versioned: dict[str, object]
) -> None:
    body = client.get(f"{BASE}/{suite_versioned['project']}/evidence/tests/versions/1").json()

    usage = {item["segment_id"]: item["used_by"] for item in body["usage"]}
    assert "seg_a1a1a1_0001" in usage
    assert any("TC-1" in label for label in usage["seg_a1a1a1_0001"])


def test_reading_test_evidence_changes_no_status(
    client: TestClient, api_db: Session, suite_versioned: dict[str, object]
) -> None:
    """A read-oriented route: nothing is approved, executed or marked passed."""
    from app.models import TestCaseVersion

    before = api_db.execute(
        sa.select(TestCaseVersion.artifact, TestCaseVersion.is_current).where(
            TestCaseVersion.project_id == suite_versioned["project"]
        )
    ).one()

    client.get(f"{BASE}/{suite_versioned['project']}/evidence/tests/versions/1")

    after = api_db.execute(
        sa.select(TestCaseVersion.artifact, TestCaseVersion.is_current).where(
            TestCaseVersion.project_id == suite_versioned["project"]
        )
    ).one()
    assert after == before, "the stored artifact is byte-identical"
    # And read through the contract, the case is still untouched: not run, and
    # the version is whatever it was, not newly promoted.
    from app.schemas.enums import ExecutionStatus
    from app.schemas.testing import TestSuite

    suite = TestSuite.model_validate(after.artifact)
    assert suite.qa[0].status is ExecutionStatus.NOT_RUN
    assert after.is_current == before.is_current


def test_an_unknown_test_suite_version_is_a_404(
    client: TestClient, seeded: dict[str, object]
) -> None:
    response = client.get(f"{BASE}/{seeded['project']}/evidence/tests/versions/99")
    assert response.status_code == 404
