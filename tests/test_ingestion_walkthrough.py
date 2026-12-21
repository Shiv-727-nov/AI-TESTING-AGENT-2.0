"""Walkthrough capture ingestion tests (M2).

No Playwright, no browser, no network: every test runs from the saved capture
in `tests/walkthrough_fixtures.py`, which is exactly the artifact the recorder
will write. That split is the point of the design — the whole path from
capture to `SourceSegment` is verifiable without a browser installed.
"""

import json
import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.core.errors import AdapterError
from app.ingestion.adapters import JSONAdapter, WalkthroughAdapter
from app.ingestion.base import RawInput
from app.ingestion.registry import default_registry
from app.ingestion.segmentation import SegmentDraft
from app.ingestion.service import IngestionService
from app.ingestion.walkthrough import (
    CAPTURE_VERSION,
    MAX_RENDERED_TEXT_CHARS,
    ActionObservation,
    Control,
    NavigationObservation,
    ScreenObservation,
    WalkthroughCapture,
    render_observation,
    screen_key_for,
)
from app.models import SourceSegment
from app.schemas.enums import SourceType
from tests.walkthrough_fixtures import capture, capture_bytes, capture_data

CAPTURE_NAME = "login.walkthrough.json"


def raw(data: dict[str, Any] | None = None, *, name: str = CAPTURE_NAME) -> RawInput:
    return RawInput(name=name, content=capture_bytes(data))


def segments_of(data: dict[str, Any] | None = None) -> list[SegmentDraft]:
    """Real adapter plus real segmentation, no database."""
    return IngestionService().preview(raw(data))


# --- 1. the capture contract ---------------------------------------------------


def test_the_fixture_capture_is_valid() -> None:
    parsed = capture()
    assert parsed.capture_version == CAPTURE_VERSION
    assert [o.kind for o in parsed.observations] == [
        "screen",
        "action",
        "action",
        "action",
        "navigation",
        "screen",
    ]
    assert parsed.counts() == {"screen": 2, "action": 3, "navigation": 1}


def test_observation_indexes_must_be_contiguous_and_ordered() -> None:
    data = capture_data()
    data["observations"][2]["index"] = 99
    with pytest.raises(ValidationError, match="observation indexes must be"):
        WalkthroughCapture.model_validate(data)


def test_a_navigation_cannot_cite_an_unknown_trigger() -> None:
    data = capture_data()
    data["observations"][4]["trigger_index"] = 42
    with pytest.raises(ValidationError, match="does not match any observation"):
        WalkthroughCapture.model_validate(data)


def test_a_capture_needs_at_least_one_observation() -> None:
    data = capture_data()
    data["observations"] = []
    with pytest.raises(ValidationError):
        WalkthroughCapture.model_validate(data)


def test_an_unknown_observation_kind_is_rejected() -> None:
    data = capture_data()
    data["observations"][0]["kind"] = "screenshot"
    with pytest.raises(ValidationError):
        WalkthroughCapture.model_validate(data)


# --- 2. privacy: a capture cannot carry a secret -------------------------------
#
# By construction, not by filtering. No model has a field for a typed value,
# a cookie, a token or a header, and every model forbids unknown keys — so a
# recorder that tried to record one is rejected at parse time.


@pytest.mark.parametrize(
    "field",
    ["value", "password", "token", "cookies", "local_storage", "headers", "auth"],
)
def test_a_secret_bearing_field_is_rejected_on_an_action(field: str) -> None:
    data = capture_data()
    data["observations"][3][field] = "hunter2"
    with pytest.raises(ValidationError):
        WalkthroughCapture.model_validate(data)


@pytest.mark.parametrize("field", ["value", "cookies", "session_token"])
def test_a_secret_bearing_field_is_rejected_on_an_action_target(field: str) -> None:
    data = capture_data()
    data["observations"][3]["target"][field] = "hunter2"
    with pytest.raises(ValidationError):
        WalkthroughCapture.model_validate(data)


@pytest.mark.parametrize("field", ["value", "cookies", "storage"])
def test_a_secret_bearing_field_is_rejected_on_a_screen(field: str) -> None:
    data = capture_data()
    data["observations"][0][field] = "hunter2"
    with pytest.raises(ValidationError):
        WalkthroughCapture.model_validate(data)


def test_a_control_cannot_carry_a_value() -> None:
    with pytest.raises(ValidationError):
        Control.model_validate(
            {"role": "textbox", "name": "Password", "input_type": "password", "value": "hunter2"}
        )


def test_the_password_field_is_described_without_its_value() -> None:
    """Identity and shape reach the segment; what was typed never exists."""
    text = render_observation(capture().observations[0])
    assert "Password (password, required)" in text
    assert "hunter2" not in text


def test_filling_a_field_records_the_field_not_the_input() -> None:
    action = capture().observations[2]
    assert isinstance(action, ActionObservation)
    assert action.action == "fill"
    rendered = render_observation(action)
    assert rendered == 'On screen "login" the user fills in the "Password" textbox.'


def test_no_rendered_claim_or_metadata_contains_a_secret() -> None:
    """Belt and braces over the whole pipeline, not just one model."""
    for draft in segments_of():
        blob = draft.text + json.dumps(draft.metadata)
        for secret in ("hunter2", "password123", "Bearer ", "session=", "csrf"):
            assert secret not in blob


def test_a_capture_that_smuggles_a_value_never_reaches_segmentation() -> None:
    data = capture_data()
    data["observations"][3]["target"]["value"] = "hunter2"
    with pytest.raises(AdapterError, match="does not match the expected shape"):
        IngestionService().preview(raw(data))


def test_the_rejection_details_do_not_echo_the_offending_value() -> None:
    """A validation error is stored; it must carry locations, not secrets."""
    data = capture_data()
    data["observations"][3]["target"]["value"] = "hunter2"
    with pytest.raises(AdapterError) as exc:
        IngestionService().preview(raw(data))
    assert "hunter2" not in json.dumps(exc.value.to_dict())


# --- 3. screen_key normalization -----------------------------------------------


@pytest.mark.parametrize(
    ("url", "expected"),
    [
        ("https://shop.test/login", "login"),
        ("https://shop.test/", "home"),
        ("https://shop.test", "home"),
        ("https://shop.test/Users/Profile", "users/profile"),
        ("https://shop.test/login?next=/dashboard", "login"),
        ("https://shop.test/login#form", "login"),
        ("https://shop.test/orders/", "orders"),
    ],
)
def test_screen_key_normalizes_a_url_to_its_route(url: str, expected: str) -> None:
    assert screen_key_for(url) == expected


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("https://shop.test/users/123/edit", "https://shop.test/users/456/edit"),
        (
            "https://shop.test/orders/2f1c9e2a-0000-4000-8000-000000000001",
            "https://shop.test/orders/9b7d4c11-0000-4000-8000-000000000002",
        ),
        ("https://shop.test/files/a1b2c3d4e5f6a7", "https://shop.test/files/ffeeddccbbaa99"),
        ("https://shop.test/login?next=/a", "https://shop.test/login?next=/b"),
    ],
    ids=["numeric-id", "uuid", "hex-digest", "query-string"],
)
def test_the_same_logical_route_normalizes_consistently(first: str, second: str) -> None:
    assert screen_key_for(first) == screen_key_for(second)


@pytest.mark.parametrize(
    ("first", "second"),
    [
        ("https://shop.test/login", "https://shop.test/logout"),
        ("https://shop.test/users/123", "https://shop.test/orders/123"),
        ("https://shop.test/users/123/edit", "https://shop.test/users/123/delete"),
        ("https://shop.test/users", "https://shop.test/users/123"),
        ("https://shop.test/v2/login", "https://shop.test/login"),
    ],
    ids=["sibling", "different-collection", "different-verb", "depth", "version-prefix"],
)
def test_genuinely_different_routes_stay_distinct(first: str, second: str) -> None:
    assert screen_key_for(first) != screen_key_for(second)


def test_a_short_numeric_looking_word_is_not_masked() -> None:
    """Conservative: merging two real screens is worse than two keys for one."""
    assert screen_key_for("https://shop.test/v2/checkout") == "v2/checkout"
    assert screen_key_for("https://shop.test/step2") == "step2"


# --- 4. deterministic rendering ------------------------------------------------


def test_a_screen_renders_its_structure() -> None:
    assert render_observation(capture().observations[0]) == (
        'Screen "Sign in" at /login. Headings: Sign in. '
        "Fields: Email (email, required), Password (password, required). "
        "Buttons: Log in. Links: Forgot password. "
        "Visible text: Sign in to your account to continue."
    )


def test_a_click_renders_its_target() -> None:
    assert render_observation(capture().observations[3]) == (
        'On screen "login" the user clicks the "Log in" button.'
    )


def test_a_navigation_renders_the_transition() -> None:
    assert render_observation(capture().observations[4]) == (
        'Screen "login" navigates to screen "dashboard" at /dashboard.'
    )


def test_rendering_is_deterministic() -> None:
    assert [render_observation(o) for o in capture().observations] == [
        render_observation(o) for o in capture().observations
    ]


def test_long_visible_text_is_capped_in_the_claim() -> None:
    data = capture_data()
    data["observations"][0]["text"] = "word " * 500
    rendered = render_observation(WalkthroughCapture.model_validate(data).observations[0])
    assert rendered.endswith("...")
    assert len(rendered) < MAX_RENDERED_TEXT_CHARS + 300


def test_an_empty_screen_still_renders_a_claim() -> None:
    observation = ScreenObservation(index=0, url="https://shop.test/blank", screen_key="blank")
    assert render_observation(observation) == 'Screen "blank" at /blank.'


def test_a_navigation_without_a_known_trigger_still_renders() -> None:
    observation = NavigationObservation(
        index=0,
        from_url="https://shop.test/a",
        to_url="https://shop.test/b",
        from_screen_key="a",
        to_screen_key="b",
    )
    assert "navigates to screen" in render_observation(observation)


# --- 5. the adapter and registry precedence ------------------------------------


def test_the_adapter_produces_html_with_a_walkthrough_format() -> None:
    document = WalkthroughAdapter().normalize(raw())
    assert document.source_type is SourceType.HTML
    assert document.metadata["input_format"] == "walkthrough"
    assert document.metadata["adapter"] == "walkthrough"
    assert document.metadata["start_url"] == "https://shop.test/login"
    assert document.metadata["screen_count"] == 2
    assert document.metadata["action_count"] == 3
    assert document.metadata["navigation_count"] == 1


def test_every_observation_becomes_one_atomic_block() -> None:
    blocks = WalkthroughAdapter().normalize(raw()).blocks
    assert len(blocks) == 6
    assert all(block.atomic for block in blocks)


def test_a_capture_filename_routes_to_the_walkthrough_adapter() -> None:
    assert default_registry().select(raw()).name == "walkthrough"


def test_an_ordinary_json_file_still_routes_to_the_json_adapter() -> None:
    """The precedence regression: both adapters see `.json`."""
    export = json.dumps({"segments": [{"text": "An ordinary exported record."}]})
    selected = default_registry().select(RawInput(name="export.json", content=export))
    assert selected.name == "json"


def test_a_capture_is_recognised_by_content_when_misnamed() -> None:
    selected = default_registry().select(raw(name="export.json"))
    assert selected.name == "walkthrough"


def test_the_walkthrough_adapter_is_registered_before_the_json_adapter() -> None:
    names = [a.name for a in default_registry().adapters]
    assert names.index("walkthrough") < names.index("json")


@pytest.mark.parametrize(
    "name", ["login.walkthrough.json", "LOGIN.WALKTHROUGH.JSON", "a/b/c.walkthrough.json"]
)
def test_the_suffix_match_is_case_insensitive(name: str) -> None:
    assert WalkthroughAdapter().can_handle(RawInput(name=name, content=b"{}")) is True


def test_can_handle_declines_an_unrelated_json_envelope() -> None:
    export = json.dumps({"observations": ["no capture_version here"]})
    assert WalkthroughAdapter().can_handle(RawInput(name="x.json", content=export)) is False


def test_can_handle_never_raises_on_binary_content() -> None:
    assert WalkthroughAdapter().can_handle(RawInput(name="x.bin", content=b"\x00\xff\xfe")) is False


def test_the_json_adapter_would_not_claim_a_capture_first() -> None:
    """Belt and braces: ordering is what protects this, not JSONAdapter."""
    assert JSONAdapter().can_handle(raw()) is True, "which is exactly why order matters"


def test_malformed_json_is_an_adapter_error() -> None:
    with pytest.raises(AdapterError, match="not valid JSON"):
        WalkthroughAdapter().normalize(RawInput(name=CAPTURE_NAME, content=b'{"broken'))


def test_a_capture_with_no_observations_is_an_adapter_error() -> None:
    data = capture_data()
    data["observations"] = []
    with pytest.raises(AdapterError, match="does not match the expected shape"):
        WalkthroughAdapter().normalize(raw(data))


# --- 6. segmentation ------------------------------------------------------------


def test_each_observation_becomes_exactly_one_segment() -> None:
    drafts = segments_of()
    assert len(drafts) == 6
    assert [d.ordinal for d in drafts] == [0, 1, 2, 3, 4, 5]


def test_segments_keep_the_observation_order() -> None:
    assert [d.metadata["observation_index"] for d in segments_of()] == [0, 1, 2, 3, 4, 5]
    assert [d.metadata["observation_kind"] for d in segments_of()] == [
        "screen",
        "action",
        "action",
        "action",
        "navigation",
        "screen",
    ]


def test_segments_carry_the_screen_and_url_metadata() -> None:
    drafts = segments_of()
    assert [d.metadata["screen_key"] for d in drafts] == [
        "login",
        "login",
        "login",
        "login",
        "dashboard",
        "dashboard",
    ]
    assert drafts[0].metadata["url"] == "https://shop.test/login"
    assert drafts[4].metadata["url"] == "https://shop.test/dashboard"


def test_an_action_segment_names_its_target() -> None:
    action = segments_of()[3]
    assert action.metadata["action"] == "click"
    assert action.metadata["target_role"] == "button"
    assert action.metadata["target_name"] == "Log in"


def test_a_navigation_segment_links_both_screens_and_its_trigger() -> None:
    navigation = segments_of()[4]
    assert navigation.metadata["from_screen_key"] == "login"
    assert navigation.metadata["screen_key"] == "dashboard"
    assert navigation.metadata["trigger_index"] == 3


def test_every_segment_records_the_input_format_and_capture_version() -> None:
    for draft in segments_of():
        assert draft.metadata["input_format"] == "walkthrough"
        assert draft.metadata["capture_version"] == CAPTURE_VERSION
        assert draft.source_type is SourceType.HTML


def test_an_observation_is_never_split_into_sentences() -> None:
    """A screen claim has several sentences; it stays one citable segment."""
    screen = segments_of()[0]
    assert screen.text.count(".") > 3
    assert screen.text == render_observation(capture().observations[0])


def test_segmentation_is_deterministic() -> None:
    assert [d.text for d in segments_of()] == [d.text for d in segments_of()]


# --- 7. through the real ingestion service into PostgreSQL ---------------------


def test_a_capture_persists_canonical_segments(db_session: Session, project_id: uuid.UUID) -> None:
    result = IngestionService().ingest(db_session, project_id=project_id, raw=raw())

    assert result.adapter == "walkthrough"
    assert result.source_type == SourceType.HTML.value
    assert result.segment_count == 6

    rows = list(
        db_session.execute(
            sa.select(SourceSegment)
            .where(SourceSegment.document_id == result.document_id)
            .order_by(SourceSegment.ordinal)
        ).scalars()
    )
    assert [row.segment_id for row in rows] == result.segment_ids
    assert all(row.segment_id.startswith("seg_") for row in rows)
    assert [row.ordinal for row in rows] == [0, 1, 2, 3, 4, 5]
    assert rows[3].metadata_["target_name"] == "Log in"
    assert rows[4].metadata_["from_screen_key"] == "login"


def test_persisted_walkthrough_segments_carry_no_secret(
    db_session: Session, project_id: uuid.UUID
) -> None:
    result = IngestionService().ingest(db_session, project_id=project_id, raw=raw())
    rows = list(
        db_session.execute(
            sa.select(SourceSegment).where(SourceSegment.document_id == result.document_id)
        ).scalars()
    )
    for row in rows:
        blob = row.text + json.dumps(row.metadata_)
        assert "hunter2" not in blob
        assert "value" not in row.metadata_
