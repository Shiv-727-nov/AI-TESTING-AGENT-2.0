import json
import re

import pytest
from pydantic import ValidationError

from app.schemas import Flow, Screen, SourceConfidence
from tests.factories import FLOW_SEGMENT_IDS, replaced, valid_flow_data, without


def _locs(exc: pytest.ExceptionInfo[ValidationError]) -> list[tuple[str | int, ...]]:
    return [tuple(e["loc"]) for e in exc.value.errors()]


# --- valid objects & serialization -------------------------------------------


def test_flow_builds_from_llm_style_dict() -> None:
    flow = Flow.model_validate(valid_flow_data())
    assert flow.schema_version == 1
    assert [s.screen_id for s in flow.screens] == ["login", "dashboard"]
    email = flow.screens[0].elements[0]
    assert email.required is True
    assert email.validations[0].kind == "format"
    assert flow.navigation[0].action_id == "submit-login"
    assert flow.screens[1].elements == [] and flow.screens[1].source_refs[0].segment_id == "seg-006"


def test_flow_builds_from_python_objects() -> None:
    flow = Flow(name="Minimal", screens=[Screen(screen_id="home", name="Home")])
    assert flow.navigation == [] and flow.rules == [] and flow.source_refs == []


def test_flow_json_roundtrip_is_lossless() -> None:
    data = valid_flow_data()
    flow = Flow.model_validate(data)
    assert Flow.model_validate_json(flow.model_dump_json()) == flow
    assert flow.model_dump(mode="json", exclude_unset=True) == data


def test_flow_enums_serialize_as_plain_strings() -> None:
    dumped = json.loads(Flow.model_validate(valid_flow_data()).model_dump_json())
    assert dumped["screens"][0]["rules"][0]["source_refs"][0]["confidence"] == "inferred"
    assert dumped["schema_version"] == 1


def test_flow_json_schema_is_strict() -> None:
    schema = Flow.model_json_schema()
    assert schema["additionalProperties"] is False
    assert schema["$defs"]["SourceConfidence"]["enum"] == ["explicit", "inferred"]
    assert all(
        d.get("additionalProperties") is False
        for n, d in schema["$defs"].items()
        if d.get("type") == "object"
    )


# --- required fields ---------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ("name",),
        ("screens",),
        ("screens", 0, "screen_id"),
        ("screens", 0, "name"),
        ("screens", 0, "elements", 0, "element_id"),
        ("screens", 0, "elements", 0, "label"),
        ("screens", 0, "elements", 0, "element_type"),
        ("screens", 0, "elements", 0, "validations", 0, "description"),
        ("screens", 0, "actions", 0, "action_id"),
        ("screens", 0, "actions", 0, "description"),
        ("screens", 0, "rules", 0, "rule_id"),
        ("screens", 0, "rules", 0, "description"),
        ("navigation", 0, "from_screen_id"),
        ("navigation", 0, "to_screen_id"),
        ("rules", 0, "description"),
        ("screens", 0, "elements", 0, "source_refs", 0, "segment_id"),
        ("navigation", 0, "source_refs", 0, "confidence"),
    ],
)
def test_required_field_missing_is_rejected(path: tuple[str | int, ...]) -> None:
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(without(valid_flow_data(), *path))
    assert (path, "missing") in [(tuple(e["loc"]), e["type"]) for e in exc.value.errors()]


def test_flow_requires_at_least_one_screen() -> None:
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(replaced(valid_flow_data(), "screens", value=[]))
    assert exc.value.errors()[0]["type"] == "too_short"


# --- invalid enum / literal values --------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ("screens", 0, "source_refs", 0, "confidence"),
        ("screens", 0, "elements", 0, "validations", 0, "source_refs", 0, "confidence"),
        ("screens", 0, "rules", 0, "source_refs", 0, "confidence"),
        ("navigation", 0, "source_refs", 0, "confidence"),
    ],
)
def test_invalid_nested_confidence_rejected(path: tuple[str | int, ...]) -> None:
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(replaced(valid_flow_data(), *path, value="probable"))
    assert [(tuple(e["loc"]), e["type"]) for e in exc.value.errors()] == [(path, "enum")]


@pytest.mark.parametrize("version", [2, "1", 0])
def test_unknown_schema_version_rejected(version: object) -> None:
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(replaced(valid_flow_data(), "schema_version", value=version))
    assert _locs(exc) == [("schema_version",)]


# --- malformed nested structures ---------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("screens",), {"screen_id": "login", "name": "Login"}),
        (("screens", 0, "elements"), "email, password"),
        (("screens", 0, "elements", 0, "validations", 0), "must be an email"),
        (("screens", 0, "elements", 0, "source_refs"), ["seg-002"]),
        (("screens", 0, "elements", 0, "source_refs"), {"segment_id": "seg-002"}),
        (("screens", 0, "elements", 0, "required"), "yes"),
        (("screens", 0, "actions", 0, "element_id"), {"id": "submit"}),
        (("screens", 0, "name"), ["Login"]),
        (("navigation", 0), None),
        (("rules",), [{"rule": "no id"}]),
    ],
)
def test_malformed_nested_structure_rejected(path: tuple[str | int, ...], value: object) -> None:
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(replaced(valid_flow_data(), *path, value=value))
    assert any(loc[: len(path)] == path for loc in _locs(exc)), _locs(exc)


@pytest.mark.parametrize(
    "path",
    [
        ("confidence_score",),
        ("screens", 0, "url"),
        ("screens", 0, "actions", 0, "target_screen"),
        ("screens", 0, "elements", 0, "source_refs", 0, "quote"),
    ],
)
def test_unknown_keys_rejected(path: tuple[str | int, ...]) -> None:
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(replaced(valid_flow_data(), *path, value="x"))
    assert [(tuple(e["loc"]), e["type"]) for e in exc.value.errors()] == [(path, "extra_forbidden")]


# --- cross-references --------------------------------------------------------


@pytest.mark.parametrize(
    ("path", "value", "message"),
    [
        (("screens", 1, "screen_id"), "login", "duplicate screen_id(s): ['login']"),
        (("entry_screen_id",), "checkout", "entry_screen_id 'checkout' does not match"),
        (("navigation", 0, "to_screen_id"), "settings", "to_screen_id 'settings' does not match"),
        (("navigation", 0, "from_screen_id"), "home", "from_screen_id 'home' does not match"),
        (("navigation", 0, "action_id"), "open-menu", "action_id 'open-menu' does not match"),
        (("screens", 0, "elements", 1, "element_id"), "email", "duplicate element_id(s)"),
        (("screens", 0, "actions", 0, "element_id"), "forgot", "element_id 'forgot' does not"),
        (("rules", 0, "rule_id"), "lockout", "duplicate rule_id(s): ['lockout']"),
    ],
)
def test_broken_cross_reference_rejected(
    path: tuple[str | int, ...], value: str, message: str
) -> None:
    with pytest.raises(ValidationError, match=re.escape(message)):
        Flow.model_validate(replaced(valid_flow_data(), *path, value=value))


def test_cross_reference_problems_are_reported_together() -> None:
    data = replaced(valid_flow_data(), "entry_screen_id", value="checkout")
    data = replaced(data, "navigation", 0, "to_screen_id", value="settings")
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(data)
    message = str(exc.value)
    assert "entry_screen_id 'checkout'" in message and "to_screen_id 'settings'" in message


def test_duplicate_action_id_rejected() -> None:
    data = valid_flow_data()
    data["screens"][0]["actions"].append(dict(data["screens"][0]["actions"][0]))
    with pytest.raises(ValidationError, match=re.escape("duplicate action_id(s)")):
        Flow.model_validate(data)


# --- traceability ------------------------------------------------------------


def test_source_refs_are_collected_from_every_level() -> None:
    flow = Flow.model_validate(valid_flow_data())
    assert flow.referenced_segment_ids() == FLOW_SEGMENT_IDS


def test_inferred_ref_survives_roundtrip_deep_in_flow() -> None:
    flow = Flow.model_validate(valid_flow_data())
    restored = Flow.model_validate_json(flow.model_dump_json())
    ref = restored.screens[0].elements[1].validations[0].source_refs[0]
    assert ref.confidence is SourceConfidence.INFERRED
    assert ref.inference_reason == "Password policy section applies to login"


def test_nested_explicit_ref_with_reason_rejected_at_its_location() -> None:
    path = ("screens", 0, "elements", 0, "source_refs", 0)
    data = replaced(valid_flow_data(), *path, "inference_reason", value="guess")
    with pytest.raises(ValidationError) as exc:
        Flow.model_validate(data)
    [error] = exc.value.errors()
    assert tuple(error["loc"]) == path
    assert "only allowed when confidence is 'inferred'" in error["msg"]


def test_source_refs_default_to_empty_for_human_authored_items() -> None:
    assert Screen(screen_id="x", name="X").source_refs == []
