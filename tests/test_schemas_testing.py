import json
import re

import pytest
from pydantic import ValidationError

from app.schemas import (
    Flow,
    Priority,
    QATestCase,
    QATestCategory,
    SourceConfidence,
    TestSuite,
    UnitTestCase,
)
from app.schemas.enums import Grounding
from tests.factories import replaced, valid_flow_data, valid_suite_data, without


def _locs(exc: pytest.ExceptionInfo[ValidationError]) -> list[tuple[str | int, ...]]:
    return [tuple(e["loc"]) for e in exc.value.errors()]


# --- valid objects & serialization -------------------------------------------


def test_suite_builds_from_llm_style_dict() -> None:
    suite = TestSuite.model_validate(valid_suite_data())
    qa, dev = suite.qa[0], suite.developer[0]
    assert isinstance(qa, QATestCase) and isinstance(dev, UnitTestCase)
    assert qa.category is QATestCategory.POSITIVE and qa.priority is Priority.CRITICAL
    assert [s.test_data for s in qa.steps] == ["user@example.com", "CorrectHorse1", None]
    assert dev.function_under_test == "validateEmail" and dev.screen_id == "login"


def test_suite_json_roundtrip_is_lossless() -> None:
    data = valid_suite_data()
    suite = TestSuite.model_validate(data)

    assert TestSuite.model_validate_json(suite.model_dump_json()) == suite
    # Re-reading the dump gives the same object, which is the losslessness
    # that matters: nothing is dropped and nothing changes meaning.
    assert TestSuite.model_validate(suite.model_dump(mode="json")) == suite


def test_validation_completes_the_canonical_form_and_says_so() -> None:
    """Three fields are derived, and a derived field is a set field.

    `test_type` from `category`, `expected_results` from `expected_result`, and
    each step's `step_number` from its position - each one what the singular
    form already meant, so a case that sends neither gains no claim it did not
    make. They show up under `exclude_unset` because validation assigned them,
    and they are persisted because `app.artifacts.versioning` dumps everything:
    a stored suite carries the complete canonical structure.
    """
    data = valid_suite_data()
    suite = TestSuite.model_validate(data)

    dumped = suite.model_dump(mode="json", exclude_unset=True)
    for index, case in enumerate(dumped["qa"]):
        source = data["qa"][index]
        assert case["test_type"] == [source["category"]]
        assert case["expected_results"] == [source["expected_result"]]
        assert [step["step_number"] for step in case["steps"]] == list(
            range(1, len(source["steps"]) + 1)
        )
        # Everything else is exactly what was sent.
        derived = {"test_type", "expected_results"}
        assert {key: value for key, value in case.items() if key not in derived} == {
            **source,
            "steps": [
                {**step, "step_number": position}
                for position, step in enumerate(source["steps"], start=1)
            ],
        }
    assert dumped["developer"] == data["developer"]


def test_suite_enums_serialize_as_plain_strings() -> None:
    dumped = json.loads(TestSuite.model_validate(valid_suite_data()).model_dump_json())
    assert (dumped["qa"][1]["category"], dumped["qa"][1]["priority"]) == ("validation", "high")


def test_qa_only_and_developer_only_suites_are_valid() -> None:
    data = valid_suite_data()
    assert TestSuite.model_validate({"qa": data["qa"]}).developer == []
    assert TestSuite.model_validate({"developer": data["developer"]}).qa == []


def test_suite_json_schema_is_strict() -> None:
    schema = TestSuite.model_json_schema()
    assert schema["additionalProperties"] is False
    # The specification's section 4 names nineteen testing categories, and a
    # case carries every one that applies. The original five lead and keep
    # their stored spellings, so an older artifact reads unchanged.
    assert schema["$defs"]["QATestCategory"]["enum"] == [
        "positive",
        "negative",
        "edge",
        "validation",
        "business_rule",
        "functional",
        "state_transition",
        "integration",
        "ui",
        "api",
        "security",
        "accessibility",
        "compatibility",
        "performance",
        "reliability",
        "regression",
        "data_integrity",
        "concurrency",
        "exploratory",
    ]
    assert schema["$defs"]["Priority"]["enum"] == ["critical", "high", "medium", "low"]


@pytest.mark.parametrize("category", [member.value for member in QATestCategory])
def test_every_qa_category_accepted(category: str) -> None:
    """Parameterised over the enum itself, so a new category is covered at once."""
    suite = TestSuite.model_validate(
        replaced(valid_suite_data(), "qa", 0, "category", value=category)
    )
    assert suite.qa[0].category == category


def test_unit_test_optional_fields_default() -> None:
    case = UnitTestCase.model_validate(
        {
            "test_id": "UT-9",
            "title": "t",
            "component": "C",
            "function_under_test": "f",
            "framework": "pytest",
            "assertions": ["f() == 1"],
        }
    )
    assert (case.setup, case.mocks_needed, case.file_path_hint, case.screen_id) == (
        [],
        [],
        None,
        None,
    )
    assert case.source_refs == []


# --- required fields ---------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        ("qa", 0, "test_id"),
        ("qa", 0, "title"),
        ("qa", 0, "category"),
        ("qa", 0, "screen_id"),
        ("qa", 0, "steps"),
        ("qa", 0, "steps", 0, "action"),
        ("qa", 0, "expected_result"),
        ("qa", 0, "priority"),
        ("qa", 0, "source_refs", 0, "confidence"),
        ("developer", 0, "test_id"),
        ("developer", 0, "title"),
        # `component`, `function_under_test` and `framework` were here until
        # the grounding field landed. They name an implementation, and no
        # modality this project ingests is source code - so requiring them
        # obliged every developer case to invent symbols nothing could confirm.
        # See `test_the_implementation_fields_are_optional` below.
        ("developer", 0, "assertions"),
        ("developer", 0, "source_refs", 0, "segment_id"),
    ],
)
def test_required_field_missing_is_rejected(path: tuple[str | int, ...]) -> None:
    with pytest.raises(ValidationError) as exc:
        TestSuite.model_validate(without(valid_suite_data(), *path))
    assert (path, "missing") in [(tuple(e["loc"]), e["type"]) for e in exc.value.errors()]


@pytest.mark.parametrize("field", ["component", "function_under_test", "framework"])
def test_the_implementation_fields_are_optional(field: str) -> None:
    """A developer case may name no implementation at all.

    They were required, and nothing this project ingests is source code, so the
    contract itself was asking for an invention: a real run produced
    `PricingEngine.calculateDisplayedPrice` on a `jest` framework from a web
    walkthrough. A case that has inspected nothing now says so through
    `grounding` and leaves these unset.
    """
    suite = TestSuite.model_validate(without(valid_suite_data(), "developer", 0, field))

    assert getattr(suite.developer[0], field) is None
    assert suite.developer[0].grounding is Grounding.DISCOVERY_REQUIRED


def test_grounding_defaults_to_the_safe_value() -> None:
    """A case that never said has not inspected anything, so say that.

    This is what lets every suite stored before the field existed read as the
    discovery requirement it always was, with no migration and no rewritten row.
    """
    suite = TestSuite.model_validate(valid_suite_data())

    assert suite.developer[0].grounding is Grounding.DISCOVERY_REQUIRED


def test_behavior_support_has_no_default() -> None:
    """Absence is the truthful reading for a case nobody classified.

    A default would have been a claim about every stored case - that its
    outcome was stated, or derived, or open - which this project never made.
    Generation is required to state one; stored history is not back-filled.
    Taken away explicitly, because the shared fixture now supplies it - the
    question here is what the *contract* does when nobody said.
    """
    suite = TestSuite.model_validate(without(valid_suite_data(), "qa", 0, "behavior_support"))

    assert suite.qa[0].behavior_support is None


# --- invalid enum / literal values --------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("qa", 0, "category"), "smoke"),
        # "Positive" and "business rule" used to be here. The specification
        # writes its category labels capitalised and spaced, so those
        # spellings now normalise onto the members that mean them - see
        # `test_the_specification_category_labels_are_accepted`. A label that
        # names no category is still refused.
        (("qa", 0, "category"), "Nonexistent Category"),
        (("qa", 0, "priority"), "urgent"),
        # "P1" used to be here. The canonical structure spells the four levels
        # `P0`-`P3`, so they are now accepted and mapped - see
        # `test_the_canonical_priority_codes_map_onto_the_stored_levels`. A
        # code outside that range is still refused.
        (("qa", 0, "priority"), "P9"),
        (("qa", 0, "priority"), 1),
        (("qa", 1, "source_refs", 0, "confidence"), "likely"),
        (("developer", 0, "source_refs", 0, "confidence"), None),
    ],
)
def test_invalid_enum_value_rejected(path: tuple[str | int, ...], value: object) -> None:
    with pytest.raises(ValidationError) as exc:
        TestSuite.model_validate(replaced(valid_suite_data(), *path, value=value))
    assert [(tuple(e["loc"]), e["type"]) for e in exc.value.errors()] == [(path, "enum")]


@pytest.mark.parametrize(
    ("code", "stored"),
    [("P0", "critical"), ("P1", "high"), ("P2", "medium"), ("P3", "low")],
)
def test_the_canonical_priority_codes_map_onto_the_stored_levels(code: str, stored: str) -> None:
    """One scale, two spellings, and the stored one does not change.

    The canonical structure names priorities `P0`-`P3`; every artifact this
    project has ever written uses `critical`/`high`/`medium`/`low`. They are
    the same four levels, so a code validates onto the matching member and
    serialises in the stored spelling - no second field, and no rewriting of
    history. `Priority.code` goes the other way for a caller that wants the
    canonical spelling.
    """
    from app.schemas.enums import Priority

    suite = TestSuite.model_validate(replaced(valid_suite_data(), "qa", 0, "priority", value=code))

    assert suite.qa[0].priority is Priority(stored)
    assert suite.qa[0].model_dump(mode="json")["priority"] == stored
    assert suite.qa[0].priority.code == code
    # Case-insensitively, because a generated case may write either.
    assert Priority(code.lower()) is Priority(stored)


@pytest.mark.parametrize("version", [2, "1"])
def test_unknown_schema_version_rejected(version: object) -> None:
    with pytest.raises(ValidationError) as exc:
        TestSuite.model_validate(replaced(valid_suite_data(), "schema_version", value=version))
    assert _locs(exc) == [("schema_version",)]


# --- malformed nested structures ---------------------------------------------


@pytest.mark.parametrize(
    ("path", "value"),
    [
        (("qa",), valid_suite_data()["qa"][0]),
        (("developer",), None),
        (("qa", 0, "steps"), ["Enter email", "Click Sign in"]),
        (("qa", 0, "steps"), "Enter email then click Sign in"),
        (("qa", 0, "steps"), []),
        (("qa", 0, "steps", 0, "test_data"), {"email": "user@example.com"}),
        (("qa", 0, "preconditions"), "A registered user exists"),
        (("qa", 0, "preconditions"), [""]),
        (("qa", 0, "expected_result"), ["The dashboard is displayed"]),
        (("qa", 0, "source_refs"), "seg-002"),
        (("developer", 0, "assertions"), []),
        (("developer", 0, "assertions"), "returns false"),
        (("developer", 0, "mocks_needed"), [{"name": "fetch"}]),
        (("developer", 0, "screen_id"), "login page"),
        (("qa", 0, "steps", 0, "expected"), "extra key"),
    ],
)
def test_malformed_nested_structure_rejected(path: tuple[str | int, ...], value: object) -> None:
    with pytest.raises(ValidationError) as exc:
        TestSuite.model_validate(replaced(valid_suite_data(), *path, value=value))
    assert any(loc[: len(path)] == path for loc in _locs(exc)), _locs(exc)


@pytest.mark.parametrize("data", [{}, {"qa": [], "developer": []}])
def test_empty_suite_rejected(data: dict[str, list[object]]) -> None:
    with pytest.raises(ValidationError, match="at least one QA or developer test case"):
        TestSuite.model_validate(data)


def test_duplicate_test_id_across_qa_and_developer_rejected() -> None:
    data = replaced(valid_suite_data(), "developer", 0, "test_id", value="QA-001")
    with pytest.raises(ValidationError, match=re.escape("duplicate test_id(s): ['QA-001']")):
        TestSuite.model_validate(data)


# --- traceability & flow linkage ----------------------------------------------


def test_source_refs_are_collected_across_qa_and_developer() -> None:
    suite = TestSuite.model_validate(valid_suite_data())
    assert suite.referenced_segment_ids() == {"seg-002", "seg-003", "seg-004"}


def test_inferred_ref_survives_roundtrip_in_test_case() -> None:
    suite = TestSuite.model_validate(valid_suite_data())
    ref = TestSuite.model_validate_json(suite.model_dump_json()).qa[1].source_refs[0]
    assert ref.confidence is SourceConfidence.INFERRED
    assert ref.inference_reason == "Error text taken from the field spec"


def test_explicit_ref_with_reason_rejected_in_test_case() -> None:
    path = ("developer", 0, "source_refs", 0)
    with pytest.raises(ValidationError) as exc:
        TestSuite.model_validate(
            replaced(valid_suite_data(), *path, "inference_reason", value="guess")
        )
    [error] = exc.value.errors()
    assert tuple(error["loc"]) == path


def test_screen_references_resolve_against_flow() -> None:
    flow = Flow.model_validate(valid_flow_data())
    suite = TestSuite.model_validate(valid_suite_data())
    assert suite.referenced_screen_ids() == {"login"}
    assert suite.unknown_screen_ids(flow) == set()

    broken = TestSuite.model_validate(
        replaced(valid_suite_data(), "qa", 1, "screen_id", value="profile")
    )
    assert broken.unknown_screen_ids(flow) == {"profile"}


def test_test_cases_cite_segments_the_flow_also_cites() -> None:
    flow = Flow.model_validate(valid_flow_data())
    suite = TestSuite.model_validate(valid_suite_data())
    assert suite.referenced_segment_ids() <= flow.referenced_segment_ids()
