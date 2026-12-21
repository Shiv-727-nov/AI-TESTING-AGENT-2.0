"""Review validation tests (M4, step 2).

Pure tests: no database, no provider, no network — review validation is
deterministic and the LLM is never consulted.

The rule under test is non-regression: an item present in both the parent
version and the edit may not lose the source refs it already had. Everything
else about a citation is M3's, and is exercised here only to prove it still
applies to an edited artifact.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from app.core.errors import TraceabilityError
from app.flow.review import ROOT_REFS_PATH, check_edit, dropped_ref_problems, validate_edit
from app.flow.schemas import TraceabilityReport as WireReport
from app.flow.traceability import ClaimKind, Origin, ProblemKind, check_traceability
from app.schemas.flow import Flow
from tests.factories import replaced
from tests.flow_fixtures import (
    ALLOWED_SEGMENT_IDS,
    CLAIM_COUNT,
    canonical_flow,
    canonical_flow_data,
    edit_adding_ref,
    edit_adding_unsourced_element,
    edit_adding_unsourced_screen,
    edit_dropping_inherited_ref,
    edit_reducing_inherited_refs,
    edit_removing_a_rule,
    edit_renaming_a_screen,
    explicit_ref,
    flow_malformed_ref,
    flow_unknown_ref,
    inferred_ref,
    malformed_ref,
    parent_with_two_refs,
    segment_id,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def build(data: dict[str, Any]) -> Flow:
    return Flow.model_validate(data)


def edited_with(*path: str | int, value: Any) -> Flow:
    """`canonical_flow()` with the item at `path` replaced."""
    return build(replaced(canonical_flow_data(), *path, value=value))


def with_refs(*path: str | int, refs: list[dict[str, Any]]) -> Flow:
    return edited_with(*path, "source_refs", value=refs)


def kinds(report: Any) -> list[str]:
    return [problem.kind.value for problem in report.problems]


def paths(report: Any) -> list[str]:
    return [problem.path for problem in report.problems]


def segments(report: Any) -> list[str | None]:
    return [problem.segment_id for problem in report.problems]


# --- edits that must pass ---------------------------------------------------------


def test_an_unchanged_flow_passes() -> None:
    report = check_edit(canonical_flow(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is True
    assert report.problems == ()
    assert report.origin is Origin.HUMAN_EDITED


def test_renaming_a_screen_passes() -> None:
    """A correction that touches no refs is not a traceability event."""
    report = check_edit(edit_renaming_a_screen(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is True


def test_adding_a_ref_passes() -> None:
    report = check_edit(edit_adding_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is True


@pytest.mark.parametrize("builder", [edit_adding_unsourced_screen, edit_adding_unsourced_element])
def test_a_brand_new_item_may_carry_no_refs(builder: Any) -> None:
    """Human-authored claims are exempt from `missing_refs`, and a new item
    has no parent to regress from."""
    report = check_edit(builder(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is True


def test_deleting_an_item_takes_its_refs_with_it() -> None:
    """Deletion is a legitimate correction, not a dropped reference."""
    report = check_edit(edit_removing_a_rule(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is True
    assert segment_id(7) not in report.cited_segment_ids


def test_deleting_an_element_is_not_a_drop() -> None:
    remaining = canonical_flow_data()["screens"][0]["elements"][1:]
    report = check_edit(
        edited_with("screens", 0, "elements", value=remaining),
        ALLOWED_SEGMENT_IDS,
        parent=canonical_flow(),
    )
    assert report.ok is True


def test_changing_confidence_keeps_the_citation() -> None:
    """explicit -> inferred is a different claim *about* the same segment, and
    the segment is still cited."""
    edit = with_refs("screens", 0, "elements", 0, refs=[inferred_ref(1, "Restated in review")])
    report = check_edit(edit, ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is True
    assert report.inferred_count == 3


def test_a_human_inference_still_needs_no_reason() -> None:
    """The M3 origin semantics are preserved: `missing_inference_reason` is an
    AI-only rule, and review does not quietly reintroduce it."""
    edit = with_refs("screens", 0, "elements", 0, refs=[inferred_ref(1, None)])
    report = check_edit(edit, ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is True
    assert ProblemKind.MISSING_INFERENCE_REASON.value not in kinds(report)


def test_an_edit_may_drop_an_unknown_citation() -> None:
    """A ref the parent should never have carried is not protected."""
    report = check_edit(canonical_flow(), ALLOWED_SEGMENT_IDS, parent=flow_unknown_ref())
    assert report.ok is True


def test_an_edit_may_drop_a_malformed_citation() -> None:
    report = check_edit(canonical_flow(), ALLOWED_SEGMENT_IDS, parent=flow_malformed_ref())
    assert report.ok is True


def test_rewriting_a_validation_reads_as_a_new_claim() -> None:
    """`Validation` has no ID, so its description identifies it: rewriting the
    text replaces the claim rather than editing it."""
    data = replaced(
        canonical_flow_data(),
        "screens",
        0,
        "elements",
        0,
        "validations",
        0,
        "description",
        value="Must look like an email address",
    )
    data = replaced(data, "screens", 0, "elements", 0, "validations", 0, "source_refs", value=[])
    assert check_edit(build(data), ALLOWED_SEGMENT_IDS, parent=canonical_flow()).ok is True


# --- edits that must be rejected ----------------------------------------------------


def test_a_surviving_item_may_not_lose_its_refs() -> None:
    report = check_edit(edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is False
    assert kinds(report) == [ProblemKind.DROPPED_REFS]
    assert paths(report) == ["screens[0].elements[0]"]
    assert segments(report) == [segment_id(1)]
    assert report.problems[0].claim_kind is ClaimKind.ELEMENT


def test_a_partial_reduction_is_still_a_drop() -> None:
    """Two refs down to one: the claim is still sourced, but one citation went
    missing, which is exactly what must not happen silently."""
    report = check_edit(
        edit_reducing_inherited_refs(), ALLOWED_SEGMENT_IDS, parent=parent_with_two_refs()
    )
    assert kinds(report) == [ProblemKind.DROPPED_REFS]
    assert segments(report) == [segment_id(2)]


@pytest.mark.parametrize(
    ("path", "expected_path", "claim_kind", "lost"),
    [
        (("screens", 0), "screens[0]", ClaimKind.SCREEN, 0),
        (("screens", 0, "elements", 0), "screens[0].elements[0]", ClaimKind.ELEMENT, 1),
        (
            ("screens", 0, "elements", 0, "validations", 0),
            "screens[0].elements[0].validations[0]",
            ClaimKind.VALIDATION,
            1,
        ),
        (("screens", 0, "actions", 0), "screens[0].actions[0]", ClaimKind.ACTION, 4),
        (("screens", 0, "rules", 0), "screens[0].rules[0]", ClaimKind.RULE, 5),
        (("navigation", 0), "navigation[0]", ClaimKind.NAVIGATION_EDGE, 4),
        (("rules", 0), "rules[0]", ClaimKind.RULE, 7),
    ],
)
def test_every_claim_kind_is_protected(
    path: tuple[str | int, ...], expected_path: str, claim_kind: ClaimKind, lost: int
) -> None:
    report = check_edit(
        edit_dropping_inherited_ref(*path), ALLOWED_SEGMENT_IDS, parent=canonical_flow()
    )
    assert kinds(report) == [ProblemKind.DROPPED_REFS]
    assert paths(report) == [expected_path]
    assert segments(report) == [segment_id(lost)]
    assert report.problems[0].claim_kind is claim_kind


def test_a_dropped_flow_level_ref_is_reported_at_the_refs_path() -> None:
    """The flow root's claim path is empty; a problem must still name a place."""
    parent = with_refs(refs=[explicit_ref(0)])
    report = check_edit(canonical_flow(), ALLOWED_SEGMENT_IDS, parent=parent)
    assert kinds(report) == [ProblemKind.DROPPED_REFS]
    assert paths(report) == [ROOT_REFS_PATH]
    assert report.problems[0].claim_kind is ClaimKind.FLOW


def test_a_drop_is_reported_as_dropped_not_missing() -> None:
    """`missing_refs` is exempt for a human edit, so the drop must be reported
    under its own kind or it is not reported at all."""
    report = check_edit(edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert ProblemKind.MISSING_REFS.value not in kinds(report)
    assert (
        check_traceability(
            edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, origin=Origin.HUMAN_EDITED
        ).ok
        is True
    ), "traceability alone cannot catch this — that is why review exists"


def test_items_are_matched_by_identity_not_position() -> None:
    """A screen inserted above the edited one shifts every path below it; only
    the item that actually lost a ref may be reported."""
    data = canonical_flow_data()
    data = replaced(
        data,
        "screens",
        value=[
            {"screen_id": "intro", "name": "Intro", "source_refs": [explicit_ref(0)]},
            *data["screens"],
        ],
    )
    data = replaced(data, "screens", 1, "elements", 0, "source_refs", value=[])
    report = check_edit(build(data), ALLOWED_SEGMENT_IDS, parent=canonical_flow())

    assert kinds(report) == [ProblemKind.DROPPED_REFS]
    assert paths(report) == ["screens[1].elements[0]"]


# --- the M3 rules still apply to an edit ----------------------------------------------


def test_an_unknown_segment_in_an_edit_is_still_rejected() -> None:
    edit = with_refs("screens", 0, "elements", 1, refs=[explicit_ref(2), explicit_ref(99)])
    report = check_edit(edit, ALLOWED_SEGMENT_IDS, parent=canonical_flow())

    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]
    assert paths(report) == ["screens[0].elements[1].source_refs[1]"]


def test_a_malformed_segment_id_in_an_edit_is_still_rejected() -> None:
    edit = with_refs("screens", 0, "elements", 1, refs=[explicit_ref(2), malformed_ref()])
    report = check_edit(edit, ALLOWED_SEGMENT_IDS, parent=canonical_flow())

    assert kinds(report) == [ProblemKind.MALFORMED_SEGMENT_ID]
    assert report.problems[0].segment_id == "seg_bad"


def test_without_a_parent_review_is_exactly_the_traceability_check() -> None:
    """The non-regression rule needs something to regress from; without a
    parent, review adds nothing and invents nothing."""
    edit = edit_dropping_inherited_ref()
    assert check_edit(edit, ALLOWED_SEGMENT_IDS) == check_traceability(
        edit, ALLOWED_SEGMENT_IDS, origin=Origin.HUMAN_EDITED
    )


def test_coverage_describes_the_edited_flow() -> None:
    report = check_edit(canonical_flow(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.coverage.claim_count == CLAIM_COUNT
    assert report.coverage.claim_coverage == 1.0
    assert report.coverage.segment_coverage == 1.0


# --- every problem is collected, in order ----------------------------------------------


def test_all_problems_are_reported_together_in_document_order() -> None:
    data = canonical_flow_data()
    data = replaced(data, "screens", 0, "source_refs", value=[])
    data = replaced(
        data, "screens", 0, "elements", 1, "source_refs", value=[explicit_ref(2), explicit_ref(99)]
    )
    data = replaced(data, "rules", 0, "source_refs", value=[])
    report = check_edit(build(data), ALLOWED_SEGMENT_IDS, parent=canonical_flow())

    assert report.ok is False
    assert paths(report) == [
        "screens[0]",
        "screens[0].elements[1].source_refs[1]",
        "rules[0]",
    ]
    assert kinds(report) == [
        ProblemKind.DROPPED_REFS,
        ProblemKind.UNKNOWN_SEGMENT,
        ProblemKind.DROPPED_REFS,
    ]
    assert report.problem_kinds() == {"dropped_refs": 2, "unknown_segment": 1}


def test_one_claim_can_raise_two_problems() -> None:
    """Replacing a good citation with an unknown one both loses a ref and
    adds a broken one."""
    edit = with_refs("screens", 0, "elements", 0, refs=[explicit_ref(99)])
    report = check_edit(edit, ALLOWED_SEGMENT_IDS, parent=canonical_flow())

    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT, ProblemKind.DROPPED_REFS]
    assert segments(report) == [segment_id(99), segment_id(1)]


def test_every_claim_can_drop_at_once() -> None:
    data = canonical_flow_data()
    for path in (
        ("screens", 0),
        ("screens", 0, "elements", 0),
        ("screens", 0, "elements", 0, "validations", 0),
        ("screens", 0, "elements", 1),
        ("screens", 0, "elements", 1, "validations", 0),
        ("screens", 0, "elements", 2),
        ("screens", 0, "actions", 0),
        ("screens", 0, "rules", 0),
        ("screens", 1),
        ("navigation", 0),
        ("rules", 0),
    ):
        data = replaced(data, *path, "source_refs", value=[])

    report = check_edit(build(data), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert len(report.problems) == CLAIM_COUNT
    assert set(kinds(report)) == {ProblemKind.DROPPED_REFS}


def test_the_report_is_deterministic() -> None:
    first = check_edit(edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    second = check_edit(edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert first == second


def test_dropped_ref_problems_are_empty_for_an_untouched_flow() -> None:
    assert dropped_ref_problems(canonical_flow(), canonical_flow(), ALLOWED_SEGMENT_IDS) == ()


# --- error behaviour ---------------------------------------------------------------------


def test_validate_edit_returns_the_report_for_a_good_edit() -> None:
    report = validate_edit(edit_adding_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    assert report.ok is True


def test_validate_edit_raises_on_a_dropped_ref() -> None:
    with pytest.raises(TraceabilityError) as exc:
        validate_edit(edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())

    assert exc.value.code == "traceability_error"
    assert exc.value.details["origin"] == "human_edited"
    assert exc.value.details["problem_kinds"] == {"dropped_refs": 1}


def test_error_details_are_json_serializable() -> None:
    with pytest.raises(TraceabilityError) as exc:
        validate_edit(edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())

    payload = exc.value.to_dict()
    assert json.loads(json.dumps(payload)) == payload, "must fit error_details JSONB"


def test_error_details_carry_no_source_text() -> None:
    with pytest.raises(TraceabilityError) as exc:
        validate_edit(edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())

    serialized = json.dumps(exc.value.to_dict())
    for source_text in ("Must be a valid email address", "Sign in", "Account locks"):
        assert source_text not in serialized


# --- the wire contract -------------------------------------------------------------------


def test_a_review_report_projects_onto_the_existing_wire_contract() -> None:
    report = check_edit(edit_dropping_inherited_ref(), ALLOWED_SEGMENT_IDS, parent=canonical_flow())
    projected = WireReport.from_report(report)

    assert projected.ok is False
    assert projected.origin is Origin.HUMAN_EDITED
    assert [p.kind.value for p in projected.problems] == ["dropped_refs"]
    assert projected.problems[0].segment_id == segment_id(1)
    assert json.loads(projected.model_dump_json())["problems"][0]["claim_kind"] == "element"


def test_a_dropped_flow_level_ref_survives_the_wire_contract() -> None:
    """`SourceRefProblem.path` is a non-empty string, so the root claim's empty
    path would be unserializable."""
    parent = with_refs(refs=[explicit_ref(0)])
    projected = WireReport.from_report(
        check_edit(canonical_flow(), ALLOWED_SEGMENT_IDS, parent=parent)
    )
    assert projected.problems[0].path == ROOT_REFS_PATH


# --- layering -----------------------------------------------------------------------------


def test_review_module_imports_no_database_or_vendor_sdk() -> None:
    """Checked in a clean interpreter: this session already imports SQLAlchemy."""
    code = (
        "import sys; import app.flow.review; "
        "print(sorted({m.split('.')[0] for m in sys.modules} & "
        "{'sqlalchemy', 'anthropic', 'fastapi', 'psycopg', 'alembic', 'starlette'}))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "[]"
