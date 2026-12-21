"""Traceability validation tests (M3, step 3).

Pure tests: no database, no provider, no network.

These use **canonical** segment IDs (`seg_<doc-short-id>_<ordinal>`), unlike
`tests/factories.py`, whose `seg-001` style IDs predate the canonical-ID rule
and would all be reported as malformed here.
"""

import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from app.core.errors import TraceabilityError
from app.flow.traceability import (
    ClaimKind,
    Origin,
    ProblemKind,
    SourceRefProblem,
    check_traceability,
    validate_traceability,
    walk_claims,
)
from app.schemas.flow import Flow
from app.schemas.source import SourceRef
from tests.factories import replaced, without

PROJECT_ROOT = Path(__file__).resolve().parent.parent

DOC = "7f3a91"
OTHER_DOC = "a2b8c4"


def sid(ordinal: int, doc_short_id: str = DOC) -> str:
    """A canonical segment ID, the way ingestion mints them."""
    return f"seg_{doc_short_id}_{ordinal:04d}"


def explicit(ordinal: int, doc_short_id: str = DOC) -> dict[str, Any]:
    return {"segment_id": sid(ordinal, doc_short_id), "confidence": "explicit"}


def inferred(
    ordinal: int, reason: str | None = "Implied by the surrounding section"
) -> dict[str, Any]:
    ref: dict[str, Any] = {"segment_id": sid(ordinal), "confidence": "inferred"}
    if reason is not None:
        ref["inference_reason"] = reason
    return ref


def flow_data() -> dict[str, Any]:
    """A fully-sourced flow using canonical IDs.

    11 claims require refs; 11 references are made, citing 8 distinct segments
    (`seg_7f3a91_0001` three times, `seg_7f3a91_0004` twice).
    """
    return {
        "name": "User login",
        "description": "Sign in and land on the dashboard",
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
                                "source_refs": [explicit(1)],
                            }
                        ],
                        "source_refs": [explicit(1)],
                    },
                    {
                        "element_id": "password",
                        "label": "Password",
                        "element_type": "password_input",
                        "required": True,
                        "validations": [
                            {
                                "description": "At least 8 characters",
                                "kind": "length",
                                "source_refs": [inferred(3)],
                            }
                        ],
                        "source_refs": [explicit(2)],
                    },
                    {
                        "element_id": "submit",
                        "label": "Sign in",
                        "element_type": "button",
                        "source_refs": [explicit(1)],
                    },
                ],
                "actions": [
                    {
                        "action_id": "submit-login",
                        "description": "Click Sign in",
                        "element_id": "submit",
                        "source_refs": [explicit(4)],
                    }
                ],
                "rules": [
                    {
                        "rule_id": "lockout",
                        "description": "Account locks after 5 failed attempts",
                        "source_refs": [inferred(5)],
                    }
                ],
                "source_refs": [explicit(0)],
            },
            {"screen_id": "dashboard", "name": "Dashboard", "source_refs": [explicit(6)]},
        ],
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "submit-login",
                "source_refs": [explicit(4)],
            }
        ],
        "rules": [
            {
                "rule_id": "https-only",
                "description": "All pages are served over HTTPS",
                "source_refs": [explicit(7)],
            }
        ],
        "source_refs": [],
    }


#: The segments the project actually owns.
ALLOWED = frozenset(sid(i) for i in range(8))

CLAIM_COUNT = 11
REF_COUNT = 11
DISTINCT_CITED = 8

#: Every claim path that must carry refs, for exhaustive per-location checks.
CLAIM_PATHS = [
    "screens[0]",
    "screens[0].elements[0]",
    "screens[0].elements[0].validations[0]",
    "screens[0].elements[1]",
    "screens[0].elements[1].validations[0]",
    "screens[0].elements[2]",
    "screens[0].actions[0]",
    "screens[0].rules[0]",
    "screens[1]",
    "navigation[0]",
    "rules[0]",
]


def build(data: dict[str, Any] | None = None) -> Flow:
    return Flow.model_validate(data if data is not None else flow_data())


def clear_refs(*path: str | int) -> Flow:
    """The valid flow with the refs at `path` emptied."""
    return build(replaced(flow_data(), *path, "source_refs", value=[]))


def with_ref(ref: dict[str, Any], *path: str | int) -> Flow:
    """The valid flow with the refs at `path` replaced by a single `ref`."""
    return build(replaced(flow_data(), *path, "source_refs", value=[ref]))


def kinds(report: Any) -> list[str]:
    return [problem.kind.value for problem in report.problems]


def paths(report: Any) -> list[str]:
    return [problem.path for problem in report.problems]


# --- the happy path -----------------------------------------------------------


def test_valid_flow_with_canonical_ids_passes() -> None:
    report = check_traceability(build(), ALLOWED)
    assert report.ok is True
    assert report.problems == ()
    assert report.origin is Origin.AI_GENERATED


def test_validate_returns_the_report_on_success() -> None:
    assert validate_traceability(build(), ALLOWED).ok is True


def test_cited_segment_ids_are_the_unique_valid_references() -> None:
    report = check_traceability(build(), ALLOWED)
    assert report.cited_segment_ids == tuple(sorted(ALLOWED))
    assert len(report.cited_segment_ids) == DISTINCT_CITED


def test_duplicate_references_do_not_inflate_the_unique_count() -> None:
    report = check_traceability(build(), ALLOWED)
    total_refs = report.explicit_count + report.inferred_count
    assert total_refs == REF_COUNT
    assert len(report.cited_segment_ids) == DISTINCT_CITED < total_refs


def test_explicit_and_inferred_counts_are_correct() -> None:
    report = check_traceability(build(), ALLOWED)
    assert report.inferred_count == 2
    assert report.explicit_count == 9


def test_coverage_statistics_are_correct() -> None:
    coverage = check_traceability(build(), ALLOWED).coverage
    assert coverage.claim_count == CLAIM_COUNT
    assert coverage.claims_with_refs == CLAIM_COUNT
    assert coverage.claim_coverage == 1.0
    assert coverage.allowed_segment_count == len(ALLOWED)
    assert coverage.cited_segment_count == DISTINCT_CITED
    assert coverage.segment_coverage == 1.0


def test_partial_segment_coverage_is_reported() -> None:
    """Citing 8 of 16 available segments is legal, and visible in the report."""
    allowed = ALLOWED | {sid(i) for i in range(100, 108)}
    coverage = check_traceability(build(), allowed).coverage
    assert coverage.allowed_segment_count == 16
    assert coverage.cited_segment_count == 8
    assert coverage.segment_coverage == 0.5


def test_report_is_deterministic() -> None:
    assert check_traceability(build(), ALLOWED) == check_traceability(build(), ALLOWED)


def test_flow_level_refs_are_optional() -> None:
    """The flow root is not a 'meaningful claim'; its own refs may be empty."""
    assert check_traceability(build(), ALLOWED).ok is True
    assert flow_data()["source_refs"] == []


def test_flow_level_refs_are_still_validated_when_present() -> None:
    report = check_traceability(
        build(replaced(flow_data(), "source_refs", value=[explicit(99)])), ALLOWED
    )
    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]
    assert paths(report) == ["source_refs[0]"]


# --- rule 1: missing refs -----------------------------------------------------


def test_claim_without_source_refs_is_rejected() -> None:
    report = check_traceability(clear_refs("screens", 0, "elements", 1), ALLOWED)
    assert kinds(report) == [ProblemKind.MISSING_REFS]
    assert paths(report) == ["screens[0].elements[1]"]
    assert report.problems[0].segment_id is None
    assert report.problems[0].claim_kind is ClaimKind.ELEMENT


@pytest.mark.parametrize(
    ("path", "expected_path", "claim_kind"),
    [
        (("screens", 0), "screens[0]", ClaimKind.SCREEN),
        (("screens", 0, "elements", 0), "screens[0].elements[0]", ClaimKind.ELEMENT),
        (
            ("screens", 0, "elements", 0, "validations", 0),
            "screens[0].elements[0].validations[0]",
            ClaimKind.VALIDATION,
        ),
        (("screens", 0, "actions", 0), "screens[0].actions[0]", ClaimKind.ACTION),
        (("screens", 0, "rules", 0), "screens[0].rules[0]", ClaimKind.RULE),
        (("navigation", 0), "navigation[0]", ClaimKind.NAVIGATION_EDGE),
        (("rules", 0), "rules[0]", ClaimKind.RULE),
    ],
)
def test_every_claim_kind_requires_refs(
    path: tuple[str | int, ...], expected_path: str, claim_kind: ClaimKind
) -> None:
    report = check_traceability(clear_refs(*path), ALLOWED)
    assert kinds(report) == [ProblemKind.MISSING_REFS]
    assert paths(report) == [expected_path]
    assert report.problems[0].claim_kind is claim_kind


def test_omitted_source_refs_key_is_treated_as_missing() -> None:
    data = without(flow_data(), "screens", 1, "source_refs")
    report = check_traceability(build(data), ALLOWED)
    assert kinds(report) == [ProblemKind.MISSING_REFS]
    assert paths(report) == ["screens[1]"]


# --- rule 2: malformed segment IDs --------------------------------------------


@pytest.mark.parametrize(
    "segment_id",
    [
        "seg_bad",  # no ordinal
        "the-login-section",  # prose, not an ID
        "SEG_7F3A91_0000",  # uppercase: doc-short-id must be lowercase hex
        "seg_7f3a91_4",  # non-canonical ordinal padding
        "seg_xyz123_0000",  # doc-short-id is not hex
        "seg_7f3a9_0000",  # doc-short-id too short
        "7f3a91_0000",  # missing prefix
    ],
)
def test_malformed_segment_id_is_rejected_as_malformed(segment_id: str) -> None:
    flow = with_ref(
        {"segment_id": segment_id, "confidence": "explicit"}, "screens", 0, "elements", 0
    )
    report = check_traceability(flow, ALLOWED)

    assert kinds(report) == [ProblemKind.MALFORMED_SEGMENT_ID], (
        f"{segment_id!r} must be malformed, not merely unknown"
    )
    assert report.problems[0].segment_id == segment_id
    assert paths(report) == ["screens[0].elements[0].source_refs[0]"]


def test_malformed_id_is_not_reported_as_unknown() -> None:
    flow = with_ref({"segment_id": "seg_bad", "confidence": "explicit"}, "screens", 0)
    assert ProblemKind.UNKNOWN_SEGMENT not in kinds(check_traceability(flow, ALLOWED))


def test_segment_id_with_spaces_is_malformed() -> None:
    """`"the login section"` cannot reach a validated Flow — the `Identifier`
    pattern rejects spaces first — so the validator is checked directly to
    prove it is defensive rather than relying on the schema."""
    claim = next(claim for claim in walk_claims(build()) if claim.path == "screens[0]")
    assert claim.source_refs  # sanity: the fixture screen is sourced

    ref = SourceRef.model_construct(
        segment_id="the login section", confidence="explicit", inference_reason=None
    )
    flow = build()
    object.__setattr__(flow.screens[0], "source_refs", [ref])
    report = check_traceability(flow, ALLOWED)

    assert ProblemKind.MALFORMED_SEGMENT_ID in kinds(report)
    assert report.problems[0].segment_id == "the login section"


# --- rule 3: unknown segment IDs ----------------------------------------------


def test_syntactically_valid_but_unknown_id_is_rejected() -> None:
    flow = with_ref(explicit(99), "screens", 0, "elements", 1)
    report = check_traceability(flow, ALLOWED)

    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]
    assert report.problems[0].segment_id == sid(99)
    assert paths(report) == ["screens[0].elements[1].source_refs[0]"]


def test_another_projects_segments_are_unknown() -> None:
    """Real, canonical IDs belonging to a different document are still rejected."""
    flow = with_ref(explicit(0, OTHER_DOC), "screens", 0, "actions", 0)
    report = check_traceability(flow, ALLOWED)

    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]
    assert report.problems[0].segment_id == sid(0, OTHER_DOC)


def test_unknown_ids_are_excluded_from_cited_segment_ids() -> None:
    flow = with_ref(explicit(99), "screens", 1)
    report = check_traceability(flow, ALLOWED)
    assert sid(99) not in report.cited_segment_ids


def test_empty_allowed_set_makes_every_reference_unknown() -> None:
    report = check_traceability(build(), frozenset())
    assert set(kinds(report)) == {ProblemKind.UNKNOWN_SEGMENT}
    assert len(report.problems) == REF_COUNT
    assert report.coverage.segment_coverage == 0.0


# --- rule 4: inference reasons -------------------------------------------------


def test_inferred_reference_with_a_reason_passes() -> None:
    flow = with_ref(inferred(2, "Derived from the password policy"), "screens", 0, "rules", 0)
    assert check_traceability(flow, ALLOWED).ok is True


def test_inferred_reference_without_a_reason_is_rejected_for_ai_output() -> None:
    flow = with_ref(inferred(2, None), "screens", 0, "rules", 0)
    report = check_traceability(flow, ALLOWED)

    assert kinds(report) == [ProblemKind.MISSING_INFERENCE_REASON]
    assert paths(report) == ["screens[0].rules[0].source_refs[0]"]
    assert report.problems[0].segment_id == sid(2)


def test_explicit_reference_needs_no_inference_reason() -> None:
    flow = with_ref(explicit(2), "screens", 0, "rules", 0)
    assert check_traceability(flow, ALLOWED).ok is True


def test_inferred_without_reason_still_counts_as_inferred() -> None:
    flow = with_ref(inferred(2, None), "screens", 0, "rules", 0)
    assert check_traceability(flow, ALLOWED).inferred_count == 2


# --- rule 6: human-edited origin ------------------------------------------------


def test_inferred_without_reason_is_allowed_for_human_origin() -> None:
    flow = with_ref(inferred(2, None), "screens", 0, "rules", 0)
    assert check_traceability(flow, ALLOWED, origin=Origin.HUMAN_EDITED).ok is True


def test_missing_refs_are_allowed_for_human_origin() -> None:
    assert (
        check_traceability(
            clear_refs("screens", 0, "elements", 1), ALLOWED, origin=Origin.HUMAN_EDITED
        ).ok
        is True
    )


def test_unknown_segment_is_still_rejected_for_human_origin() -> None:
    flow = with_ref(explicit(99), "screens", 0)
    report = check_traceability(flow, ALLOWED, origin=Origin.HUMAN_EDITED)
    assert kinds(report) == [ProblemKind.UNKNOWN_SEGMENT]


def test_malformed_segment_id_is_still_rejected_for_human_origin() -> None:
    flow = with_ref({"segment_id": "seg_bad", "confidence": "explicit"}, "screens", 0)
    report = check_traceability(flow, ALLOWED, origin=Origin.HUMAN_EDITED)
    assert kinds(report) == [ProblemKind.MALFORMED_SEGMENT_ID]


def test_origin_accepts_its_plain_string_value() -> None:
    assert check_traceability(build(), ALLOWED, origin="human_edited").origin is Origin.HUMAN_EDITED


def test_origin_mirrors_the_orm_artifact_origin() -> None:
    from app.models.enums import ArtifactOrigin

    assert [member.value for member in Origin] == [member.value for member in ArtifactOrigin]


# --- rule 7: every problem is collected ----------------------------------------


def test_all_problems_are_reported_together() -> None:
    data = flow_data()
    data = replaced(data, "screens", 0, "elements", 0, "source_refs", value=[])
    data = replaced(data, "screens", 0, "elements", 1, "source_refs", value=[explicit(99)])
    data = replaced(
        data,
        "screens",
        0,
        "actions",
        0,
        "source_refs",
        value=[{"segment_id": "seg_bad", "confidence": "explicit"}],
    )
    data = replaced(data, "rules", 0, "source_refs", value=[inferred(5, None)])
    report = check_traceability(build(data), ALLOWED)

    assert report.ok is False
    assert kinds(report) == [
        ProblemKind.MISSING_REFS,
        ProblemKind.UNKNOWN_SEGMENT,
        ProblemKind.MALFORMED_SEGMENT_ID,
        ProblemKind.MISSING_INFERENCE_REASON,
    ]
    assert report.problem_kinds() == {
        "malformed_segment_id": 1,
        "missing_inference_reason": 1,
        "missing_refs": 1,
        "unknown_segment": 1,
    }


def test_one_reference_can_raise_two_problems() -> None:
    """An unknown ID that is also an unsourced inference reports both."""
    flow = with_ref({"segment_id": sid(99), "confidence": "inferred"}, "screens", 0, "elements", 0)
    report = check_traceability(flow, ALLOWED)
    assert kinds(report) == [
        ProblemKind.UNKNOWN_SEGMENT,
        ProblemKind.MISSING_INFERENCE_REASON,
    ]


def test_problem_order_follows_the_flow_and_is_deterministic() -> None:
    data = replaced(flow_data(), "rules", 0, "source_refs", value=[])
    data = replaced(data, "screens", 0, "source_refs", value=[])
    report = check_traceability(build(data), ALLOWED)
    assert paths(report) == ["screens[0]", "rules[0]"]
    assert paths(check_traceability(build(data), ALLOWED)) == paths(report)


def test_every_claim_can_fail_at_once() -> None:
    data = flow_data()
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

    report = check_traceability(build(data), ALLOWED)
    assert len(report.problems) == CLAIM_COUNT
    assert paths(report) == CLAIM_PATHS
    assert report.coverage.claims_with_refs == 0
    assert report.coverage.claim_coverage == 0.0


# --- the walker ------------------------------------------------------------------


def test_walker_visits_every_claim_plus_the_flow_root() -> None:
    claims = list(walk_claims(build()))
    assert len(claims) == CLAIM_COUNT + 1
    assert claims[0].kind is ClaimKind.FLOW and claims[0].path == ""
    assert claims[0].requires_refs is False
    assert [claim.path for claim in claims[1:]] == CLAIM_PATHS


def test_walker_paths_are_unique() -> None:
    paths_seen = [claim.path for claim in walk_claims(build())]
    assert len(paths_seen) == len(set(paths_seen))


def test_walker_reports_reference_paths() -> None:
    claim = next(c for c in walk_claims(build()) if c.path == "screens[0].elements[0]")
    assert claim.ref_path(0) == "screens[0].elements[0].source_refs[0]"


def test_walker_root_reference_path_has_no_leading_dot() -> None:
    root = next(iter(walk_claims(build())))
    assert root.ref_path(0) == "source_refs[0]"


# --- error behaviour --------------------------------------------------------------


def test_validate_raises_traceability_error_on_failure() -> None:
    with pytest.raises(TraceabilityError) as exc:
        validate_traceability(clear_refs("screens", 0, "elements", 1), ALLOWED)

    assert exc.value.code == "traceability_error"
    assert exc.value.details["problem_count"] == 1
    assert exc.value.details["problem_kinds"] == {"missing_refs": 1}


def test_error_details_are_json_serializable() -> None:
    with pytest.raises(TraceabilityError) as exc:
        validate_traceability(clear_refs("screens", 0), ALLOWED)

    payload = exc.value.to_dict()
    assert json.loads(json.dumps(payload)) == payload, "must fit error_details JSONB"


def test_error_details_carry_no_source_text() -> None:
    """Details may name IDs and paths, never document content."""
    flow = with_ref(explicit(99), "screens", 0, "elements", 0)
    with pytest.raises(TraceabilityError) as exc:
        validate_traceability(flow, ALLOWED)

    serialized = json.dumps(exc.value.to_dict())
    for source_text in ("Must be a valid email address", "Sign in", "Account locks"):
        assert source_text not in serialized


def test_error_details_are_capped() -> None:
    data = flow_data()
    for path in (("screens", 0), ("screens", 1), ("rules", 0)):
        data = replaced(data, *path, "source_refs", value=[])

    report = check_traceability(build(data), ALLOWED)
    details = report.to_details(limit=2)
    assert details["problem_count"] == 3
    assert len(details["problems"]) == 2
    assert details["problems_truncated"] is True


def test_report_details_include_coverage() -> None:
    details = check_traceability(build(), ALLOWED).to_details()
    assert details["coverage"]["claim_count"] == CLAIM_COUNT
    assert details["explicit_count"] == 9
    assert details["problems"] == []


def test_problem_to_dict_is_flat_and_json_safe() -> None:
    problem = SourceRefProblem(
        path="screens[0]",
        kind=ProblemKind.MISSING_REFS,
        segment_id=None,
        detail="screen carries no source_refs",
        claim_kind=ClaimKind.SCREEN,
    )
    assert json.loads(json.dumps(problem.to_dict())) == {
        "path": "screens[0]",
        "kind": "missing_refs",
        "segment_id": None,
        "detail": "screen carries no source_refs",
        "claim_kind": "screen",
    }


# --- layering ---------------------------------------------------------------------


def test_traceability_module_imports_no_database_or_vendor_sdk() -> None:
    """Checked in a clean interpreter: this session already imports SQLAlchemy."""
    code = (
        "import sys; import app.flow.traceability; "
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
