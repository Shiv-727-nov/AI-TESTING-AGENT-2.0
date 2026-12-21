"""Traceability validation for a generated test suite (M5, step 1).

What is actually being asserted here is a division of labour: `app.testgen.
traceability` owns the *traversal* of a `TestSuite` and nothing else, and the
rules it is judged by are `app.artifacts.traceability`'s, already covered by
`tests/test_artifacts_traceability.py`. So these tests concentrate on the
walker — paths, kinds, identities, what counts as a claim — and then check that
each rule reaches a suite, rather than re-testing the rules themselves.

No database, no provider, no key. One test checks that in a clean interpreter.
"""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from app.artifacts.traceability import Origin, ProblemKind, TracedClaim
from app.core.errors import TraceabilityError
from app.schemas.testing import TestSuite
from app.testgen.traceability import (
    VIOLATION_MESSAGE,
    ClaimKind,
    check_traceability,
    validate_traceability,
    walk_claims,
)
from tests.factories import explicit, inferred, replaced, valid_suite_data

PROJECT_ROOT = Path(__file__).resolve().parent.parent

#: The segment IDs `valid_suite_data` cites. Canonical form is required by the
#: `malformed_segment_id` rule, and the factory's `seg-002` style is not
#: canonical, so the suites here are re-pointed at real-looking IDs.
ALLOWED = frozenset({"seg_abc123_0001", "seg_abc123_0002", "seg_abc123_0003", "seg_abc123_0004"})


def suite_data() -> dict[str, object]:
    """`valid_suite_data`, re-pointed at canonical segment IDs."""
    data = valid_suite_data()
    data["qa"][0]["source_refs"] = [explicit("seg_abc123_0002"), explicit("seg_abc123_0004")]
    data["qa"][1]["source_refs"] = [
        inferred("seg_abc123_0003", "Error text taken from the field spec")
    ]
    data["developer"][0]["source_refs"] = [explicit("seg_abc123_0002")]
    return data


@pytest.fixture
def suite() -> TestSuite:
    return TestSuite.model_validate(suite_data())


# --- the walker -------------------------------------------------------------------


def test_every_case_is_a_claim(suite: TestSuite) -> None:
    claims = list(walk_claims(suite))
    assert len(claims) == len(suite.qa) + len(suite.developer) == 3


def test_claims_come_out_in_artifact_field_order(suite: TestSuite) -> None:
    """QA first, then developer, each in list order — so problems read stably."""
    assert [claim.path for claim in walk_claims(suite)] == [
        "qa[0]",
        "qa[1]",
        "developer[0]",
    ]


def test_paths_address_the_stored_json(suite: TestSuite) -> None:
    """Each claim path indexes the dumped artifact a reviewer would read."""
    dumped = suite.model_dump(mode="json")
    for claim in walk_claims(suite):
        field, index = claim.path.rstrip("]").split("[")
        assert dumped[field][int(index)]["source_refs"], claim.path


def test_claim_kinds_are_the_two_suite_kinds(suite: TestSuite) -> None:
    kinds = [claim.kind for claim in walk_claims(suite)]
    assert kinds == [
        ClaimKind.QA_TEST_CASE,
        ClaimKind.QA_TEST_CASE,
        ClaimKind.UNIT_TEST_CASE,
    ]


def test_claim_kind_has_exactly_two_members() -> None:
    """A `QATestStep` carries no refs, and a suite has no root refs, so two."""
    assert [kind.value for kind in ClaimKind] == ["qa_test_case", "unit_test_case"]


def test_every_claim_requires_refs(suite: TestSuite) -> None:
    """Unlike a `Flow`, a `TestSuite` has no optional root claim."""
    assert all(claim.requires_refs for claim in walk_claims(suite))


def test_identity_is_the_kind_and_the_test_id(suite: TestSuite) -> None:
    assert [claim.identity for claim in walk_claims(suite)] == [
        ("qa_test_case", "QA-001"),
        ("qa_test_case", "QA-002"),
        ("unit_test_case", "UT-001"),
    ]


def test_identity_survives_reordering() -> None:
    """Identity is what a review check matches on, so it must not track position."""
    data = suite_data()
    data["qa"] = list(reversed(data["qa"]))
    reordered = TestSuite.model_validate(data)

    original = {c.identity for c in walk_claims(TestSuite.model_validate(suite_data()))}
    assert {c.identity for c in walk_claims(reordered)} == original
    # ... while the paths did move, which is precisely why identity exists.
    assert [c.path for c in walk_claims(reordered)] == ["qa[0]", "qa[1]", "developer[0]"]


def test_ref_path_addresses_an_individual_reference(suite: TestSuite) -> None:
    first = next(iter(walk_claims(suite)))
    assert first.ref_path(0) == "qa[0].source_refs[0]"
    assert first.ref_path(1) == "qa[0].source_refs[1]"


def test_source_refs_are_carried_verbatim(suite: TestSuite) -> None:
    claims = {claim.path: claim for claim in walk_claims(suite)}
    assert [ref.segment_id for ref in claims["qa[0]"].source_refs] == [
        "seg_abc123_0002",
        "seg_abc123_0004",
    ]
    assert claims["qa[1]"].source_refs[0].inference_reason is not None


def test_a_qa_only_suite_yields_only_qa_claims() -> None:
    data = suite_data()
    del data["developer"]
    claims = list(walk_claims(TestSuite.model_validate(data)))
    assert [claim.kind for claim in claims] == [ClaimKind.QA_TEST_CASE] * 2


def test_a_developer_only_suite_yields_only_unit_claims() -> None:
    data = suite_data()
    del data["qa"]
    claims = list(walk_claims(TestSuite.model_validate(data)))
    assert [claim.kind for claim in claims] == [ClaimKind.UNIT_TEST_CASE]
    assert [claim.path for claim in claims] == ["developer[0]"]


def test_the_walker_is_a_generator_consumed_once(suite: TestSuite) -> None:
    """`check_claims` consumes it exactly once, so a generator is the contract."""
    walked = walk_claims(suite)
    assert len(list(walked)) == 3
    assert list(walked) == []


def test_every_claim_is_a_traced_claim(suite: TestSuite) -> None:
    """The core's type, not a suite-specific one: that is what makes it reusable."""
    assert all(isinstance(claim, TracedClaim) for claim in walk_claims(suite))


# --- the rules, reaching a suite --------------------------------------------------


def test_a_clean_suite_passes(suite: TestSuite) -> None:
    report = check_traceability(suite, ALLOWED)
    assert report.ok
    assert report.problems == ()


def test_a_clean_suite_reports_its_coverage(suite: TestSuite) -> None:
    coverage = check_traceability(suite, ALLOWED).coverage
    assert coverage.claim_count == 3
    assert coverage.claims_with_refs == 3
    assert coverage.claim_coverage == 1.0
    assert coverage.allowed_segment_count == 4
    # seg_abc123_0001 is never cited, so three of four.
    assert coverage.cited_segment_count == 3
    assert coverage.segment_coverage == 0.75


def test_explicit_and_inferred_refs_are_counted(suite: TestSuite) -> None:
    report = check_traceability(suite, ALLOWED)
    assert report.explicit_count == 3
    assert report.inferred_count == 1


def test_cited_segment_ids_are_sorted_and_deduplicated(suite: TestSuite) -> None:
    report = check_traceability(suite, ALLOWED)
    assert report.cited_segment_ids == (
        "seg_abc123_0002",
        "seg_abc123_0003",
        "seg_abc123_0004",
    )


def test_a_case_with_no_refs_is_rejected_for_an_ai_suite() -> None:
    data = replaced(suite_data(), "qa", 0, "source_refs", value=[])
    report = check_traceability(TestSuite.model_validate(data), ALLOWED)

    assert not report.ok
    assert [(p.path, p.kind) for p in report.problems] == [("qa[0]", ProblemKind.MISSING_REFS)]
    assert report.problems[0].claim_kind is ClaimKind.QA_TEST_CASE
    assert report.problems[0].detail == "qa_test_case carries no source_refs"


def test_a_developer_case_with_no_refs_names_its_own_kind() -> None:
    data = replaced(suite_data(), "developer", 0, "source_refs", value=[])
    report = check_traceability(TestSuite.model_validate(data), ALLOWED)

    assert [(p.path, p.claim_kind) for p in report.problems] == [
        ("developer[0]", ClaimKind.UNIT_TEST_CASE)
    ]
    assert report.problems[0].detail == "unit_test_case carries no source_refs"


def test_a_human_edited_suite_may_carry_an_unsourced_case() -> None:
    """A reviewer may legitimately add a test the source does not state."""
    data = replaced(suite_data(), "qa", 0, "source_refs", value=[])
    report = check_traceability(TestSuite.model_validate(data), ALLOWED, origin=Origin.HUMAN_EDITED)
    assert report.ok


def test_an_unknown_segment_is_rejected() -> None:
    data = replaced(suite_data(), "qa", 0, "source_refs", value=[explicit("seg_abc123_9999")])
    report = check_traceability(TestSuite.model_validate(data), ALLOWED)

    assert [(p.path, p.kind, p.segment_id) for p in report.problems] == [
        ("qa[0].source_refs[0]", ProblemKind.UNKNOWN_SEGMENT, "seg_abc123_9999")
    ]


def test_an_unknown_segment_is_rejected_for_a_human_edit_too() -> None:
    """A citation that points nowhere is broken data whoever wrote it."""
    data = replaced(suite_data(), "qa", 0, "source_refs", value=[explicit("seg_abc123_9999")])
    report = check_traceability(TestSuite.model_validate(data), ALLOWED, origin=Origin.HUMAN_EDITED)
    assert [p.kind for p in report.problems] == [ProblemKind.UNKNOWN_SEGMENT]


def test_a_malformed_segment_id_is_rejected() -> None:
    data = replaced(suite_data(), "developer", 0, "source_refs", value=[explicit("nope")])
    report = check_traceability(TestSuite.model_validate(data), ALLOWED)

    assert [(p.path, p.kind) for p in report.problems] == [
        ("developer[0].source_refs[0]", ProblemKind.MALFORMED_SEGMENT_ID)
    ]


def test_an_inferred_ref_without_a_reason_is_rejected() -> None:
    """Built by hand: the contract forbids constructing one through the schema."""
    data = suite_data()
    data["qa"][0]["source_refs"] = [{"segment_id": "seg_abc123_0002", "confidence": "inferred"}]
    report = check_traceability(TestSuite.model_validate(data), ALLOWED)

    assert ProblemKind.MISSING_INFERENCE_REASON in {p.kind for p in report.problems}


def test_every_problem_is_collected_in_one_pass() -> None:
    """A repair round must be able to fix everything at once."""
    data = suite_data()
    data["qa"][0]["source_refs"] = []
    data["qa"][1]["source_refs"] = [explicit("seg_abc123_9999")]
    data["developer"][0]["source_refs"] = [explicit("not-canonical")]

    report = check_traceability(TestSuite.model_validate(data), ALLOWED)
    assert [p.kind for p in report.problems] == [
        ProblemKind.MISSING_REFS,
        ProblemKind.UNKNOWN_SEGMENT,
        ProblemKind.MALFORMED_SEGMENT_ID,
    ]


def test_check_never_raises_for_a_contract_violation() -> None:
    data = replaced(suite_data(), "qa", 0, "source_refs", value=[])
    report = check_traceability(TestSuite.model_validate(data), ALLOWED)
    assert not report.ok  # returned, not raised


# --- the raising entry point ------------------------------------------------------


def test_validate_returns_the_report_when_clean(suite: TestSuite) -> None:
    assert validate_traceability(suite, ALLOWED).ok


def test_validate_raises_with_the_suite_specific_message() -> None:
    data = replaced(suite_data(), "qa", 0, "source_refs", value=[])
    with pytest.raises(TraceabilityError) as exc:
        validate_traceability(TestSuite.model_validate(data), ALLOWED)

    assert exc.value.message == VIOLATION_MESSAGE
    assert "test suite" in VIOLATION_MESSAGE


def test_the_raised_details_locate_the_problem_and_carry_no_source_text() -> None:
    data = replaced(suite_data(), "qa", 0, "source_refs", value=[])
    with pytest.raises(TraceabilityError) as exc:
        validate_traceability(TestSuite.model_validate(data), ALLOWED)

    details = exc.value.to_dict()["details"]
    assert details["problem_count"] == 1
    assert details["problem_kinds"] == {"missing_refs": 1}
    assert details["problems"][0]["path"] == "qa[0]"
    assert details["problems"][0]["claim_kind"] == "qa_test_case"

    # These details are written to `processing_runs.error_details`, so no
    # case title, step or expected result may appear anywhere in them.
    blob = json.dumps(exc.value.to_dict())
    for secret in ("Valid credentials", "The dashboard is displayed", "CorrectHorse1"):
        assert secret not in blob


def test_validate_passes_the_origin_through() -> None:
    data = replaced(suite_data(), "qa", 0, "source_refs", value=[])
    # Would raise as an AI suite; a human edit is allowed to be unsourced.
    assert validate_traceability(
        TestSuite.model_validate(data), ALLOWED, origin=Origin.HUMAN_EDITED
    ).ok


def test_origin_is_accepted_as_a_plain_string(suite: TestSuite) -> None:
    assert check_traceability(suite, ALLOWED, origin="human_edited").origin is (Origin.HUMAN_EDITED)


def test_an_empty_allowed_set_rejects_every_citation(suite: TestSuite) -> None:
    report = check_traceability(suite, frozenset())
    assert {p.kind for p in report.problems} == {ProblemKind.UNKNOWN_SEGMENT}
    assert report.coverage.segment_coverage == 0.0


# --- what this module deliberately does not do ------------------------------------


def test_screen_references_are_not_this_modules_job(suite: TestSuite) -> None:
    """A suite citing an unknown *screen* is still traceable.

    Screen references need a second artifact to judge, and
    `TestSuite.unknown_screen_ids` already answers it. The generation service
    owns that gate; conflating the two here would make this module need a
    `Flow`.
    """
    data = replaced(suite_data(), "qa", 0, "screen_id", value="no-such-screen")
    assert check_traceability(TestSuite.model_validate(data), ALLOWED).ok


# --- layering ---------------------------------------------------------------------


def test_traceability_module_imports_no_database_or_vendor_sdk() -> None:
    """Checked in a clean interpreter: this session already imports SQLAlchemy."""
    code = (
        "import sys; import app.testgen.traceability; "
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


def test_the_flow_claim_kinds_are_untouched() -> None:
    """M3's taxonomy is a separate closed set, and M5 does not extend it."""
    from app.flow.traceability import ClaimKind as FlowClaimKind

    assert [kind.value for kind in FlowClaimKind] == [
        "flow",
        "screen",
        "element",
        "validation",
        "action",
        "rule",
        "navigation_edge",
    ]
    assert not {kind.value for kind in ClaimKind} & {kind.value for kind in FlowClaimKind}
