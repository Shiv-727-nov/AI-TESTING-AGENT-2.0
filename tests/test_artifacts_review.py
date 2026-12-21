"""The artifact-generic dropped-ref rule (M6).

`app.artifacts.review.dropped_ref_problems` is the extraction of the one review
rule that needs two versions of an artifact to answer. M4 implemented it for
`Flow` in `app.flow.review`; M6 needed the same rule for `TestSuite` and took
the core out rather than writing it twice.

M6 deliberately left `app.flow.review` on its own copy — flow review had to
stay byte-identical through this milestone — so the two now have to agree. The
last test here is what keeps them honest: it runs both implementations over the
same flows and asserts the same verdict. When the flow module is migrated onto
the core, that test is what makes the migration safe to do.

Pure: no database, no provider, no HTTP.
"""

from enum import StrEnum

import pytest

from app.artifacts.review import dropped_ref_problems
from app.artifacts.traceability import ProblemKind, SourceRef, TracedClaim
from app.flow.review import dropped_ref_problems as flow_dropped_ref_problems
from app.flow.traceability import walk_claims as walk_flow_claims
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.traceability import walk_claims as walk_suite_claims
from tests.factories import valid_flow_data

SEG_A = "seg_abc123_0001"
SEG_B = "seg_abc123_0002"
SEG_C = "seg_abc123_0003"
ALLOWED = (SEG_A, SEG_B, SEG_C)


class Kind(StrEnum):
    """A stand-in artifact's claim kind: the rule is agnostic to the taxonomy."""

    THING = "thing"


def explicit(segment_id: str) -> SourceRef:
    return SourceRef(segment_id=segment_id, confidence="explicit", inference_reason=None)


def claim(name: str, *segment_ids: str, path: str | None = None) -> TracedClaim:
    return TracedClaim(
        path=path if path is not None else f"things[{name}]",
        kind=Kind.THING,
        source_refs=tuple(explicit(segment_id) for segment_id in segment_ids),
        identity=(Kind.THING.value, name),
    )


# --- the rule ---------------------------------------------------------------------


def test_a_surviving_claim_may_not_lose_a_ref() -> None:
    problems = dropped_ref_problems([claim("a", SEG_A)], [claim("a")], ALLOWED)

    assert len(problems) == 1
    assert problems[0].kind is ProblemKind.DROPPED_REFS
    assert problems[0].segment_id == SEG_A
    assert problems[0].path == "things[a]"
    assert problems[0].claim_kind is Kind.THING


def test_keeping_every_ref_is_silent() -> None:
    assert dropped_ref_problems([claim("a", SEG_A)], [claim("a", SEG_A)], ALLOWED) == ()


def test_deleting_the_whole_claim_is_allowed() -> None:
    """Its refs leave with it — deleting a bad item is a legitimate edit."""
    assert dropped_ref_problems([claim("a", SEG_A)], [], ALLOWED) == ()


def test_a_new_claim_may_cite_nothing() -> None:
    """A human may add an item the source does not state."""
    assert dropped_ref_problems([], [claim("new")], ALLOWED) == ()


def test_adding_refs_is_allowed() -> None:
    assert dropped_ref_problems([claim("a", SEG_A)], [claim("a", SEG_A, SEG_B)], ALLOWED) == ()


def test_dropping_a_ref_the_parent_should_not_have_had_is_allowed() -> None:
    """Only genuinely valid refs are protected.

    A malformed ID, or one naming a segment the project does not own, was never
    traceability in the first place — so removing it is a correction, not a
    loss, and must not be reported as one.

    `seg_abc123_1` is the malformed case that can actually reach this rule:
    `SourceRef` rejects an ID with a space before one could be stored, but
    non-canonical ordinal padding passes the schema and still fails
    `is_valid_segment_id`. `seg_zzzzzz_0009` is well-formed and simply not
    among the project's segments.
    """
    malformed = claim("a", "seg_abc123_1", "seg_zzzzzz_0009", SEG_A)

    problems = dropped_ref_problems([malformed], [claim("a", SEG_A)], ALLOWED)

    assert problems == ()


def test_identity_not_position_decides_what_survived() -> None:
    """Inserting an item above an edited one is not a drop.

    Matching by position would report every claim below an insertion as having
    lost the refs of whichever claim used to sit at its index.
    """
    parent = [claim("a", SEG_A), claim("b", SEG_B)]
    edited = [claim("new", SEG_C), claim("a", SEG_A), claim("b", SEG_B)]

    assert dropped_ref_problems(parent, edited, ALLOWED) == ()


def test_refs_are_unioned_across_claims_sharing_an_identity() -> None:
    """Conservative: a segment is dropped only when nothing cites it any more."""
    parent = [claim("a", SEG_A), claim("a", SEG_B)]

    assert dropped_ref_problems(parent, [claim("a", SEG_A, SEG_B)], ALLOWED) == ()
    assert len(dropped_ref_problems(parent, [claim("a", SEG_A)], ALLOWED)) == 1


def test_problems_are_stable_and_one_per_lost_segment() -> None:
    """Sorted within an item, so the report does not reshuffle between runs."""
    problems = dropped_ref_problems([claim("a", SEG_C, SEG_A, SEG_B)], [claim("a")], ALLOWED)

    assert [problem.segment_id for problem in problems] == [SEG_A, SEG_B, SEG_C]


def test_a_root_claim_reports_against_a_findable_path() -> None:
    """An artifact root's own path is empty, and a problem must name a location."""
    problems = dropped_ref_problems(
        [claim("root", SEG_A, path="")], [claim("root", path="")], ALLOWED
    )

    assert problems[0].path == "source_refs"


# --- the two artifacts, and the implementation M4 still owns ----------------------


def test_the_rule_applies_to_a_test_suite(db_session: object) -> None:
    """The reason the core exists: `TestSuite` claims work unchanged.

    Built from raw dicts rather than the DB fixtures, because the rule needs
    only two artifacts — which is the whole point of it being pure.
    """
    base = {
        "qa": [
            {
                "test_id": "QA-001",
                "title": "login accepts valid credentials",
                "category": "positive",
                "screen_id": "login",
                "steps": [{"action": "Sign in"}],
                "expected_result": "The dashboard is shown",
                "priority": "high",
                "source_refs": [
                    {"segment_id": SEG_A, "confidence": "explicit"},
                    {"segment_id": SEG_B, "confidence": "explicit"},
                ],
            }
        ],
        "developer": [],
    }
    parent = TestSuite.model_validate(base)

    stripped = {**base, "qa": [{**base["qa"][0], "source_refs": []}]}
    problems = dropped_ref_problems(
        walk_suite_claims(parent),
        walk_suite_claims(TestSuite.model_validate(stripped)),
        ALLOWED,
    )

    assert [problem.segment_id for problem in problems] == [SEG_A, SEG_B]
    assert all(problem.path == "qa[0]" for problem in problems)
    assert all(problem.claim_kind.value == "qa_test_case" for problem in problems)


@pytest.mark.parametrize(
    "mutate",
    [
        pytest.param(lambda data: data, id="unchanged"),
        pytest.param(lambda data: {**data, "source_refs": []}, id="flow-level-refs-emptied"),
        pytest.param(
            lambda data: {
                **data,
                "screens": [{**data["screens"][0], "source_refs": []}, *data["screens"][1:]],
            },
            id="screen-refs-emptied",
        ),
        pytest.param(
            # The navigation goes with the screen: `Flow` refuses an edge that
            # names a screen the flow no longer has, so deleting `dashboard`
            # without it would not be a flow a reviewer could ever submit.
            lambda data: {**data, "screens": data["screens"][:1], "navigation": []},
            id="screen-deleted",
        ),
        pytest.param(
            lambda data: {
                **data,
                "rules": [{**rule, "source_refs": []} for rule in data.get("rules", [])],
            },
            id="flow-rule-refs-emptied",
        ),
    ],
)
def test_the_core_and_the_flow_module_agree(mutate: object) -> None:
    """The guard on the duplication M6 deliberately left in place.

    `app.flow.review` keeps its own `Flow`-typed copy of this rule, because
    flow review had to stay untouched through M6. Two implementations of one
    rule is a second place for it to be wrong, so this asserts they produce the
    same verdict — and makes the eventual migration of the flow module onto the
    core a change this test can police.
    """
    data = valid_flow_data()
    parent = Flow.model_validate(data)
    edited = Flow.model_validate(mutate(data))  # type: ignore[operator]

    from_core = dropped_ref_problems(walk_flow_claims(parent), walk_flow_claims(edited), ALLOWED)
    from_flow = flow_dropped_ref_problems(parent, edited, ALLOWED)

    assert [p.to_dict() for p in from_core] == [p.to_dict() for p in from_flow]


def test_the_core_imports_no_artifact_schema() -> None:
    """Artifact-agnostic by construction, not by agreement.

    It must not learn about `Flow` or `TestSuite`: the moment it does, it stops
    being a shared rule and becomes a third implementation.
    """
    from pathlib import Path

    import app.artifacts.review as module

    body = Path(module.__file__).read_text(encoding="utf-8").split('"""', 2)[2]
    for forbidden in ("app.schemas.flow", "app.schemas.testing", "Flow", "TestSuite"):
        assert forbidden not in body, f"the core must not know about {forbidden}"
