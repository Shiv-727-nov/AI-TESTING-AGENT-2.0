"""Review validation for human edits of a test suite (M6).

Deterministic, pure Python, and **the LLM is never involved**: a reviewer's
edit is judged by rules, not by a model. Like `app.testgen.traceability` this
module imports no database, no SQLAlchemy, no FastAPI and no vendor SDK — the
caller supplies the allowed segment IDs and the flow the suite is pinned to.

**What a human edit is held to, and what it is deliberately not.** This is the
editing contract, and getting it wrong in either direction is a real cost:

Enforced:

* the stored contract — `app.schemas.TestSuite` — which the request envelope
  has already applied: non-empty titles, at least one step per QA case, at
  least one assertion per developer case, unique `test_id`s suite-wide;
* traceability at `origin=human_edited`, so a citation that points nowhere
  stays illegal for everyone while an *unsourced* case a reviewer wrote from
  scratch stays legal — exactly the M4 semantics, unchanged;
* the dropped-ref rule, via the artifact-generic
  `app.artifacts.review.dropped_ref_problems`: a case that survives the edit
  may not quietly lose the citations it had;
* every `screen_id` naming a screen of the flow the suite is **pinned** to.

Not enforced, on purpose:

* the per-screen QA minimum, the per-screen and total maximums, the case-shape
  caps — `app.testgen.prompt.SuiteLimits`. These bound what a *model* may
  return in one generation. A reviewer deleting a bad case, or splitting one
  into two, must not be told the suite is now too small or too large;
* the M5.2 quality gate, `app.testgen.quality`. A reviewer may legitimately
  save work in progress, and a half-written precondition is not grounds to
  lose the edit.

Neither is abandoned: both are re-applied at **approval**, which is the point
where someone asserts the suite is fit to export — see
`app.testgen.approval_service`. Editing is a draft operation; approving is an
assertion. Holding every save to the approval bar would make the reviewer's job
impossible, and holding the approval to the editing bar would let an unusable
suite reach the exporter.

**Nothing is trimmed or rewritten.** The submitted suite is the candidate: it
is accepted whole or refused whole, with every problem reported at once.
"""

from collections.abc import Collection
from dataclasses import replace

from app.artifacts.review import dropped_ref_problems
from app.core.errors import TestSuiteValidationError, TraceabilityError
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.traceability import (
    Origin,
    SourceRefProblem,
    TraceabilityReport,
    check_traceability,
    walk_claims,
)

__all__ = [
    "check_edit",
    "validate_edit",
    "validate_screen_ids",
]

#: Wording the traceability half raises with, so a reviewer reads about their
#: edit rather than about "an artifact".
VIOLATION_MESSAGE = "edited test suite violates the source traceability contract"


def _in_document_order(
    suite: TestSuite, *groups: tuple[SourceRefProblem, ...]
) -> tuple[SourceRefProblem, ...]:
    """Merge problem groups into the edited suite's own order.

    Every path is either a claim path or one of its `source_refs[i]` paths, so
    one walk indexes them all. The sort is stable, so problems from the same
    claim keep the order their groups were passed in.
    """
    position: dict[str, int] = {}
    for index, claim in enumerate(walk_claims(suite)):
        position.setdefault(claim.path, index)
        for ref_index in range(len(claim.source_refs)):
            position.setdefault(claim.ref_path(ref_index), index)

    unplaceable = len(position)
    combined = [problem for group in groups for problem in group]
    return tuple(sorted(combined, key=lambda problem: position.get(problem.path, unplaceable)))


def check_edit(
    edited: TestSuite,
    allowed_ids: Collection[str],
    *,
    parent: TestSuite | None = None,
    origin: Origin | str = Origin.HUMAN_EDITED,
) -> TraceabilityReport:
    """Validate a reviewer's edit and report every traceability problem found.

    Runs the full traceability check over `edited`, then — when `parent` is
    given — adds any refs surviving cases dropped. Never raises for a contract
    violation: the complete problem list comes back in one pass, so a review
    UI can show everything that is wrong at once.

    `parent` is the version the edit was based on. Omitting it checks the
    artifact on its own, which is exactly `check_traceability`; the
    non-regression rule needs something to regress *from*.
    """
    report = check_traceability(edited, allowed_ids, origin=origin)
    if parent is None:
        return report

    dropped = dropped_ref_problems(walk_claims(parent), walk_claims(edited), allowed_ids)
    if not dropped:
        return report

    return replace(report, ok=False, problems=_in_document_order(edited, report.problems, dropped))


def validate_edit(
    edited: TestSuite,
    allowed_ids: Collection[str],
    *,
    parent: TestSuite | None = None,
    origin: Origin | str = Origin.HUMAN_EDITED,
) -> TraceabilityReport:
    """Return the report, or raise `TraceabilityError` if the edit breaks it.

    The gate the review service calls before writing a human-edited version:
    nothing is persisted when it raises. Details carry IDs, paths and counts
    only — never source text.
    """
    report = check_edit(edited, allowed_ids, parent=parent, origin=origin)
    if not report.ok:
        # A `TraceabilityError`, not a `TestSuiteValidationError`: the router
        # maps both to 422, and keeping the type M4 and M5 already use means a
        # client reads one `code` for "the citations are wrong" whichever
        # artifact and whichever path produced it.
        raise TraceabilityError(VIOLATION_MESSAGE, details=report.to_details())
    return report


def validate_screen_ids(suite: TestSuite, *, flow: Flow) -> None:
    """Every `screen_id` in the suite must name a screen of `flow`.

    The same closed-set rule generation is held to, re-applied to an edit —
    `TestSuite.unknown_screen_ids` is the one implementation of it, and it has
    existed since M1. A reviewer renaming a screen in the flow does not get to
    strand the suite's cases pointing at it.

    `flow` is the flow the suite is **pinned** to, not whatever is currently
    approved: see `app.testgen.flow_pin`. Raises `TestSuiteValidationError`
    with every unknown ID and the declared set, so the reviewer can see what
    they were allowed to pick from. Nothing is written when it raises.
    """
    unknown = suite.unknown_screen_ids(flow)
    if not unknown:
        return

    declared = sorted(screen.screen_id for screen in flow.screens)
    problems = [
        f"screen_id {screen_id!r} is not declared by the flow this suite is pinned "
        f"to; the declared screens are {declared}"
        for screen_id in sorted(unknown)
    ]
    raise TestSuiteValidationError(
        "edited test suite references screens the pinned flow does not declare",
        details={
            "unknown_screen_ids": sorted(unknown),
            "declared_screen_ids": declared,
            "problem_count": len(problems),
            "problems": problems,
        },
        problems=problems,
    )
