"""Traceability validation for a generated test suite (M5).

Deterministic, pure Python. This module decides whether a `TestSuite` honours
the traceability contract in `docs/ARCHITECTURE.md` -> Traceability contract:
every meaningful AI-generated claim carries at least one `source_ref`, and
every cited `segment_id` is a real segment of the project the suite belongs to.
`docs/ARCHITECTURE.md` recorded that contract as "enforced for flows only";
this is the half that was missing.

**The rules themselves live in `app.artifacts.traceability`** (M5.1), which
knows nothing about test suites. What lives here is the half that is genuinely
suite-specific, exactly mirroring how `app.flow.traceability` binds the same
core to a `Flow`:

* `ClaimKind` — the closed set of things a `TestSuite` can claim;
* `walk_claims` — the traversal;
* `check_traceability` / `validate_traceability` — the `TestSuite`-typed entry
  points, one line each over the generic core.

Everything else (`Origin`, `ProblemKind`, `TracedClaim`, `SourceRefProblem`,
`TraceabilityCoverage`, `TraceabilityReport`) is re-exported from the core, so
the problem model stays one closed set shared with the flow path — a reviewer
reads the same problem shape whichever artifact produced it.

It imports no database, no SQLAlchemy, no FastAPI and no vendor SDK. **The
caller supplies the allowed segment IDs** — looking them up is a service's job,
deciding what they mean is the core's.

`TestSuite.iter_source_refs()` already collects every reference, but it
discards where each one lives. A repair prompt and a human reviewer both need
the location, so `walk_claims` re-walks the suite yielding a JSON path
alongside each claim's refs.

Two entry points, deliberately:

* `check_traceability` never raises and always returns a report — the shape a
  repair loop wants.
* `validate_traceability` wraps it and raises `TraceabilityError` when the
  report is not clean — the shape a persistence path wants.

**Not here: the screen-reference check.** Whether a suite cites a screen the
approved flow actually declares is a different question from whether it cites a
real *segment*, it needs a second artifact to answer, and
`TestSuite.unknown_screen_ids` already answers it. The service that generates a
suite owns that gate.

Problem details carry IDs, paths and counts only. Raw document text never goes
into an error, because these details are written to `processing_runs.
error_details`.
"""

from collections.abc import Collection, Iterator
from enum import StrEnum

from app.artifacts.traceability import (
    Origin,
    ProblemKind,
    SourceRefProblem,
    TraceabilityCoverage,
    TraceabilityReport,
    TracedClaim,
    check_claims,
    validate_claims,
)
from app.schemas.testing import TestSuite

#: Wording `validate_traceability` raises with. A constant so the
#: suite-specific message cannot drift from the generic core's default, and so
#: a reviewer reads about a test suite rather than about an "artifact".
VIOLATION_MESSAGE = "test suite violates the source traceability contract"

#: The public surface callers import from here. Declared so the names
#: re-exported from `app.artifacts.traceability` are part of the contract
#: rather than incidental imports, the way `app.flow.traceability` declares
#: its own.
__all__ = [
    "ClaimKind",
    "Origin",
    "ProblemKind",
    "SourceRefProblem",
    "TraceabilityCoverage",
    "TraceabilityReport",
    "TracedClaim",
    "check_traceability",
    "validate_traceability",
    "walk_claims",
]


class ClaimKind(StrEnum):
    """What kind of thing owns a set of `source_refs` in a `TestSuite`.

    Suite-specific, so it stays here rather than in the generic core:
    `TracedClaim.kind` is typed as the `StrEnum` base precisely so each
    artifact can declare its own set, and `app.flow.traceability.ClaimKind`
    declares the flow's.

    Two members, because `TestSuite` has exactly two kinds of case and nothing
    nested beneath them: a `QATestStep` carries no `source_refs` of its own, so
    a step is not a claim. There is no root member either — unlike `Flow`, a
    `TestSuite` has no suite-level `source_refs` to own.
    """

    QA_TEST_CASE = "qa_test_case"
    UNIT_TEST_CASE = "unit_test_case"


def walk_claims(suite: TestSuite) -> Iterator[TracedClaim]:
    """Yield every `source_refs` owner in the suite, with its JSON path.

    Order follows the artifact's own field order — QA cases, then developer
    cases — so problems come out in a stable, readable order, and the paths
    (`qa[0]`, `developer[1]`) address the stored JSON exactly as a reviewer
    would index it.

    Every claim `requires_refs`. A test case asserts how the application must
    behave, and a case that cites nothing is a case nobody can trace back to
    what asked for it — which is the whole reason the contract exists.
    """
    for index, case in enumerate(suite.qa):
        yield TracedClaim(
            path=f"qa[{index}]",
            kind=ClaimKind.QA_TEST_CASE,
            source_refs=tuple(case.source_refs),
            # `test_id` is unique across the *whole* suite, QA and developer
            # together, so it identifies the case on its own. The kind is kept
            # in the identity anyway: a QA case and a unit test are different
            # kinds of claim, so one replacing the other is a different item,
            # not the same item edited.
            identity=(ClaimKind.QA_TEST_CASE.value, case.test_id),
        )

    for index, case in enumerate(suite.developer):
        yield TracedClaim(
            path=f"developer[{index}]",
            kind=ClaimKind.UNIT_TEST_CASE,
            source_refs=tuple(case.source_refs),
            identity=(ClaimKind.UNIT_TEST_CASE.value, case.test_id),
        )


def check_traceability(
    suite: TestSuite,
    allowed_ids: Collection[str],
    *,
    origin: Origin | str = Origin.AI_GENERATED,
) -> TraceabilityReport:
    """Validate `suite` against `allowed_ids` and report every problem found.

    Never raises for a contract violation: it collects the complete problem
    list in one pass, so a repair round can fix everything at once instead of
    discovering faults one at a time.

    Which rules apply depends on `origin`:

    * `missing_refs` and `missing_inference_reason` are AI-only — a
      human-edited suite is allowed to carry unsourced cases, because a
      reviewer may legitimately add a test the source does not state.
    * `malformed_segment_id` and `unknown_segment` apply to both, because a
      citation that points nowhere is broken data whoever wrote it.

    The rules are `app.artifacts.traceability.check_claims`; this supplies the
    suite's traversal.
    """
    return check_claims(walk_claims(suite), allowed_ids, origin=origin)


def validate_traceability(
    suite: TestSuite,
    allowed_ids: Collection[str],
    *,
    origin: Origin | str = Origin.AI_GENERATED,
) -> TraceabilityReport:
    """Return the report, or raise `TraceabilityError` if the suite violates it.

    This is the gate a persistence path calls: nothing is written when it
    raises.
    """
    return validate_claims(
        walk_claims(suite), allowed_ids, origin=origin, message=VIOLATION_MESSAGE
    )
