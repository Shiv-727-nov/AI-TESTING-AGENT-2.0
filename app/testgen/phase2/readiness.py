"""Can this converted case verify what it set out to verify?

The third conversion layer, and the one an earlier version of this exporter
did not have. Serialising cleanly into a runner's JSON is not readiness: a
case whose steps all resolved but whose outcome no assertion can express will
run, and will pass as long as nothing throws, which is not what the case
claims to test. A case missing a middle step will also run, and will test
something else entirely.

So readiness is assessed against named criteria, each of which is a property
of the *converted* case rather than of its wording:

* `actions_expressible` - every canonical step became a runner step.
* `targets_resolvable` - every step that needs a target got an unambiguous one.
* `data_available` - every step that needs a value has one that is safe to
  write into an artifact.
* `outcome_expressible` - the case's expected result became at least one
  assertion the runner performs.
* `verification_meaningful` - those assertions check something: an assertion
  the runner would evaluate against the whole document, or with nothing to
  compare, verifies the page exists.
* `prerequisites_satisfied` - every declared precondition is either already
  true where the case starts or is one the runner can establish.
* `case_acts_for_itself` - at least one step the *author* wrote became a runner
  step, rather than only the opening navigation this conversion inserts.

**Why that last one gates execution-readiness.** A case whose steps were all
unexpressible but whose expected result quotes a literal is still worth
emitting - it opens the screen and checks the text, which is a real run. It is
*not* execution-ready, because nothing the case itself described is being
done: the whole test rests on one quoted string, and for a document-sourced
suite a quote is a quote of the *document*, not evidence that the application
renders it. Five ParcelPilot cases reached `goto` + `text_contains "fresh
quote and"` that way - a fragment of a specification sentence, asserted as
though it were a label. They run, they export on the exploratory tier, and
calling them ready would have been the readiness figure flattering itself.

The criteria are reported individually, met or not, so a reader sees *why* a
case is classified as it is, and the classification is a function of them
alone. Adding a criterion is a change here and nowhere else.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.testgen.phase2.artifact import Phase2Case
from app.testgen.phase2.problems import ConversionProblem

__all__ = ["Assessment", "Criterion", "Readiness", "assess"]


class Readiness(StrEnum):
    """How far a canonical case got towards reliable automated execution.

    A different axis from `ConversionStatus`, which says how much of the case
    could be *mapped*. A case can be fully mapped and still not ready, and a
    case can be unmapped for reasons that are nobody's fault - a manual check
    is a legitimate test, not a conversion failure.
    """

    #: Steps and verification both hold up. Exported by default.
    EXECUTION_READY = "execution_ready"
    #: The steps are faithful and will run, but nothing the runner can check
    #: verifies the objective. Useful for exercising a path and collecting
    #: evidence; not a test that can fail for the right reason. Exported only
    #: when exploratory cases are asked for.
    EXPLORATORY = "exploratory"
    #: Something the conversion needed is missing or ambiguous - a locator, a
    #: value, a prerequisite. The canonical case is intact and one piece of
    #: information away from automation. Never exported.
    NEEDS_INFORMATION = "needs_information"
    #: There is nothing for a browser to do, or this runner cannot do it. A
    #: human runs this case. Never exported.
    MANUAL_ONLY = "manual_only"


@dataclass(frozen=True)
class Criterion:
    """One readiness question, its answer, and why."""

    name: str
    met: bool
    detail: str

    def to_dict(self) -> dict[str, Any]:
        return {"name": self.name, "met": self.met, "detail": self.detail}


@dataclass(frozen=True)
class Assessment:
    """A readiness classification and the criteria that produced it."""

    readiness: Readiness
    criteria: tuple[Criterion, ...]

    @property
    def unmet(self) -> tuple[Criterion, ...]:
        return tuple(criterion for criterion in self.criteria if not criterion.met)

    def to_dict(self) -> dict[str, Any]:
        return {
            "readiness": self.readiness.value,
            "criteria": [criterion.to_dict() for criterion in self.criteria],
            "unmet": [criterion.name for criterion in self.unmet],
        }


def assess(
    case: Phase2Case | None,
    *,
    canonical_steps: int,
    emitted_operations: int,
    problems: Sequence[ConversionProblem],
    vacuous_assertions: int = 0,
    own_steps: int | None = None,
) -> Assessment:
    """Classify one converted case against the criteria above.

    `emitted_operations` counts the steps that came from the canonical case,
    excluding any opening navigation the conversion added for a runner that
    does not navigate on its own - the comparison that matters is "did every
    step the author wrote survive", not "is the list non-empty".
    """
    blocking = [problem for problem in problems if problem.blocks_execution]
    kinds = {problem.kind.value for problem in blocking}

    criteria = [
        Criterion(
            name="actions_expressible",
            met=case is not None and emitted_operations == canonical_steps,
            detail=(
                f"{emitted_operations} of {canonical_steps} canonical step(s) became runner step(s)"
            ),
        ),
        Criterion(
            name="case_acts_for_itself",
            met=case is not None
            and (own_steps if own_steps is not None else emitted_operations) > 0,
            detail=(
                "at least one step the author wrote became a runner step, rather "
                "than only the opening navigation the conversion adds"
            ),
        ),
        Criterion(
            name="targets_resolvable",
            met=not {"missing_locator", "ambiguous_locator"} & kinds,
            detail="every step that needs a target resolved one unambiguously",
        ),
        Criterion(
            name="data_available",
            met=not {"missing_value", "sensitive_test_data"} & kinds,
            detail="every step that needs a value has one that is safe to export",
        ),
        Criterion(
            name="outcome_expressible",
            met=case is not None and bool(case.expected),
            detail=(
                f"{len(case.expected) if case else 0} assertion(s) express the expected result"
            ),
        ),
        Criterion(
            name="verification_meaningful",
            met=case is not None and bool(case.expected) and vacuous_assertions == 0,
            detail="each assertion checks something specific rather than the page itself",
        ),
        Criterion(
            name="prerequisites_satisfied",
            met="unsatisfied_prerequisite" not in kinds,
            detail="every declared precondition holds where the case starts",
        ),
    ]
    met = {criterion.name for criterion in criteria if criterion.met}

    if case is None:
        # Nothing executable at all. A capability the runner lacks, or a case
        # that only ever asked a human to look at something.
        readiness = (
            Readiness.MANUAL_ONLY
            if kinds
            <= {
                "unsupported_action",
                "unsupported_capability",
                "unmappable_expected_result",
                # The same meaning as `unmappable_expected_result` for this
                # question, and it has to be listed or the rename silently
                # reclassifies. A step that only looks at something, which no
                # selector can address and which quotes no text, is a check a
                # *human* performs - it is not information anyone can supply.
                # Omitting it moved 27 ParcelPilot cases from `manual_only` to
                # `needs_information`, promising a reader that a missing
                # locator would fix a case that needs a pair of eyes.
                "unverifiable_inspection",
                "no_resolved_steps",
            }
            else Readiness.NEEDS_INFORMATION
        )
    elif blocking:
        readiness = Readiness.NEEDS_INFORMATION
    elif {
        "outcome_expressible",
        "verification_meaningful",
        "case_acts_for_itself",
    } <= met:
        readiness = Readiness.EXECUTION_READY
    else:
        readiness = Readiness.EXPLORATORY

    return Assessment(readiness=readiness, criteria=tuple(criteria))
