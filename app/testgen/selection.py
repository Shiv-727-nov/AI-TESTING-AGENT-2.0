"""Generating tests for part of a large flow, without weakening any claim.

**The problem.** The case limits are two numbers pulling in opposite directions:
`testgen_min_qa_cases_per_screen` scales the required suite with the flow, while
`testgen_max_total_cases` is an absolute backstop. At 5 and 100 the largest flow
that can be asked about at all is 19 screens, and a reconstruction of a long
document produces many more than that. The service already refuses such a request
before paying for it - which is right - but the only remedies were to raise the
backstop until one response had to carry hundreds of cases, or to abandon the
flow.

**What this adds.** A caller may name the screens it wants covered. The flow is
then narrowed to exactly those screens and the suite is generated, validated and
stored against the narrowed flow, so every existing rule applies unchanged to it:
minimum cases per screen, maximum total, screen coverage, traceability to the
segments those screens cite.

Three properties make that honest rather than a loophole:

* **The subset is stated, never inferred.** Nothing here chooses screens. A
  request that names none is a whole-flow request and is refused exactly as
  before if it cannot fit. Silently covering the first 19 screens of 150 and
  reporting success is the failure mode this must not have.
* **It is recorded on the stored version.** `test_case_versions.generation_scope`
  says which screens were in scope and how many the approved flow has, so a
  partial suite can never be read - by a reviewer, an exporter or a later run -
  as covering the whole flow.
* **Traceability tightens rather than loosens.** The narrowed flow cites fewer
  segments, so `allowed_segment_ids` is *smaller*: a case citing a segment that
  belongs to an unselected screen is now a traceability failure, where under a
  whole-flow request it would have been accepted.

Pure: no database, no provider, no network.
"""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Any

from app.core.errors import AppError
from app.schemas.flow import Flow

__all__ = [
    "SCOPE_SCREEN_SUBSET",
    "SCOPE_WHOLE_FLOW",
    "CoverageScope",
    "partition_screens",
    "scope_flow_to_screens",
]

#: `generation_scope["kind"]`. A stored version with no `generation_scope` at all
#: predates this feature and covered the whole approved flow, which is what
#: `SCOPE_WHOLE_FLOW` means - so an old row and a new whole-flow row read the
#: same way.
SCOPE_WHOLE_FLOW = "whole_flow"
SCOPE_SCREEN_SUBSET = "screen_subset"


@dataclass(frozen=True)
class CoverageScope:
    """What a generated suite claims to cover, for the record and the response."""

    kind: str
    flow_screen_count: int
    covered_screen_ids: tuple[str, ...]
    #: Screens of the approved flow that this suite does **not** cover. Stated
    #: positively rather than left to subtraction: "what is missing" is the
    #: question a reviewer of a partial suite has, and a reader should not have
    #: to recompute it from two lists.
    uncovered_screen_ids: tuple[str, ...] = ()

    @property
    def partial(self) -> bool:
        return self.kind != SCOPE_WHOLE_FLOW

    @classmethod
    def whole(cls, flow: Flow) -> "CoverageScope":
        return cls(
            kind=SCOPE_WHOLE_FLOW,
            flow_screen_count=len(flow.screens),
            covered_screen_ids=tuple(screen.screen_id for screen in flow.screens),
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "partial": self.partial,
            "flow_screen_count": self.flow_screen_count,
            "covered_screen_count": len(self.covered_screen_ids),
            "covered_screen_ids": list(self.covered_screen_ids),
            "uncovered_screen_ids": list(self.uncovered_screen_ids),
        }


def scope_flow_to_screens(flow: Flow, screen_ids: Sequence[str]) -> tuple[Flow, CoverageScope]:
    """The approved flow narrowed to the named screens, and what that covers.

    Raises `AppError` - before any provider call - when the request names a
    screen the approved flow does not declare, or names none at all. A typo must
    not silently produce a suite about a smaller flow than the caller meant.

    **Order is the approved flow's, not the request's.** The caller's order
    carries no meaning, and taking it would make two requests for the same
    screens produce different prompts.

    Navigation is kept only where *both* endpoints survive the narrowing. An
    edge to a screen that is not in scope cannot be tested from this suite and
    would fail `Flow._check_references` anyway; dropping it is what makes the
    narrowed flow a valid `Flow` rather than a broken one.

    `entry_screen_id` is cleared when the entry screen is not in the subset.
    That is a statement, not a loss: this suite does not start at the
    application's entry point, and inventing a new entry screen would assert
    something the approved flow does not say.
    """
    requested = list(dict.fromkeys(screen_ids))
    if not requested:
        raise AppError(
            "a screen subset was requested but no screen ids were named",
            details={"flow_screen_count": len(flow.screens)},
        )

    declared = {screen.screen_id for screen in flow.screens}
    unknown = [screen_id for screen_id in requested if screen_id not in declared]
    if unknown:
        raise AppError(
            "the requested screens are not declared by the approved flow",
            details={
                "unknown_screen_ids": unknown,
                "flow_screen_count": len(flow.screens),
                "available_screen_ids": sorted(declared),
            },
        )

    selected = set(requested)
    screens = [screen for screen in flow.screens if screen.screen_id in selected]
    navigation = [
        edge
        for edge in flow.navigation
        if edge.from_screen_id in selected and edge.to_screen_id in selected
    ]
    narrowed = flow.model_copy(
        update={
            "screens": screens,
            "navigation": navigation,
            "entry_screen_id": (flow.entry_screen_id if flow.entry_screen_id in selected else None),
        }
    )
    # Re-validated rather than trusted: narrowing must produce a flow that
    # satisfies the same contract a reconstruction does, and `model_copy` does
    # not run the validators that would catch a dangling reference.
    narrowed = Flow.model_validate(narrowed.model_dump())

    covered = tuple(screen.screen_id for screen in screens)
    scope = CoverageScope(
        kind=SCOPE_SCREEN_SUBSET,
        flow_screen_count=len(flow.screens),
        covered_screen_ids=covered,
        uncovered_screen_ids=tuple(
            screen.screen_id for screen in flow.screens if screen.screen_id not in selected
        ),
    )
    return narrowed, scope


def partition_screens(
    screen_ids: Iterable[str], *, max_screens: int
) -> tuple[tuple[str, ...], ...]:
    """The approved flow's screens split into runs that each fit the limits.

    Offered in the refusal when a whole-flow request cannot fit, so the answer to
    "then how do I test this flow?" is in the error rather than in someone's
    head. Contiguous in the flow's own order, because adjacent screens are the
    ones whose navigation edges survive narrowing together - a partition by any
    other criterion would discard more of the flow's structure than it had to.
    """
    if max_screens < 1:
        return ()
    ids = list(screen_ids)
    return tuple(
        tuple(ids[start : start + max_screens]) for start in range(0, len(ids), max_screens)
    )
