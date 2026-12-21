"""Traceability validation for a reconstructed flow (M3).

Deterministic, pure Python. This module decides whether a `Flow` honours the
traceability contract in `docs/ARCHITECTURE.md` -> Traceability contract: every
meaningful AI-generated claim carries at least one `source_ref`, and every
cited `segment_id` is a real segment of the project the flow belongs to.

**Since M5.1 the rules themselves live in `app.artifacts.traceability`**, which
knows nothing about flows. What stays here is the half that is genuinely
flow-specific:

* `ClaimKind` — the closed set of things a `Flow` can claim;
* `walk_claims` — the traversal, unchanged;
* `check_traceability` / `validate_traceability` — the `Flow`-typed entry
  points, now one line each over the generic core.

Everything else (`Origin`, `ProblemKind`, `TracedClaim`, `SourceRefProblem`,
`TraceabilityCoverage`, `TraceabilityReport`) is re-exported from the core, so
every existing import of this module keeps working and the problem model stays
one closed set shared with `app.flow.review`.

It imports no database, no SQLAlchemy, no FastAPI and no vendor SDK. **The
caller supplies the allowed segment IDs** — looking them up is the service's
job, deciding what they mean is the core's.

`Flow.iter_source_refs()` already collects every reference, but it discards
where each one lives. A repair prompt and a human reviewer both need the
location, so `walk_claims` re-walks the flow yielding a JSON path alongside
each claim's refs.

Two entry points, deliberately:

* `check_traceability` never raises and always returns a report — the shape
  the tests and the repair loop want.
* `validate_traceability` wraps it and raises `TraceabilityError` when the
  report is not clean — the shape the persistence path wants.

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
    child_path,
    validate_claims,
)
from app.schemas.flow import Flow

#: Wording `validate_traceability` has always raised with. Kept as a constant
#: so the flow-specific message cannot drift from the generic core's default.
VIOLATION_MESSAGE = "flow violates the source traceability contract"

#: The public surface callers import from here. Declared so the names
#: re-exported from `app.artifacts.traceability` — the problem model that
#: `app.flow.review` and `app.flow.schemas` both import from this module — are
#: part of the contract rather than incidental imports.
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
    """What kind of thing owns a set of `source_refs` in a `Flow`.

    Flow-specific, so it stays here rather than in the generic core: another
    artifact declares its own set, and `TracedClaim.kind` is typed as the
    `StrEnum` base precisely so both fit.
    """

    FLOW = "flow"
    SCREEN = "screen"
    ELEMENT = "element"
    VALIDATION = "validation"
    ACTION = "action"
    RULE = "rule"
    NAVIGATION_EDGE = "navigation_edge"


#: Retained under its original private name: `walk_claims` below is unchanged
#: from M3, and the helper it calls now lives in the generic core.
_child = child_path


def walk_claims(flow: Flow) -> Iterator[TracedClaim]:
    """Yield every `source_refs` owner in the flow, with its JSON path.

    Order follows the artifact's own field order — screens (with their
    elements, validations, actions and rules), then navigation, then
    flow-level rules — so problems come out in a stable, readable order.
    """
    yield TracedClaim(
        path="",
        kind=ClaimKind.FLOW,
        source_refs=tuple(flow.source_refs),
        requires_refs=False,
        identity=(ClaimKind.FLOW.value,),
    )

    for screen_index, screen in enumerate(flow.screens):
        screen_path = f"screens[{screen_index}]"
        yield TracedClaim(
            path=screen_path,
            kind=ClaimKind.SCREEN,
            source_refs=tuple(screen.source_refs),
            identity=(ClaimKind.SCREEN.value, screen.screen_id),
        )

        for element_index, element in enumerate(screen.elements):
            element_path = _child(screen_path, f"elements[{element_index}]")
            element_identity = (ClaimKind.ELEMENT.value, screen.screen_id, element.element_id)
            yield TracedClaim(
                path=element_path,
                kind=ClaimKind.ELEMENT,
                source_refs=tuple(element.source_refs),
                identity=element_identity,
            )
            for validation_index, validation in enumerate(element.validations):
                yield TracedClaim(
                    path=_child(element_path, f"validations[{validation_index}]"),
                    kind=ClaimKind.VALIDATION,
                    source_refs=tuple(validation.source_refs),
                    identity=(
                        ClaimKind.VALIDATION.value,
                        screen.screen_id,
                        element.element_id,
                        validation.description,
                    ),
                )

        for action_index, action in enumerate(screen.actions):
            yield TracedClaim(
                path=_child(screen_path, f"actions[{action_index}]"),
                kind=ClaimKind.ACTION,
                source_refs=tuple(action.source_refs),
                identity=(ClaimKind.ACTION.value, screen.screen_id, action.action_id),
            )

        for rule_index, rule in enumerate(screen.rules):
            yield TracedClaim(
                path=_child(screen_path, f"rules[{rule_index}]"),
                kind=ClaimKind.RULE,
                source_refs=tuple(rule.source_refs),
                # `rule_id` is unique across the whole flow, so a rule moved
                # between screens — or up to the flow level — is still the
                # same rule.
                identity=(ClaimKind.RULE.value, rule.rule_id),
            )

    for edge_index, edge in enumerate(flow.navigation):
        yield TracedClaim(
            path=f"navigation[{edge_index}]",
            kind=ClaimKind.NAVIGATION_EDGE,
            source_refs=tuple(edge.source_refs),
            identity=(
                ClaimKind.NAVIGATION_EDGE.value,
                edge.from_screen_id,
                edge.to_screen_id,
                edge.action_id or "",
            ),
        )

    for rule_index, rule in enumerate(flow.rules):
        yield TracedClaim(
            path=f"rules[{rule_index}]",
            kind=ClaimKind.RULE,
            source_refs=tuple(rule.source_refs),
            identity=(ClaimKind.RULE.value, rule.rule_id),
        )


def check_traceability(
    flow: Flow,
    allowed_ids: Collection[str],
    *,
    origin: Origin | str = Origin.AI_GENERATED,
) -> TraceabilityReport:
    """Validate `flow` against `allowed_ids` and report every problem found.

    Never raises for a contract violation: it collects the complete problem
    list in one pass, so a repair round can fix everything at once instead of
    discovering faults one at a time.

    Which rules apply depends on `origin`:

    * `missing_refs` and `missing_inference_reason` are AI-only — a
      human-edited artifact is allowed to carry unsourced items.
    * `malformed_segment_id` and `unknown_segment` apply to both, because a
      citation that points nowhere is broken data whoever wrote it.

    The rules are `app.artifacts.traceability.check_claims`; this supplies the
    flow's traversal.
    """
    return check_claims(walk_claims(flow), allowed_ids, origin=origin)


def validate_traceability(
    flow: Flow,
    allowed_ids: Collection[str],
    *,
    origin: Origin | str = Origin.AI_GENERATED,
) -> TraceabilityReport:
    """Return the report, or raise `TraceabilityError` if the flow violates it.

    This is the gate the persistence path calls: nothing is written when it
    raises.
    """
    return validate_claims(walk_claims(flow), allowed_ids, origin=origin, message=VIOLATION_MESSAGE)
