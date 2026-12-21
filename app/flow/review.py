"""Review validation for human edits of a flow (M4).

Deterministic, pure Python, and **the LLM is never involved**: a reviewer's
edit is judged by rules, not by a model. Like `app.flow.traceability`, this
module imports no database, no SQLAlchemy, no FastAPI and no vendor SDK, and
the caller supplies the allowed segment IDs.

It does not restate M3. Everything about what a *valid* citation is —
canonical form, membership of the project, inference reasons, coverage — comes
from `check_traceability`, run with `origin=human_edited` so the existing
explicit-vs-inferred semantics are preserved exactly: an unsourced item or an
inferred ref with no reason stays legal for a human, while a citation that
points nowhere stays illegal for everyone.

What this module adds is the one rule that cannot be checked against a single
artifact, because it is about a *change*:

    An item present in BOTH the parent version and the edit may not lose the
    source refs it already had.

`docs/ARCHITECTURE.md` -> Traceability contract requires it — "refs that came
from the AI must never be silently dropped when an artifact is edited or
re-saved" — and traceability alone cannot deliver it: `missing_refs` is
deliberately exempt under `human_edited`, so an edit that empties a claim's
`source_refs` is indistinguishable from a claim a human wrote from scratch
unless the parent is consulted. Hence `ProblemKind.DROPPED_REFS`, reported
through the same `SourceRefProblem` / `TraceabilityReport` model as every
other problem.

Three things the rule deliberately permits, each a legitimate correction:

* deleting an item outright — its refs leave with it;
* adding refs, and adding brand-new items that carry none;
* dropping a citation the parent should not have had, i.e. one that is
  malformed or names a segment this project does not own. Only refs that were
  genuinely valid in the parent are protected, so fixing a bad citation is
  never mistaken for losing a good one.

Items are matched between the versions by `TracedClaim.identity`, never by
position, so inserting a screen above an edited one is not read as a drop.

Two entry points, mirroring M3: `check_edit` always returns a report, and
`validate_edit` raises `TraceabilityError` when that report is not clean —
the shape the persistence path will want when review endpoints arrive.
"""

from collections.abc import Collection
from dataclasses import dataclass, field, replace

from app.core.errors import TraceabilityError
from app.core.ids import is_valid_segment_id
from app.flow.traceability import (
    ClaimKind,
    Origin,
    ProblemKind,
    SourceRefProblem,
    TraceabilityReport,
    check_traceability,
    walk_claims,
)
from app.schemas.flow import Flow

#: Where a dropped flow-level ref is reported. The flow root's own claim path
#: is empty, and a problem must name a location the reader can find.
ROOT_REFS_PATH = "source_refs"


@dataclass
class _IdentifiedClaim:
    """One identity's refs within a single flow.

    `path` and `kind` are the first occurrence's, which is what a problem is
    reported against. `segment_ids` is a union: nothing in the `Flow` schema
    forbids two navigation edges between the same pair of screens, and a union
    keeps the comparison conservative — a segment is only "dropped" when the
    whole edit stopped citing it for that item.
    """

    path: str
    kind: ClaimKind
    segment_ids: set[str] = field(default_factory=set)


def _claims_by_identity(flow: Flow) -> dict[tuple[str, ...], _IdentifiedClaim]:
    """Every claim in the flow, keyed by identity, in document order."""
    claims: dict[tuple[str, ...], _IdentifiedClaim] = {}
    for claim in walk_claims(flow):
        entry = claims.get(claim.identity)
        if entry is None:
            entry = _IdentifiedClaim(path=claim.path or ROOT_REFS_PATH, kind=claim.kind)
            claims[claim.identity] = entry
        entry.segment_ids.update(ref.segment_id for ref in claim.source_refs)
    return claims


def dropped_ref_problems(
    parent: Flow, edited: Flow, allowed_ids: Collection[str]
) -> tuple[SourceRefProblem, ...]:
    """Refs that surviving items lost between `parent` and `edited`.

    One problem per lost segment, so the report names the exact citation that
    went missing rather than only the item it went missing from. Problems come
    out in the edited flow's document order, and within an item sorted by
    segment ID, so the result is stable across runs.

    Only refs that were valid in the parent are protected: a malformed ID, or
    one naming a segment outside `allowed_ids`, was never traceability in the
    first place and a reviewer is free to remove it.
    """
    allowed = frozenset(allowed_ids)
    parent_claims = _claims_by_identity(parent)

    problems: list[SourceRefProblem] = []
    for identity, edited_claim in _claims_by_identity(edited).items():
        parent_claim = parent_claims.get(identity)
        if parent_claim is None:
            continue  # A new item. A human may add claims that cite nothing.

        inherited = {
            segment_id
            for segment_id in parent_claim.segment_ids
            if is_valid_segment_id(segment_id) and segment_id in allowed
        }
        for segment_id in sorted(inherited - edited_claim.segment_ids):
            problems.append(
                SourceRefProblem(
                    path=edited_claim.path,
                    kind=ProblemKind.DROPPED_REFS,
                    segment_id=segment_id,
                    detail=(
                        f"{edited_claim.kind.value} still exists in the edit but no longer "
                        "cites this segment, which the version it was edited from did"
                    ),
                    claim_kind=edited_claim.kind,
                )
            )
    return tuple(problems)


def _in_document_order(
    flow: Flow, *groups: tuple[SourceRefProblem, ...]
) -> tuple[SourceRefProblem, ...]:
    """Merge problem groups into the edited flow's own order.

    Every path either a claim path or one of its `source_refs[i]` paths, so
    one walk indexes them all. The sort is stable, so problems from the same
    claim keep the order their groups were passed in.
    """
    position: dict[str, int] = {}
    for index, claim in enumerate(walk_claims(flow)):
        position.setdefault(claim.path or ROOT_REFS_PATH, index)
        for ref_index in range(len(claim.source_refs)):
            position.setdefault(claim.ref_path(ref_index), index)

    unplaceable = len(position)
    combined = [problem for group in groups for problem in group]
    return tuple(sorted(combined, key=lambda problem: position.get(problem.path, unplaceable)))


def check_edit(
    edited: Flow,
    allowed_ids: Collection[str],
    *,
    parent: Flow | None = None,
    origin: Origin | str = Origin.HUMAN_EDITED,
) -> TraceabilityReport:
    """Validate a reviewer's edit and report every problem found.

    Runs the full M3 traceability check over `edited`, then — when `parent` is
    given — adds any refs surviving items dropped. Never raises for a contract
    violation: the complete problem list comes back in one pass, so a review
    UI can show everything that is wrong at once.

    `parent` is the version the edit was based on. Omitting it checks the
    artifact on its own, which is exactly `check_traceability`; the
    non-regression rule needs something to regress *from*.

    The returned report is the same `TraceabilityReport` M3 produces, so
    `app.flow.schemas.TraceabilityReport.from_report` transports it unchanged.
    Its counts and coverage describe `edited` alone.
    """
    report = check_traceability(edited, allowed_ids, origin=origin)
    if parent is None:
        return report

    dropped = dropped_ref_problems(parent, edited, allowed_ids)
    if not dropped:
        return report

    problems = _in_document_order(edited, report.problems, dropped)
    return replace(report, ok=False, problems=problems)


def validate_edit(
    edited: Flow,
    allowed_ids: Collection[str],
    *,
    parent: Flow | None = None,
    origin: Origin | str = Origin.HUMAN_EDITED,
) -> TraceabilityReport:
    """Return the report, or raise `TraceabilityError` if the edit breaks it.

    The gate a review endpoint will call before writing a human-edited
    version: nothing is persisted when it raises. Details carry IDs, paths and
    counts only — never source text — because they are written to
    `processing_runs.error_details`.
    """
    report = check_edit(edited, allowed_ids, parent=parent, origin=origin)
    if not report.ok:
        raise TraceabilityError(
            "edited flow violates the source traceability contract",
            details=report.to_details(),
        )
    return report
