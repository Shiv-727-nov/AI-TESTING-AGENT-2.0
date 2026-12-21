"""The one review rule that needs two versions of an artifact (M6).

`app.artifacts.traceability` answers "is this artifact traceable?" from the
artifact alone. One rule cannot be answered that way, because it is about a
*change*:

    An item present in BOTH the parent version and the edit may not lose the
    source refs it already had.

`docs/ARCHITECTURE.md` -> Traceability contract requires it — "refs that came
from the AI must never be silently dropped when an artifact is edited or
re-saved" — and traceability alone cannot deliver it: `missing_refs` is
deliberately exempt under `human_edited`, so an edit that empties a claim's
`source_refs` is indistinguishable from a claim a human wrote from scratch
unless the parent is consulted.

**Artifact-agnostic, like the traceability core next to it.** The input is two
streams of `TracedClaim`, so a `Flow` and a `TestSuite` are held to the same
rule by the same code: `walk_claims` already exists for both, and
`TracedClaim.identity` already exists for exactly this comparison — its
docstring says so. Items are matched by identity, never by position, so
inserting a case above an edited one is not read as a drop.

Three things the rule deliberately permits, each a legitimate correction:

* deleting an item outright — its refs leave with it;
* adding refs, and adding brand-new items that carry none;
* dropping a citation the parent should not have had, i.e. one that is
  malformed or names a segment the project does not own. Only refs that were
  genuinely valid in the parent are protected, so fixing a bad citation is
  never mistaken for losing a good one.

**`app.flow.review` is not built on this yet.** It carries its own `Flow`-typed
copy of the rule from M4, and M6 deliberately does not touch M4's review path —
migrating it onto this core is a follow-up with its own test run, not something
to fold into a milestone that must leave flow review byte-identical. The two
implementations are kept in step by `tests/test_artifacts_review.py`, which
checks this core's verdict against the flow module's on the same artifacts.
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass, field
from enum import StrEnum

from app.artifacts.traceability import ProblemKind, SourceRefProblem, TracedClaim
from app.core.ids import is_valid_segment_id

__all__ = ["dropped_ref_problems"]

#: Where a dropped root-level ref is reported. An artifact root's own claim
#: path is empty, and a problem must name a location the reader can find.
ROOT_REFS_PATH = "source_refs"


@dataclass
class _IdentifiedClaim:
    """One identity's refs within a single version of an artifact.

    `path` and `kind` are the first occurrence's, which is what a problem is
    reported against. `segment_ids` is a union: nothing forbids two claims
    sharing an identity (two navigation edges between the same pair of
    screens, say), and a union keeps the comparison conservative — a segment
    is only "dropped" when the whole edit stopped citing it for that item.
    """

    path: str
    #: The artifact's own claim kind, kept as the `StrEnum` it came as:
    #: `SourceRefProblem.claim_kind` is typed that way, so the problem this
    #: produces is indistinguishable from one the traceability rules raise.
    kind: StrEnum
    segment_ids: set[str] = field(default_factory=set)


def _by_identity(claims: Iterable[TracedClaim]) -> dict[tuple[str, ...], _IdentifiedClaim]:
    """Every claim in one version, keyed by identity, in document order."""
    grouped: dict[tuple[str, ...], _IdentifiedClaim] = {}
    for claim in claims:
        entry = grouped.get(claim.identity)
        if entry is None:
            entry = _IdentifiedClaim(path=claim.path or ROOT_REFS_PATH, kind=claim.kind)
            grouped[claim.identity] = entry
        entry.segment_ids.update(ref.segment_id for ref in claim.source_refs)
    return grouped


def dropped_ref_problems(
    parent_claims: Iterable[TracedClaim],
    edited_claims: Iterable[TracedClaim],
    allowed_ids: Collection[str],
) -> tuple[SourceRefProblem, ...]:
    """Refs that surviving items lost between the parent and the edit.

    One problem per lost segment, so the report names the exact citation that
    went missing rather than only the item it went missing from. Problems come
    out in the edited artifact's document order, and within an item sorted by
    segment ID, so the result is stable across runs.
    """
    allowed = frozenset(allowed_ids)
    parent = _by_identity(parent_claims)

    problems: list[SourceRefProblem] = []
    for identity, edited in _by_identity(edited_claims).items():
        before = parent.get(identity)
        if before is None:
            continue  # A new item. A human may add claims that cite nothing.

        inherited = {
            segment_id
            for segment_id in before.segment_ids
            if is_valid_segment_id(segment_id) and segment_id in allowed
        }
        problems.extend(
            SourceRefProblem(
                path=edited.path,
                kind=ProblemKind.DROPPED_REFS,
                segment_id=segment_id,
                detail=(
                    f"{edited.kind.value} still exists in the edit but no longer cites "
                    "this segment, which the version it was edited from did"
                ),
                claim_kind=edited.kind,
            )
            for segment_id in sorted(inherited - edited.segment_ids)
        )
    return tuple(problems)
