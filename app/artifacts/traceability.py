"""Source-traceability validation, independent of any one artifact's shape.

Extracted from `app.flow.traceability` (M3) so that every artifact the pipeline
generates is judged by *one* implementation of the rules rather than by a copy
per artifact type. `app.flow.traceability` now delegates here and its public
API is unchanged; a second artifact contributes a walker, never a second set of
rules.

The split is by what the rules actually need:

* this module owns the problem model, the coverage arithmetic, and the loop
  that checks one `SourceRef`;
* **the caller owns the traversal.** `check_claims` takes an iterable of
  `TracedClaim`, so no artifact ever has to teach this module its field names.

`TracedClaim.kind` is therefore typed as the `StrEnum` base, not as a fixed
taxonomy: each artifact declares its own closed set of claim kinds (see
`app.flow.traceability.ClaimKind`) and this module only records and reports
whichever one it is handed.

Deterministic and pure: no database, no SQLAlchemy, no FastAPI, no vendor SDK,
no network. **The caller supplies the allowed segment IDs** — looking them up
is a service's job, deciding what they mean is this module's.

Two entry points, deliberately:

* `check_claims` never raises and always returns a report — the shape the tests
  and the repair loop want.
* `validate_claims` wraps it and raises `TraceabilityError` when the report is
  not clean — the shape the persistence path wants.

Problem details carry IDs, paths and counts only. Raw document text never goes
into an error, because these details are written to `processing_runs.
error_details`.
"""

from collections.abc import Collection, Iterable
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.core.errors import TraceabilityError
from app.core.ids import is_valid_segment_id
from app.schemas.enums import SourceConfidence
from app.schemas.source import SourceRef

#: Raised by `validate_claims` when the caller names no artifact of its own.
#: Every current caller passes its own wording, so this is a fallback, not a
#: default anyone relies on.
DEFAULT_VIOLATION_MESSAGE = "artifact violates the source traceability contract"


class Origin(StrEnum):
    """Who produced the artifact being validated.

    Mirrors `app.models.enums.ArtifactOrigin` rather than importing it, which
    would pull the ORM and the engine into this pure module — the same trick
    `app.schemas.enums.SourceType` uses. A test asserts the two never drift.
    """

    AI_GENERATED = "ai_generated"
    HUMAN_EDITED = "human_edited"


class ProblemKind(StrEnum):
    """The ways an artifact can break the traceability contract."""

    MISSING_REFS = "missing_refs"
    UNKNOWN_SEGMENT = "unknown_segment"
    MALFORMED_SEGMENT_ID = "malformed_segment_id"
    MISSING_INFERENCE_REASON = "missing_inference_reason"
    #: Not raised by `check_claims`: deciding that an edit *lost* a reference
    #: needs the parent version, which a single-artifact check has no access to.
    #: `app.flow.review` (M4) raises it. It lives here so the problem model
    #: stays one closed set — `SourceRefProblem` is what both paths report.
    DROPPED_REFS = "dropped_refs"


@dataclass(frozen=True)
class TracedClaim:
    """One `source_refs` owner, with the JSON path it sits at.

    `path` addresses the claim from the artifact root, e.g.
    `screens[0].elements[1]`. The artifact root itself has an empty path,
    because its own refs live at `source_refs[i]`.
    """

    path: str
    #: The owning artifact's own claim kind. Typed as the base `StrEnum`: the
    #: taxonomy belongs to the artifact, not to the rules.
    kind: StrEnum
    source_refs: tuple[SourceRef, ...]
    #: False only for an artifact's root claim: a root-level ref is optional,
    #: every other claim must be sourced (see `docs/ARCHITECTURE.md` ->
    #: Traceability).
    requires_refs: bool = True
    #: What the claim *is*, independent of where it sits. `path` moves when an
    #: item is inserted above this one; identity does not, so a review check
    #: (`app.flow.review`) can tell "the same item, edited" from "a different
    #: item at the same index". Built from IDs the artifact's schema already
    #: keeps unique.
    #:
    #: Nothing in the traceability rules depends on this field.
    identity: tuple[str, ...] = ()

    def ref_path(self, index: int) -> str:
        """JSON path of the `index`-th reference on this claim."""
        base = f"{self.path}.source_refs" if self.path else "source_refs"
        return f"{base}[{index}]"


@dataclass(frozen=True)
class SourceRefProblem:
    """One traceability violation, located precisely."""

    path: str
    kind: ProblemKind
    segment_id: str | None
    detail: str
    claim_kind: StrEnum

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe representation. Carries no source text."""
        return {
            "path": self.path,
            "kind": self.kind.value,
            "segment_id": self.segment_id,
            "detail": self.detail,
            "claim_kind": self.claim_kind.value,
        }


@dataclass(frozen=True)
class TraceabilityCoverage:
    """How well the artifact is grounded in the available source."""

    #: Claims that must carry refs (the artifact root is excluded).
    claim_count: int
    claims_with_refs: int
    #: `claims_with_refs / claim_count`, 0.0 when there are no claims.
    claim_coverage: float
    allowed_segment_count: int
    #: Distinct known segments actually cited.
    cited_segment_count: int
    #: `cited_segment_count / allowed_segment_count` — how much of the source
    #: the artifact actually used. Low values are a review signal, not an error.
    segment_coverage: float

    def to_dict(self) -> dict[str, Any]:
        return {
            "claim_count": self.claim_count,
            "claims_with_refs": self.claims_with_refs,
            "claim_coverage": self.claim_coverage,
            "allowed_segment_count": self.allowed_segment_count,
            "cited_segment_count": self.cited_segment_count,
            "segment_coverage": self.segment_coverage,
        }


@dataclass(frozen=True)
class TraceabilityReport:
    """The outcome of one validation pass over a whole artifact."""

    ok: bool
    origin: Origin
    #: Every problem found, in claim order. Never truncated here.
    problems: tuple[SourceRefProblem, ...]
    #: Distinct known segment IDs the artifact cites, sorted.
    cited_segment_ids: tuple[str, ...]
    explicit_count: int
    inferred_count: int
    coverage: TraceabilityCoverage

    def problem_kinds(self) -> dict[str, int]:
        """Problem counts by kind, key-sorted for a stable representation."""
        counts: dict[str, int] = {}
        for problem in self.problems:
            counts[problem.kind.value] = counts.get(problem.kind.value, 0) + 1
        return dict(sorted(counts.items()))

    def to_details(self, *, limit: int = 50) -> dict[str, Any]:
        """JSON-safe details for `TraceabilityError` / `processing_runs`.

        Capped at `limit` problems so a pathological response cannot bloat the
        stored JSONB. Contains IDs, paths and counts only — never source text.
        """
        return {
            "origin": self.origin.value,
            "problem_count": len(self.problems),
            "problem_kinds": self.problem_kinds(),
            "problems": [problem.to_dict() for problem in self.problems[:limit]],
            "problems_truncated": len(self.problems) > limit,
            "explicit_count": self.explicit_count,
            "inferred_count": self.inferred_count,
            "coverage": self.coverage.to_dict(),
        }


def child_path(base: str, suffix: str) -> str:
    """Join a claim path onto its parent's, handling the empty root path.

    Shared by the artifact walkers, which are the only things that build paths.
    """
    return f"{base}.{suffix}" if base else suffix


def _ratio(numerator: int, denominator: int) -> float:
    """Rounded so a report compares equal across runs and machines."""
    return round(numerator / denominator, 4) if denominator else 0.0


def check_claims(
    claims: Iterable[TracedClaim],
    allowed_ids: Collection[str],
    *,
    origin: Origin | str = Origin.AI_GENERATED,
) -> TraceabilityReport:
    """Validate every claim against `allowed_ids` and report all problems found.

    Never raises for a contract violation: it collects the complete problem
    list in one pass, so a repair round can fix everything at once instead of
    discovering faults one at a time.

    `claims` is consumed exactly once, so a generator is fine — and is what the
    artifact walkers return.

    Which rules apply depends on `origin`:

    * `missing_refs` and `missing_inference_reason` are AI-only — a
      human-edited artifact is allowed to carry unsourced items.
    * `malformed_segment_id` and `unknown_segment` apply to both, because a
      citation that points nowhere is broken data whoever wrote it.
    """
    origin = Origin(origin)
    allowed = frozenset(allowed_ids)
    ai_generated = origin is Origin.AI_GENERATED

    problems: list[SourceRefProblem] = []
    cited: set[str] = set()
    explicit_count = 0
    inferred_count = 0
    claim_count = 0
    claims_with_refs = 0

    for claim in claims:
        if claim.requires_refs:
            claim_count += 1
            if claim.source_refs:
                claims_with_refs += 1
            elif ai_generated:
                problems.append(
                    SourceRefProblem(
                        path=claim.path,
                        kind=ProblemKind.MISSING_REFS,
                        segment_id=None,
                        detail=f"{claim.kind.value} carries no source_refs",
                        claim_kind=claim.kind,
                    )
                )

        for index, ref in enumerate(claim.source_refs):
            ref_path = claim.ref_path(index)
            is_inferred = ref.confidence == SourceConfidence.INFERRED
            if is_inferred:
                inferred_count += 1
            else:
                explicit_count += 1

            segment_id = ref.segment_id
            if not is_valid_segment_id(segment_id):
                problems.append(
                    SourceRefProblem(
                        path=ref_path,
                        kind=ProblemKind.MALFORMED_SEGMENT_ID,
                        segment_id=segment_id if isinstance(segment_id, str) else None,
                        detail="segment_id is not a canonical seg_<doc>_<ordinal> identifier",
                        claim_kind=claim.kind,
                    )
                )
            elif segment_id not in allowed:
                problems.append(
                    SourceRefProblem(
                        path=ref_path,
                        kind=ProblemKind.UNKNOWN_SEGMENT,
                        segment_id=segment_id,
                        detail=(
                            "segment_id is not among the "
                            f"{len(allowed)} segments available to this project"
                        ),
                        claim_kind=claim.kind,
                    )
                )
            else:
                cited.add(segment_id)

            if is_inferred and ref.inference_reason is None and ai_generated:
                problems.append(
                    SourceRefProblem(
                        path=ref_path,
                        kind=ProblemKind.MISSING_INFERENCE_REASON,
                        segment_id=segment_id if isinstance(segment_id, str) else None,
                        detail="inferred reference gives no inference_reason",
                        claim_kind=claim.kind,
                    )
                )

    coverage = TraceabilityCoverage(
        claim_count=claim_count,
        claims_with_refs=claims_with_refs,
        claim_coverage=_ratio(claims_with_refs, claim_count),
        allowed_segment_count=len(allowed),
        cited_segment_count=len(cited),
        segment_coverage=_ratio(len(cited), len(allowed)),
    )
    return TraceabilityReport(
        ok=not problems,
        origin=origin,
        problems=tuple(problems),
        cited_segment_ids=tuple(sorted(cited)),
        explicit_count=explicit_count,
        inferred_count=inferred_count,
        coverage=coverage,
    )


def validate_claims(
    claims: Iterable[TracedClaim],
    allowed_ids: Collection[str],
    *,
    origin: Origin | str = Origin.AI_GENERATED,
    message: str = DEFAULT_VIOLATION_MESSAGE,
) -> TraceabilityReport:
    """Return the report, or raise `TraceabilityError` if the claims violate it.

    This is the gate a persistence path calls: nothing is written when it
    raises. `message` lets each caller keep its own wording — the artifact the
    reviewer is looking at is named in the error, not "artifact".
    """
    report = check_claims(claims, allowed_ids, origin=origin)
    if not report.ok:
        raise TraceabilityError(message, details=report.to_details())
    return report
