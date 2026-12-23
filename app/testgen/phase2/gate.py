"""The execution-readiness gate: one status, and why.

`Readiness` answers "how far did this case get towards automation" in the
vocabulary of the conversion. This answers the question an operator actually
asks — **what do I have to do to run it?** — and names exactly one blocker, the
most actionable one, so a screen can group fifty cases into six piles and a
person knows which pile is theirs.

The two are kept apart rather than merged. `Readiness` drives the export tier
and is what the conversion report has always said; this is derived from the same
criteria and problems and adds nothing of its own, so the two can never
disagree. Deleting this module would lose a label, never a decision.

**Deterministic, and never optimistic.** A case reaches `READY` only when the
conversion assessed it `EXECUTION_READY` *and* no blocking problem survived
*and* any authentication it needs is configured. Every other case is named by
what is missing. There is deliberately no path that promotes a case for being
nearly ready: a status is a promise that running it will test something, and
`app.testgen.phase2.readiness` documents at length what it costs to flatter
that figure.

**Precedence, and why this order.** A case can be short of several things at
once; the status names the one to act on first:

1. `UNSUPPORTED` — the engine cannot perform it. Nothing the operator supplies
   changes that, so it is reported first and never as a missing input.
2. `NEEDS_AUTH` — the case runs behind a sign-in that is not set up. It is
   second because an unauthenticated run cannot reach the screens whose
   locators and data would otherwise be judged: the other verdicts would be
   guesses about a page the browser never sees.
3. `NEEDS_LOCATOR` — an element could not be resolved, or resolved to several.
4. `NEEDS_DATA` — a step needs a value, or a value is too sensitive to export.
5. `NEEDS_REVIEW` — the evidence is insufficient or the outcome is not
   checkable. A person decides; no single input fixes it.
6. `READY`.

Pure: no database, no browser, no clock, no provider.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.testgen.phase2.problems import ConversionProblem, ProblemKind
from app.testgen.phase2.readiness import Assessment, Readiness

__all__ = [
    "AuthRequirement",
    "GateResult",
    "ReadinessStatus",
    "assess_gate",
]


class ReadinessStatus(StrEnum):
    """What an operator must do before this case can be executed."""

    #: Can be executed now.
    READY = "READY"
    #: A step needs a value, or the value it has must not be exported.
    NEEDS_DATA = "NEEDS_DATA"
    #: The case runs behind a sign-in this deployment has not set up.
    NEEDS_AUTH = "NEEDS_AUTH"
    #: An element could not be resolved reliably, or resolved to several.
    NEEDS_LOCATOR = "NEEDS_LOCATOR"
    #: The evidence is ambiguous or insufficient, or the outcome is not
    #: machine-checkable. A person decides what this case should assert.
    NEEDS_REVIEW = "NEEDS_REVIEW"
    #: The execution engine does not perform what the case describes.
    UNSUPPORTED = "UNSUPPORTED"

    @property
    def executable(self) -> bool:
        return self is ReadinessStatus.READY

    @property
    def blocks_dispatch(self) -> bool:
        """Whether this status means the case cannot be run on this host.

        **The four that block name a missing input or a missing capability.**
        No tier an operator selects supplies a session, invents a locator,
        chooses a value or teaches the engine an assertion, so a case in one of
        these states must not reach a browser however it was asked for.

        `NEEDS_REVIEW` does not block: it means the case runs and verifies less
        than it claims, which is what the exploratory tier exists to let an
        operator ask for deliberately. `READY` does not block for the obvious
        reason.
        """
        return self in {
            ReadinessStatus.NEEDS_DATA,
            ReadinessStatus.NEEDS_AUTH,
            ReadinessStatus.NEEDS_LOCATOR,
            ReadinessStatus.UNSUPPORTED,
        }


@dataclass(frozen=True)
class AuthRequirement:
    """Whether a case needs a signed-in session, and whether one is available.

    Supplied by the caller rather than inferred here, because only the caller
    knows what this deployment has configured. `profile` names the credential
    set — a `NEEDS_AUTH` that does not say *which* sign-in is missing sends an
    operator looking through every one of them.
    """

    required: bool = False
    satisfied: bool = False
    profile: str | None = None
    #: Why the case is taken to need authentication, in the words of whatever
    #: decided it. Carried into the reason so the claim is auditable.
    detail: str = ""

    @property
    def blocks(self) -> bool:
        return self.required and not self.satisfied

    def to_dict(self) -> dict[str, Any]:
        return {
            "required": self.required,
            "satisfied": self.satisfied,
            "profile": self.profile,
            "detail": self.detail,
        }


#: Problem kinds that mean "this element could not be addressed".
_LOCATOR_KINDS = frozenset(
    {
        ProblemKind.MISSING_LOCATOR,
        ProblemKind.AMBIGUOUS_LOCATOR,
        ProblemKind.INCOMPATIBLE_TARGET,
    }
)

#: Problem kinds that mean "a value is missing or unsafe to write down".
_DATA_KINDS = frozenset({ProblemKind.MISSING_VALUE, ProblemKind.SENSITIVE_TEST_DATA})

#: Problem kinds that mean "this engine does not do that".
_UNSUPPORTED_KINDS = frozenset({ProblemKind.UNSUPPORTED_ACTION, ProblemKind.UNSUPPORTED_CAPABILITY})


@dataclass(frozen=True)
class GateResult:
    """One status, the reasons for it, and the assessment it was derived from."""

    status: ReadinessStatus
    #: Why this case is not `READY`, most actionable first. Empty when it is.
    reasons: tuple[str, ...]
    #: The problem kinds that produced the status, for grouping.
    kinds: tuple[str, ...]
    #: The conversion's own classification, unchanged.
    readiness: Readiness
    auth: AuthRequirement

    @property
    def executable(self) -> bool:
        return self.status.executable

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "reasons": list(self.reasons),
            "kinds": list(self.kinds),
            "readiness": self.readiness.value,
            "auth": self.auth.to_dict(),
        }


def assess_gate(
    assessment: Assessment,
    problems: Sequence[ConversionProblem],
    *,
    auth: AuthRequirement | None = None,
) -> GateResult:
    """The status this case gets, and why.

    `problems` is every problem the conversion reported for the case, blocking
    or not: an outcome nothing can check does not stop a case *running*, and it
    is still the reason the case is not ready to be trusted.
    """
    requirement = auth or AuthRequirement()
    kinds = {problem.kind for problem in problems}
    reasons: list[str] = []

    def detail_for(wanted: frozenset[ProblemKind]) -> list[str]:
        return [
            f"{problem.kind.value}: {problem.detail}"
            for problem in problems
            if problem.kind in wanted
        ]

    # 1. The engine cannot do it. Only when that is the *whole* story: a case
    #    that also lacks a locator is reported as lacking a locator, because
    #    that is the half somebody can fix.
    unsupported = kinds & _UNSUPPORTED_KINDS
    actionable = kinds & (_LOCATOR_KINDS | _DATA_KINDS)
    if unsupported and not actionable and assessment.readiness is not Readiness.EXECUTION_READY:
        return GateResult(
            status=ReadinessStatus.UNSUPPORTED,
            reasons=tuple(detail_for(_UNSUPPORTED_KINDS)),
            kinds=tuple(sorted(kind.value for kind in unsupported)),
            readiness=assessment.readiness,
            auth=requirement,
        )

    # 2. A sign-in that is not set up. Before the locator and data verdicts,
    #    which would otherwise describe a page the browser never reaches.
    if requirement.blocks:
        named = f" ({requirement.profile})" if requirement.profile else ""
        reason = f"this case runs signed in{named} and no authenticated session is configured"
        return GateResult(
            status=ReadinessStatus.NEEDS_AUTH,
            reasons=(reason, requirement.detail) if requirement.detail else (reason,),
            kinds=("authentication_required",),
            readiness=assessment.readiness,
            auth=requirement,
        )

    # 3, 4. The two kinds of missing input, locator first: an element that
    #       cannot be addressed makes the value that would be typed into it
    #       moot.
    for status, wanted in (
        (ReadinessStatus.NEEDS_LOCATOR, _LOCATOR_KINDS),
        (ReadinessStatus.NEEDS_DATA, _DATA_KINDS),
    ):
        matched = kinds & wanted
        if matched:
            return GateResult(
                status=status,
                reasons=tuple(detail_for(wanted)),
                kinds=tuple(sorted(kind.value for kind in matched)),
                readiness=assessment.readiness,
                auth=requirement,
            )

    # 5. Ready, or a person's call.
    if assessment.readiness is Readiness.EXECUTION_READY and not any(
        problem.blocks_execution for problem in problems
    ):
        return GateResult(
            status=ReadinessStatus.READY,
            reasons=(),
            kinds=(),
            readiness=assessment.readiness,
            auth=requirement,
        )

    reasons = [criterion.detail for criterion in assessment.unmet]
    reasons.extend(
        f"{problem.kind.value}: {problem.detail}"
        for problem in problems
        if problem.kind not in (_LOCATOR_KINDS | _DATA_KINDS | _UNSUPPORTED_KINDS)
    )
    if not reasons:
        reasons = [
            (
                "the conversion did not classify this case execution-ready and "
                "named no blocking problem; a reviewer decides whether it tests "
                "anything"
            )
        ]
    return GateResult(
        status=ReadinessStatus.NEEDS_REVIEW,
        reasons=tuple(reasons),
        kinds=tuple(sorted({criterion.name for criterion in assessment.unmet})),
        readiness=assessment.readiness,
        auth=requirement,
    )
