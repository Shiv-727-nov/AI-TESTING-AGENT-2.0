"""Triage a suite's executability problems, and fix the ones that are provable.

**What already exists, and works.** `app.testgen.quality.check_quality` already
decides whether a case can be executed as written and already blocks on
`missing_test_data` and `unreproducible_precondition`.
`TestGenerationService._check_quality` already raises
`TestSuiteQualityError`, which `_is_repairable` already admits for one bounded
model repair, after which the suite is revalidated and rejected if still bad.
The lifecycle of generate → validate → repair → revalidate → persist-or-refuse
is in place. None of it is rebuilt here.

**What was missing.** Every repair cost a provider call, and one repair round
had to fix every problem across the whole suite in a single pass. A 69-case
CampusOne suite on 2026-10-24 came back with ten problems — four bare state
preconditions and six steps with no `test_data` — and did not survive it.

Some of those are decidable without a model. "This case needs a locked account"
is unreproducible as written, but the source states *how* an account becomes
locked: five consecutive failed sign-ins, BR-03. A precondition naming that
procedure is reproducible, grounded in a real segment, and derivable with no
provider call at all. This module makes that repair and triages the rest.

**Three outcomes, and the honesty of the third.**

* `DETERMINISTIC` — the source states the mechanism; it is written in, quoting
  the segment that establishes it.
* `MODEL` — a value or wording judgement. Left for the existing bounded repair.
* `ENVIRONMENT_GAP` — nothing in the source says how the state is produced, so
  no repair can be honest. A simulated upload failure is the clear case: the
  CampusOne specification requires the behaviour (CO-ASG-06) and names no
  mechanism, so what is needed is a test-environment capability, not a better
  prompt. Reported as a gap rather than papered over.

**It never invents.** No credential, no fixture name, no mock and no business
rule is synthesised. A repair quotes the source or does not happen. Values the
source does not state — a working password above all — are never filled in, and
that restriction is why `MODEL` exists as a separate outcome rather than being
folded into a deterministic guess.

Pure: no database, no provider call, no network. Bounded: one pass, and a case
is rewritten at most once per problem.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.schemas.testing import QATestCase, TestSuite
from app.testgen.environment import (
    EnvironmentContract,
    EnvironmentFact,
    extract_environment_contract,
)
from app.testgen.quality import QualityProblem, check_quality

__all__ = [
    "ExecutabilityReport",
    "RepairOutcome",
    "Resolution",
    "assess_executability",
    "repair_executability",
]

#: Problem kinds this module is allowed to act on. Everything else
#: `check_quality` reports is passed through untouched - an unreadable
#: assertion or a vague expected result is a wording judgement, and a
#: deterministic rewrite of prose is how a validator starts inventing.
_ACTIONABLE = frozenset({"unreproducible_precondition"})

#: Kinds that are a value judgement and belong to the model repair.
_MODEL_KINDS = frozenset({"missing_test_data", "unsupported_claim", "vague_result"})


class Resolution(StrEnum):
    """How one problem can be addressed."""

    #: The source states the mechanism; it can be written in with a citation.
    DETERMINISTIC = "deterministic"

    #: A value or wording the source does not state. The bounded model repair
    #: is the only honest route, and it may still fail.
    MODEL = "model"

    #: Nothing in the source says how this state is produced. No repair can be
    #: truthful; a test-environment capability has to be added.
    ENVIRONMENT_GAP = "environment_gap"


@dataclass(frozen=True)
class Triage:
    """One problem, with how it can be addressed and the evidence for that."""

    problem: QualityProblem
    resolution: Resolution
    #: The source statement licensing a deterministic repair, when there is one.
    grounded_in: EnvironmentFact | None = None
    #: What a human or a CI environment must provide, for a gap.
    required_capability: str | None = None
    #: True when the gate stopped reporting this problem as a side effect of a
    #: repair to a *different* problem, rather than because it was fixed. See
    #: `_carry_masked` for why this is tracked and never dropped.
    masked: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            **self.problem.to_dict(),
            "resolution": str(self.resolution),
            "grounded_in": self.grounded_in.segment_id if self.grounded_in else None,
            "required_capability": self.required_capability,
            "masked": self.masked,
        }


@dataclass(frozen=True)
class ExecutabilityReport:
    """What is wrong with a suite's executability, and what can be done.

    `executable` is deliberately strict: it is true only when there is nothing
    to report. A draft with known gaps is never described as executable, which
    is the one thing this report exists to prevent.
    """

    triage: tuple[Triage, ...]
    contract: EnvironmentContract

    @property
    def executable(self) -> bool:
        return not self.triage

    def of(self, resolution: Resolution) -> tuple[Triage, ...]:
        return tuple(t for t in self.triage if t.resolution is resolution)

    @property
    def gaps(self) -> tuple[Triage, ...]:
        return self.of(Resolution.ENVIRONMENT_GAP)

    def to_metrics(self) -> dict[str, Any]:
        counts: dict[str, int] = {}
        for item in self.triage:
            counts[str(item.resolution)] = counts.get(str(item.resolution), 0) + 1
        return {
            "executable": self.executable,
            "problem_count": len(self.triage),
            "by_resolution": dict(sorted(counts.items())),
            "affected_test_ids": sorted({t.problem.test_id for t in self.triage}),
            "environment_contract": self.contract.to_metrics(),
            "required_capabilities": sorted(
                {t.required_capability for t in self.gaps if t.required_capability}
            ),
        }


@dataclass(frozen=True)
class RepairOutcome:
    """The suite after deterministic repair, and what is still wrong with it.

    `suite` is the input object itself when nothing was repaired, so a caller
    that repairs nothing pays nothing and persists exactly what it had.
    """

    suite: TestSuite
    applied: tuple[Triage, ...]
    report: ExecutabilityReport

    @property
    def changed(self) -> bool:
        return bool(self.applied)

    def to_metrics(self) -> dict[str, Any]:
        return {
            "deterministic_repairs": len(self.applied),
            "repaired_test_ids": sorted({t.problem.test_id for t in self.applied}),
            **self.report.to_metrics(),
        }


def _state_phrase(detail: str) -> str | None:
    """The state a `unreproducible_precondition` detail names.

    `app.testgen.quality` formats it as ``depends on a 'X' state``, so the
    quoted span is read back rather than the rule being re-run - one place
    decides what the state is, and it is the gate.
    """
    start = detail.find("depends on a ")
    if start < 0:
        return None
    rest = detail[start + len("depends on a ") :]
    if not rest.startswith(("'", '"')):
        return None
    quote = rest[0]
    end = rest.find(quote, 1)
    return rest[1:end] if end > 1 else None


def _case_index(path: str) -> int | None:
    """The `qa[N]` index a problem path carries."""
    if not path.startswith("qa["):
        return None
    close = path.find("]")
    try:
        return int(path[3:close])
    except (ValueError, IndexError):
        return None


def _triage_one(problem: QualityProblem, contract: EnvironmentContract) -> Triage:
    if problem.kind in _MODEL_KINDS:
        return Triage(problem, Resolution.MODEL)
    if problem.kind not in _ACTIONABLE:
        return Triage(problem, Resolution.MODEL)

    state = _state_phrase(problem.detail)
    if state is None:
        # The gate said a state is unreproducible but this module could not read
        # which one. Handing it to the model is right: it can read the prose.
        return Triage(problem, Resolution.MODEL)

    # A rule the test can *drive* the state to beats a seeded fixture: it needs
    # no environment capability at all, only steps the case performs itself.
    if fact := contract.threshold_for(state):
        return Triage(problem, Resolution.DETERMINISTIC, grounded_in=fact)
    if fact := contract.simulation_for(state):
        return Triage(problem, Resolution.DETERMINISTIC, grounded_in=fact)
    if fact := contract.provisioning_for(state):
        return Triage(problem, Resolution.DETERMINISTIC, grounded_in=fact)

    return Triage(
        problem,
        Resolution.ENVIRONMENT_GAP,
        required_capability=(
            f"a documented way to establish the {state!r} state: a seed or "
            "fixture, a configuration switch, an admin/test API route, or a "
            "fault-injection or network-interception hook. The source states "
            "neither the state's precondition nor a mechanism for it, so no "
            "repair can name one truthfully."
        ),
    )


def assess_executability(
    suite: TestSuite,
    segments: Sequence[Any],
    *,
    cited_text: Any | None = None,
    contract: EnvironmentContract | None = None,
) -> ExecutabilityReport:
    """Triage every blocking executability problem in `suite`.

    The problems come from `check_quality`, unchanged: this adds a routing
    decision per problem and never a verdict of its own. A suite the gate does
    not fault produces an empty report, and `executable` is true only then.
    """
    contract = contract if contract is not None else extract_environment_contract(segments)
    problems = check_quality(suite, cited_text, require_completeness=True)
    return ExecutabilityReport(
        triage=tuple(_triage_one(p, contract) for p in problems),
        contract=contract,
    )


def _repaired_precondition(original: str, state: str, fact: EnvironmentFact) -> str:
    """`original`, with the source's own mechanism appended and cited.

    The original text is kept whole rather than replaced. It carries the
    author's intent, the gate's complaint is that it says nothing about *how*,
    and appending answers that without discarding anything a reviewer approved.

    The verb is chosen to match the kind of fact, and both branches include a
    word `quality._SETUP_MECHANISMS` recognises - not to game the gate, but
    because that vocabulary is exactly the set of things that count as a
    mechanism, so a repair that satisfies it is a repair that named one.
    """
    if fact.kind == "threshold":
        return (
            f"{original.rstrip('. ')}. Trigger this state in the test itself "
            f"against a seeded test account, following the source rule: "
            f'"{fact.quote}" ({fact.segment_id}).'
        )
    if fact.kind == "simulation":
        return (
            f"{original.rstrip('. ')}. Produce this state with the simulation "
            f'the source documents: "{fact.quote}" ({fact.segment_id}).'
        )
    return (
        f"{original.rstrip('. ')}. Use the seeded test data the environment "
        f'provides: "{fact.quote}" ({fact.segment_id}).'
    )


def _new_precondition(state: str, fact: EnvironmentFact) -> str:
    """A precondition for a case that had none, stating only what the source says."""
    if fact.kind == "threshold":
        return (
            f"Establish the {state} state in the test itself against a seeded "
            f'test account, following the source rule: "{fact.quote}" '
            f"({fact.segment_id})."
        )
    if fact.kind == "simulation":
        return (
            f"Produce the {state} state with the simulation the source "
            f'documents: "{fact.quote}" ({fact.segment_id}).'
        )
    return (
        f"Use the seeded test data the environment provides for the {state} "
        f'state: "{fact.quote}" ({fact.segment_id}).'
    )


def _carry_masked(
    before: ExecutabilityReport, after: ExecutabilityReport, applied: Sequence[Triage]
) -> tuple[Triage, ...]:
    """Problems the gate stopped reporting without anything having fixed them.

    **The trap this closes.** `quality._case_supplies_a_value_elsewhere` treats
    *any* precondition as evidence that the case defines its inputs somewhere -
    the code checks only that the list is non-empty. So writing a precondition
    to repair an unreproducible state silently suppresses every
    `missing_test_data` problem in the same case, and a naive repair would have
    turned six of the ten reported CampusOne problems into nothing at all while
    the steps still carried no values.

    A suite must never be reported executable for that reason, so any problem
    that was present before, was not itself repaired, and is absent afterwards
    is carried forward marked `masked`. The gate is left exactly as it is: this
    changes what the *report* says, not what the gate decides.
    """
    repaired = {(t.problem.path, t.problem.kind) for t in applied}
    still_there = {(t.problem.path, t.problem.kind) for t in after.triage}
    return tuple(
        Triage(
            problem=item.problem,
            resolution=item.resolution,
            grounded_in=item.grounded_in,
            required_capability=item.required_capability,
            masked=True,
        )
        for item in before.triage
        if (item.problem.path, item.problem.kind) not in repaired
        and (item.problem.path, item.problem.kind) not in still_there
    )


def repair_executability(
    suite: TestSuite,
    segments: Sequence[Any],
    *,
    cited_text: Any | None = None,
) -> RepairOutcome:
    """Apply every deterministic repair, then re-assess.

    One pass. A repair is applied only where `assess_executability` found a
    source statement licensing it, and the result is **revalidated by the same
    gate** rather than assumed to have worked - a repair that does not satisfy
    `check_quality` reappears in the returned report, which is what keeps this
    from quietly marking a suite executable.

    Makes no provider call and consumes no budget, so it cannot be the reason a
    run exceeds a ceiling.
    """
    contract = extract_environment_contract(segments)
    before = assess_executability(suite, segments, cited_text=cited_text, contract=contract)
    actionable = [t for t in before.triage if t.resolution is Resolution.DETERMINISTIC]
    if not actionable:
        return RepairOutcome(suite=suite, applied=(), report=before)

    # Group by case so one case is rebuilt once however many of its
    # preconditions are repaired.
    by_index: dict[int, list[Triage]] = {}
    for item in actionable:
        index = _case_index(item.problem.path)
        if index is not None and 0 <= index < len(suite.qa):
            by_index.setdefault(index, []).append(item)

    cases: list[QATestCase] = list(suite.qa)
    applied: list[Triage] = []
    for index, items in by_index.items():
        case = cases[index]
        preconditions = list(case.preconditions)
        for item in items:
            state = _state_phrase(item.problem.detail)
            fact = item.grounded_in
            if state is None or fact is None:  # pragma: no cover - triage set both
                continue
            if not preconditions:
                # The reported CampusOne cases had **no** preconditions at all:
                # `quality._qa_case_problems` reads the case *title* too, so a
                # case titled "Locked account rejects a sign-in" is state
                # dependent with an empty `preconditions` list. Writing the
                # entry is then the repair, and it is still grounded - the text
                # quotes the source and invents nothing.
                preconditions = [_new_precondition(state, fact)]
                applied.append(item)
                continue
            # The precondition that names the state, or the first one: the gate
            # reports the problem against the list, not against an entry.
            target = next(
                (i for i, text in enumerate(preconditions) if state.casefold() in text.casefold()),
                0,
            )
            preconditions[target] = _repaired_precondition(preconditions[target], state, fact)
            applied.append(item)
        cases[index] = case.model_copy(update={"preconditions": preconditions})

    if not applied:
        return RepairOutcome(suite=suite, applied=(), report=before)

    repaired = suite.model_copy(update={"qa": cases})
    after = assess_executability(repaired, segments, cited_text=cited_text, contract=contract)
    masked = _carry_masked(before, after, applied)
    return RepairOutcome(
        suite=repaired,
        applied=tuple(applied),
        report=ExecutabilityReport(triage=after.triage + masked, contract=contract),
    )
