"""Phase 2 export: approved canonical test cases -> an execution artifact (M7).

**Additive and read-only.** Nothing here mutates a suite, a flow or a segment,
nothing persists, and nothing calls a provider: `convert_suite` is a pure
function of its arguments, so the same inputs always produce byte-identical
output. The Phase 1 contracts — `app.schemas.testing.TestSuite`, the review and
approval workflow, traceability and the workbook export — are untouched. The
canonical cases remain the authoritative statement of intent; this package
derives a second artifact from them and says what it could not express.

**Five layers, five modules.** The order is the order a case travels:

1. `intent` — what a canonical case *means*: an `Operation` per step and an
   `OutcomeReading` for its expected result. Reads English, knows no runner.
2. `capabilities` — what a target runner can express: a `RunnerProfile`
   declaring which operations and claims it performs, under what names, and
   what each needs to be meaningful. The only module that knows a runner.
3. `evidence` — what the approved artifacts know: URLs, controls and
   destinations, each returned with the segments that carry it, or not at all.
4. `readiness` — whether the converted case can verify its objective, against
   named criteria, with the classification a function of them.
5. `report` (with `artifact` and `problems`) — the runner payload, which tier
   exports it, and the diagnostics that account for every canonical case.

`convert` joins them and owns no vocabulary of its own.

**The four distinctions this package exists to keep.** Structural validity,
successful conversion, automation readiness and successful execution are
different questions, and conflating them is what made an earlier version of
this exporter report fifteen findings beside an empty array:

* `ConversionStatus` — how much of the case could be *mapped*.
* `Readiness` — whether the mapping can *verify the case's objective*.
* `ExportTier` — which cases an export *asks for*; execution-ready by default,
  exploratory on request, never anything else.
* execution — not decided here at all. A locator resolved from evidence is a
  claim about the recording, not about the live application. Nothing in this
  package can tell you a selector still matches; only running it can.

**Targeting another runner** is a `RunnerProfile`, passed to `convert_suite`.
An operation a profile does not list becomes an explicit capability gap in the
report; it is never approximated with a different operation.
"""

from app.testgen.phase2.artifact import Phase2Case, Phase2Expectation, Phase2Step
from app.testgen.phase2.capabilities import (
    PLAYWRIGHT_RUNNER,
    ClaimSupport,
    LocatorSyntax,
    OperationSupport,
    RunnerProfile,
)
from app.testgen.phase2.convert import FallbackTarget, convert_suite
from app.testgen.phase2.evidence import ELEMENT_ROLES, EvidenceIndex, Locator, LocatorIndex
from app.testgen.phase2.intent import Claim, Operation, read_outcome
from app.testgen.phase2.problems import REDACTED, ConversionProblem, ProblemKind
from app.testgen.phase2.readiness import Assessment, Criterion, Readiness
from app.testgen.phase2.report import (
    ASSUMPTIONS,
    CaseOutcome,
    ConversionReport,
    ConversionStatus,
    ExportTier,
)

#: Where the contract this package targets was read from, served with the
#: report so an operator can tell which runner revision an artifact was built
#: for. Kept at the package root because that is where it has always been.
RUNNER_CONTRACT = PLAYWRIGHT_RUNNER.contract_source

__all__ = [
    "ASSUMPTIONS",
    "ELEMENT_ROLES",
    "PLAYWRIGHT_RUNNER",
    "REDACTED",
    "RUNNER_CONTRACT",
    "Assessment",
    "CaseOutcome",
    "Claim",
    "ClaimSupport",
    "ConversionProblem",
    "ConversionReport",
    "ConversionStatus",
    "Criterion",
    "EvidenceIndex",
    "ExportTier",
    "FallbackTarget",
    "Locator",
    "LocatorIndex",
    "LocatorSyntax",
    "Operation",
    "OperationSupport",
    "Phase2Case",
    "Phase2Expectation",
    "Phase2Step",
    "ProblemKind",
    "Readiness",
    "RunnerProfile",
    "convert_suite",
    "read_outcome",
]
