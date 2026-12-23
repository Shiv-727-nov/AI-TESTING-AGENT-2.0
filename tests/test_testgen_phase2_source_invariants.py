"""The same application, two pipelines: properties that must hold for both.

`tests/test_testgen_phase2_invariants.py` generates applications and asserts the
conversion is faithful for a suite nobody has seen. It generates **walkthrough**
captures only, and that is the gap this file closes: every readiness fix made
for ParcelPilot was made against a document-sourced project, and the risk a
generated corpus cannot see is a fix for one pipeline quietly costing the other.

So `twin()` builds one generated application **twice** - once as a Playwright
capture, once as a written specification of the same screens, controls and
URLs - and the assertions below come in pairs. Either both pipelines hold a
property or the test names which one does not.

**What is parametrised, and why those axes.** Each was a real source of defects:

* **element types** - over every key of `ELEMENT_ROLES`, and over the container
  and display types the table deliberately omits. A numeric field was
  unlocatable purely for being spelled `numeric_input`, so the protection has
  to be "every spelling in the table resolves", not a hand-picked sample.
* **action families** - over every `Operation`. "Double-click" was reported as
  a verb nobody could read when the truth was that the runner has no such
  action; an operation must never vanish without a diagnosis naming the right
  stage.
* **assertions** - over every `Claim`. An expected result that maps to nothing
  must be reported, not dropped.
* **prerequisites** - satisfied, unsatisfiable, and absent.
* **source modality** - the axis this file exists for.

**The strongest property here** is the last section's: a case the document
pipeline converts must convert from the capture of the same application too.
A capture records everything the specification states and adds roles, so a
conversion that can do less with more evidence has lost something - which is
exactly the shape of a regression one pipeline inflicts on the other.

Offline: generated flows, segments and suites. No provider, no database, no
browser, no network.
"""

from __future__ import annotations

import json
import random
from dataclasses import dataclass
from typing import Any

import pytest

from app.evidence.modality import EvidenceModality
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import (
    PLAYWRIGHT_RUNNER,
    ConversionStatus,
    ExportTier,
    Operation,
    Readiness,
    convert_suite,
)
from app.testgen.phase2.evidence import ELEMENT_ROLES
from app.testgen.phase2.intent import Claim
from app.testgen.phase2.problems import (
    CasePart,
    LimitationCategory,
    ProblemKind,
    ResponsibleStage,
)

#: Seeds, each a different generated application. Fixed so a failure is
#: reproducible, plural so one lucky shape proves nothing.
SEEDS = [1, 2, 3, 5, 8, 13, 21]

#: Deliberately unlike either sample corpus: a logistics vocabulary, mixed
#: punctuation and a non-ASCII label, because the next project is neither a
#: shop demo nor ParcelPilot.
SCREENS = ["home", "quote", "dispatch.html", "manifest", "settings.v2"]
LABELS = [
    "Tracking number",
    "Service level",
    "Collect on:",
    "Request quote",
    "Dispatch window",
    "Référence",
    "Declared value",
]

#: Every type the role table maps. Over all of them, not a sample: the class of
#: defect is "a spelling the table has not been taught".
MAPPED_TYPES = sorted(ELEMENT_ROLES)

#: Types a document reconstruction writes that the table deliberately omits. A
#: locator here would resolve to the wrapper rather than to the thing the case
#: means - a step that runs and tests something else. See
#: `tests/test_testgen_readiness_hardening.py`.
UNMAPPED_TYPES = [
    "list",
    "checklist",
    "timeline",
    "status_indicator",
    "display",
    "text_display",
    "form_section",
    "fieldset",
]

HOST = "https://parcel.example.test"


def url_of(screen: str) -> str:
    return f"{HOST}/" if screen == "home" else f"{HOST}/{screen}"


# --- the twin: one application, two kinds of evidence -------------------------


@dataclass(frozen=True)
class Source:
    """One pipeline's view of the generated application."""

    name: str
    segments: list[SourceSegment]
    #: Whether this evidence is a recording. The expected answer for every
    #: modality assertion below, rather than a literal repeated per test.
    observed: bool


@dataclass(frozen=True)
class Twin:
    """The same screens and controls, as a capture and as a specification."""

    flow: Flow
    suite: TestSuite
    walkthrough: Source
    document: Source

    @property
    def sources(self) -> tuple[Source, Source]:
        return (self.walkthrough, self.document)


def _ref(index: int) -> dict[str, Any]:
    return {"segment_id": f"seg_twin001_{index:04d}", "confidence": "explicit"}


def _walkthrough_segments(screens: dict[str, list[str]]) -> list[SourceSegment]:
    """What `app.ingestion.adapters.walkthrough` writes: observations."""
    return [
        SourceSegment.model_validate(
            {
                "segment_id": f"seg_twin001_{index:04d}",
                "text": f'Screen "{screen}" at {url_of(screen)}. ' + ", ".join(labels),
                "source_type": "html",
                "ordinal": index,
                "metadata": {
                    "input_format": "walkthrough",
                    "observation_kind": "screen",
                    "observation_index": index,
                    "url": url_of(screen),
                    "screen_key": screen,
                    "controls": [{"role": "textbox", "name": label} for label in labels],
                },
            }
        )
        for index, (screen, labels) in enumerate(screens.items())
    ]


def _document_segments(screens: dict[str, list[str]]) -> list[SourceSegment]:
    """What a PDF or specification adapter writes: prose, and no observations.

    Same facts, same segment ids, same order - so a difference in the
    conversion is a difference in the *kind* of evidence and nothing else.
    """
    return [
        SourceSegment.model_validate(
            {
                "segment_id": f"seg_twin001_{index:04d}",
                "text": (
                    f"The {screen} page at {url_of(screen)} provides the "
                    f"following fields: {', '.join(labels)}. The operator "
                    "completes them before continuing."
                ),
                "source_type": "pdf",
                "ordinal": index,
                "metadata": {"input_format": "document", "page": index + 1},
            }
        )
        for index, (screen, labels) in enumerate(screens.items())
    ]


def _flow(screens: dict[str, list[str]], element_type: str) -> Flow:
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "ParcelTwin",
            "source_refs": [_ref(0)],
            "screens": [
                {
                    "screen_id": screen,
                    "name": screen.title(),
                    "source_refs": [_ref(index)],
                    "elements": [
                        {
                            "element_id": f"el-{index}-{position}",
                            "label": label,
                            "element_type": element_type,
                            "source_refs": [_ref(index)],
                        }
                        for position, label in enumerate(labels)
                    ],
                }
                for index, (screen, labels) in enumerate(screens.items())
            ],
        }
    )


def _suite(cases: list[dict[str, Any]]) -> TestSuite:
    return TestSuite.model_validate(
        {
            "qa": cases,
            "developer": [
                {
                    "test_id": "UT-001",
                    "title": "a unit test",
                    "component": "core",
                    "function_under_test": "run",
                    "framework": "pytest",
                    "assertions": ["returns"],
                    "source_refs": [_ref(0)],
                }
            ],
        }
    )


def twin(
    seed: int,
    *,
    size: int = 6,
    element_type: str = "text_input",
    verbs: tuple[str, ...] = ("Click", "Enter", "Select", "Open"),
    outcome: str | None = None,
    preconditions: list[str] | None = None,
) -> Twin:
    """One generated application, built both ways.

    Everything but the evidence kind is shared, which is what makes the paired
    assertions below a comparison rather than two unrelated runs.
    """
    rng = random.Random(seed)
    screens = {
        screen: rng.sample(LABELS, rng.randint(1, 4))
        for screen in rng.sample(SCREENS, rng.randint(1, 3))
    }
    flow = _flow(screens, element_type)

    cases: list[dict[str, Any]] = []
    for number in range(size):
        screen = rng.choice(list(screens))
        index = list(screens).index(screen)
        labels = screens[screen]
        cases.append(
            {
                "test_id": f"QA-TWIN-{number:03d}",
                "title": f"generated twin case {number}",
                "category": rng.choice(["positive", "negative", "validation"]),
                "screen_id": screen,
                "preconditions": [] if preconditions is None else list(preconditions),
                "steps": [
                    {
                        "step_number": position + 1,
                        "action": f"{rng.choice(verbs)} the {label}",
                        "target": f"el-{index}-{labels.index(label)}",
                        "test_data": "PP-100" if rng.random() < 0.5 else None,
                    }
                    for position, label in enumerate(
                        rng.sample(labels, rng.randint(1, len(labels)))
                    )
                ],
                "expected_result": outcome
                or rng.choice(
                    [
                        f"The user is redirected to {url_of(screen)}",
                        f"The page shows 'Saved {screen}'",
                        "The operation completes successfully",
                        "No alert is shown",
                    ]
                ),
                "priority": rng.choice(["critical", "high", "medium"]),
                "source_refs": [_ref(index)],
            }
        )

    return Twin(
        flow=flow,
        suite=_suite(cases),
        walkthrough=Source("walkthrough", _walkthrough_segments(screens), observed=True),
        document=Source("document", _document_segments(screens), observed=False),
    )


def convert_from(pair: Twin, source: Source) -> Any:
    return convert_suite(pair.suite, pair.flow, source.segments)


def modality_of_case(report: Any, test_id: str) -> dict[str, Any] | None:
    outcome = next(o for o in report.outcomes if o.test_id == test_id)
    if outcome.case is None:
        return None
    return outcome.to_dict(ExportTier.EXECUTION_READY)["evidence"]["modality"]


# --- 1. both pipelines account for every case ---------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_both_pipelines_report_every_case_exactly_once(seed: int) -> None:
    """Accounting is a property of the conversion, not of the evidence kind.

    A pipeline that silently drops a case it cannot read would make every
    readiness percentage below meaningless, so this is asserted first and for
    both sources.
    """
    pair = twin(seed)
    expected = [c.test_id for c in pair.suite.qa]

    for source in pair.sources:
        report = convert_from(pair, source)
        assert [o.test_id for o in report.outcomes] == expected, source.name


@pytest.mark.parametrize("seed", SEEDS)
def test_both_pipelines_are_deterministic(seed: int) -> None:
    """Byte-identical output from identical inputs, whichever source."""
    pair = twin(seed)
    for source in pair.sources:
        first = json.dumps(convert_from(pair, source).to_dict(), sort_keys=True)
        second = json.dumps(convert_from(pair, source).to_dict(), sort_keys=True)
        assert first == second, source.name


@pytest.mark.parametrize("seed", SEEDS)
def test_both_pipelines_give_every_blocked_case_a_stated_cause(seed: int) -> None:
    """No case may be unexportable for an unstated reason.

    The §3 contract, asserted over generated material rather than one suite: a
    case kept out of every tier carries at least one blocking problem, and that
    problem names a stage and a limitation a reader can act on.
    """
    pair = twin(seed)
    for source in pair.sources:
        report = convert_from(pair, source)
        for outcome in report.outcomes:
            if outcome.export_tier is not None:
                continue
            blocking = [p for p in outcome.problems if p.blocks_execution]
            assert blocking, f"{source.name}/{outcome.test_id} blocked with no reason"
            for problem in blocking:
                assert problem.responsible_stage in set(ResponsibleStage)
                assert problem.limitation in set(LimitationCategory)
                assert problem.part in set(CasePart)
                assert problem.detail.strip()


# --- 2. the modality is honest in both ----------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_a_document_pipeline_never_claims_a_browser_observed_anything(
    seed: int,
) -> None:
    """The §1 invariant, over generated material and every part of every case.

    A locator inferred from a specification must never be representable as a
    DOM-observed one, and that has to hold for the url, every step and every
    assertion of every case - not only the one shape a unit test picks.
    """
    pair = twin(seed)
    report = convert_from(pair, pair.document)

    for outcome in report.outcomes:
        block = modality_of_case(report, outcome.test_id)
        if block is None:
            continue
        values = [block["url"], block["case"], *block["steps"], *block["expected"]]
        assert EvidenceModality.BROWSER_OBSERVED.value not in values, outcome.test_id


@pytest.mark.parametrize("seed", SEEDS)
def test_a_walkthrough_pipeline_reports_its_recorded_targets_as_observed(
    seed: int,
) -> None:
    """The positive half, or the invariant above would pass by saying nothing.

    If the capture's own locators also read as `inferred`, the axis would be
    uniformly pessimistic and would carry no information at all.
    """
    pair = twin(seed)
    report = convert_from(pair, pair.walkthrough)

    observed = [
        value
        for outcome in report.outcomes
        if (block := modality_of_case(report, outcome.test_id))
        for value in block["steps"]
    ]
    assert observed, "the fixture must convert something, or nothing is compared"
    assert EvidenceModality.BROWSER_OBSERVED.value in observed


@pytest.mark.parametrize("seed", SEEDS)
def test_the_modality_block_shapes_match_between_the_pipelines(seed: int) -> None:
    """Same keys, same lengths, different answers.

    A report whose structure depended on the source kind would make the two
    incomparable, which is how a fix for one pipeline goes unnoticed in the
    other.
    """
    pair = twin(seed)
    reports = {s.name: convert_from(pair, s) for s in pair.sources}

    for outcome in reports["walkthrough"].outcomes:
        left = modality_of_case(reports["walkthrough"], outcome.test_id)
        right = modality_of_case(reports["document"], outcome.test_id)
        if left is None or right is None:
            continue
        assert set(left) == set(right)
        assert len(left["steps"]) == len(right["steps"]), outcome.test_id


# --- 3. every element type in the table resolves ------------------------------


@pytest.mark.parametrize("element_type", MAPPED_TYPES)
def test_every_mapped_element_type_resolves_from_either_source(
    element_type: str,
) -> None:
    """All 35 spellings, not a sample.

    The defect was `numeric_input` versus `number_input` - one spelling the
    table had not been taught, and sixteen cases blocked for it. The protection
    that generalises is "every key in the table forms a target", because that
    is the property a new key has to satisfy to be worth adding.
    """
    pair = twin(1, size=2, element_type=element_type, verbs=("Click",))

    for source in pair.sources:
        report = convert_from(pair, source)
        converted = [o for o in report.outcomes if o.case is not None]
        assert converted, f"{element_type} via {source.name} resolved nothing"
        for outcome in converted:
            for step in outcome.case.steps[1:]:
                assert step.selector, f"{element_type}: a step with no target"


@pytest.mark.parametrize("element_type", UNMAPPED_TYPES)
def test_an_unmapped_element_type_invents_nothing_from_a_document(
    element_type: str,
) -> None:
    """The boundary, where a document is all there is.

    A locator built from the declared type alone would resolve to the wrapper
    rather than to the thing the case means. With no recorded role there is
    nothing else to go on, so the case stays blocked, the label never appears
    in a selector, and the diagnosis says it is the reconstruction's to fix.
    """
    assert element_type not in ELEMENT_ROLES
    pair = twin(1, size=2, element_type=element_type, verbs=("Click",))
    report = convert_from(pair, pair.document)

    payload = json.dumps([c.to_dict() for c in report.selected(ExportTier.WITH_EXPLORATORY)])
    for label in LABELS:
        assert f'name="{label}"' not in payload, f"{element_type}: invented a locator"
    missing = [p for p in report.problems if p.kind is ProblemKind.MISSING_LOCATOR]
    assert missing, f"{element_type}: blocked with no locator problem"
    assert all(p.responsible_stage is ResponsibleStage.FLOW_RECONSTRUCTION for p in missing), (
        "the flow named it; its kind is the obstacle"
    )


@pytest.mark.parametrize("element_type", UNMAPPED_TYPES)
def test_an_unmapped_element_type_still_resolves_when_a_browser_recorded_it(
    element_type: str,
) -> None:
    """And here the two pipelines *must* differ, which is worth asserting.

    `ELEMENT_ROLES` exists only to answer "what role does a control of this
    declared type have" when nothing recorded one. A capture did record one, so
    the declared type is beside the point and the case runs: a `list` the
    reconstruction named is a `textbox` the browser answered to, and the
    observation wins.

    The symmetry is the test. If this resolved from a document too it would be
    the invented locator the test above forbids; if it failed here the role
    table would be overriding an observation, which is the wrong way round.
    """
    pair = twin(1, size=2, element_type=element_type, verbs=("Click",))
    report = convert_from(pair, pair.walkthrough)

    converted = [o for o in report.outcomes if o.case is not None]
    assert converted, f"{element_type}: an observed control did not resolve"
    for outcome in converted:
        for step in outcome.case.steps[1:]:
            assert step.selector
    block = modality_of_case(report, converted[0].test_id)
    assert block is not None
    assert EvidenceModality.BROWSER_OBSERVED.value in block["steps"], (
        "and it is reported as what it is"
    )


def test_the_two_type_lists_do_not_overlap() -> None:
    """A type cannot be both mapped and deliberately unmapped.

    Guards the pair of lists above against the drift that would make one of
    them vacuous - which is what happened when the container types were added
    to `ELEMENT_ROLES` and then reverted.
    """
    assert not set(MAPPED_TYPES) & set(UNMAPPED_TYPES)


# --- 4. every action family is either performed or diagnosed ------------------

#: A phrasing per operation, so the family is reached through the real verb
#: dictionary rather than by constructing an `Operation` directly.
PHRASINGS: dict[Operation, str] = {
    Operation.CLICK: "Click the {label}",
    Operation.ENTER_TEXT: "Enter the {label}",
    Operation.CHOOSE_OPTION: "Select the {label}",
    Operation.NAVIGATE: "Open the {label}",
    Operation.PRESS_KEY: "Press the {label}",
    Operation.HOVER: "Hover over the {label}",
    Operation.SCROLL: "Scroll to the {label}",
    Operation.WAIT: "Wait for the {label}",
    Operation.INSPECT: "Verify the {label}",
    Operation.DOUBLE_CLICK: "Double-click the {label}",
}


def test_every_operation_has_a_phrasing_this_file_exercises() -> None:
    """A new operation cannot be added without being covered here."""
    assert set(PHRASINGS) == set(Operation)


@pytest.mark.parametrize("operation", list(Operation))
def test_an_operation_either_converts_or_is_diagnosed_in_both_pipelines(
    operation: Operation,
) -> None:
    """No action family may vanish silently, whichever the source.

    The double-click finding, generalised. It read perfectly and the runner had
    no such action, so reporting it as an unreadable verb pointed at the
    generator - which had written a clear step. Either a step is produced, or a
    problem names the stage that owes the fix.
    """
    performs = operation in PLAYWRIGHT_RUNNER.operations
    pair = twin(2, size=2, verbs=("Click",), outcome="The page shows 'Saved'")
    # Rebuild the steps with this one phrasing, keeping everything else.
    payload = pair.suite.model_dump()
    for entry in payload["qa"]:
        for step in entry["steps"]:
            step["action"] = PHRASINGS[operation].format(label="Tracking number")
            step["test_data"] = "PP-100"
    suite = TestSuite.model_validate(payload)

    for source in pair.sources:
        report = convert_suite(suite, pair.flow, source.segments)
        converted = [o for o in report.outcomes if o.case is not None]
        if performs and converted:
            continue
        kinds = {p.kind for p in report.problems}
        assert kinds, f"{operation.value} via {source.name}: neither converted nor reported"
        if not performs:
            assert ProblemKind.UNSUPPORTED_CAPABILITY in kinds, operation.value
            unsupported = [
                p for p in report.problems if p.kind is ProblemKind.UNSUPPORTED_CAPABILITY
            ]
            assert all(
                p.responsible_stage is ResponsibleStage.RUNNER_CAPABILITY for p in unsupported
            ), "an operation this runner lacks is the runner's gap, not the generator's"


def test_an_operation_the_runner_lacks_is_never_degraded_to_a_neighbour() -> None:
    """A double-click must not quietly become a click.

    A test that clicks where the case says double-click passes while checking
    something the case did not ask for, which is worse than one that does not
    run.
    """
    assert Operation.DOUBLE_CLICK not in PLAYWRIGHT_RUNNER.operations
    pair = twin(3, size=1)
    payload = pair.suite.model_dump()
    for entry in payload["qa"]:
        entry["steps"] = [
            {
                "step_number": 1,
                "action": "Double-click the Tracking number",
                "target": entry["steps"][0]["target"],
            }
        ]
    suite = TestSuite.model_validate(payload)

    for source in pair.sources:
        report = convert_suite(suite, pair.flow, source.segments)
        for outcome in report.outcomes:
            actions = [s.action for s in outcome.case.steps] if outcome.case else []
            assert "click" not in actions, source.name


# --- 5. every assertion the runner supports is reachable ----------------------

#: One expected-result phrasing per claim, again routed through the real
#: outcome reader.
OUTCOMES: dict[Claim, str] = {
    Claim.TEXT_PRESENT: "The page shows 'Saved'",
    Claim.TEXT_ABSENT: "The text 'Saved' is not shown",
    Claim.TEXT_EQUALS: "The 'Tracking number' reads exactly 'Saved'",
    Claim.TITLE_CONTAINS: "The page title contains 'Quote'",
    Claim.TITLE_EQUALS: "The page title is exactly 'Quote'",
    Claim.ELEMENT_VISIBLE: "The 'Tracking number' is visible",
    Claim.ELEMENT_HIDDEN: "The 'Tracking number' is not visible",
    Claim.ELEMENT_ATTACHED: "The 'Tracking number' is present in the DOM",
    Claim.ELEMENT_DETACHED: "The 'Tracking number' is removed from the DOM",
    # The state claims the vocabulary gained. Each phrasing is one a case
    # really writes, and each is a claim the `local` engine cannot check - so
    # these exercise the *reported gap* half of this test as well as the
    # expressed half, which is the point of asserting the disjunction.
    Claim.ELEMENT_CHECKED: "The 'Tracking number' is in a checked state",
    Claim.ELEMENT_UNCHECKED: "The 'Tracking number' is not checked",
    Claim.ELEMENT_ENABLED: "The 'Tracking number' is enabled",
    Claim.ELEMENT_DISABLED: "The 'Tracking number' is disabled",
    Claim.ELEMENT_FOCUSED: "The 'Tracking number' has keyboard focus",
    Claim.ELEMENT_COUNT: "Exactly 3 'Tracking number' rows are listed",
    Claim.INPUT_VALUE: "The 'Tracking number' holds the value 'TRK-1'",
    Claim.SELECTED_OPTION: "The selected option is 'Express'",
    Claim.LOCATION_CONTAINS: f"The user is redirected to {HOST}/quote",
    Claim.LOCATION_EXCLUDES: f"The user is not redirected to {HOST}/manifest",
    Claim.LOCATION_EQUALS: f"The URL is exactly {HOST}/quote",
    Claim.NO_DIALOG: "No alert is shown",
}


def test_every_claim_has_a_phrasing_this_file_exercises() -> None:
    """A new claim cannot be added without being covered here."""
    assert set(OUTCOMES) == set(Claim)


@pytest.mark.parametrize("claim", list(Claim))
def test_an_expected_result_either_becomes_an_assertion_or_is_reported(
    claim: Claim,
) -> None:
    """An outcome that maps to nothing is a reported gap, never a dropped one.

    And it never blocks: an unexpressible outcome leaves a case that still runs
    and still does what its steps say, with a verification gap a human owes.
    That split is the one `blocks_execution` exists for.
    """
    pair = twin(5, size=2, verbs=("Click",), outcome=OUTCOMES[claim])

    for source in pair.sources:
        report = convert_from(pair, source)
        expressed = any(o.case is not None and o.case.expected for o in report.outcomes)
        unmappable = [
            p
            for p in report.problems
            if p.kind
            in {
                ProblemKind.UNMAPPABLE_EXPECTED_RESULT,
                ProblemKind.UNSUPPORTED_CAPABILITY,
            }
        ]
        assert expressed or unmappable, f"{claim.value} via {source.name}: silent"
        for problem in unmappable:
            if problem.part in {CasePart.ASSERTIONS, CasePart.EXPECTED_RESULT}:
                assert not problem.blocks_execution, (
                    "a verification gap must not stop the case running"
                )


@pytest.mark.parametrize("seed", SEEDS)
def test_an_execution_ready_case_verifies_something_in_both_pipelines(
    seed: int,
) -> None:
    """A case that checks nothing cannot fail, so it is not ready in either."""
    pair = twin(seed)
    for source in pair.sources:
        report = convert_from(pair, source)
        for outcome in report.outcomes:
            if outcome.readiness is not Readiness.EXECUTION_READY:
                continue
            assert outcome.case is not None
            assert outcome.case.expected, f"{source.name}/{outcome.test_id}"


# --- 6. prerequisites ---------------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_a_precondition_naming_where_the_case_starts_is_satisfied(seed: int) -> None:
    """The one kind the conversion can discharge, in both pipelines.

    Decided against the evidence rather than by reading the sentence for
    intent: the precondition names the place the case already starts.
    """
    pair = twin(seed, size=2, verbs=("Click",))
    screen = pair.suite.qa[0].screen_id
    payload = pair.suite.model_dump()
    for entry in payload["qa"]:
        entry["screen_id"] = screen
        entry["preconditions"] = [f"The operator is on {url_of(screen)}"]
    suite = TestSuite.model_validate(payload)

    for source in pair.sources:
        report = convert_suite(suite, pair.flow, source.segments)
        unsatisfied = [p for p in report.problems if p.kind is ProblemKind.UNSATISFIED_PREREQUISITE]
        assert unsatisfied == [], f"{source.name}: {[p.detail for p in unsatisfied]}"


@pytest.mark.parametrize(
    "precondition",
    [
        "A dispatch account already exists with seeded parcels",
        "The operator holds an administrator role",
        "Three manifests are present in the system",
    ],
)
def test_a_precondition_needing_arranged_state_blocks_in_both_pipelines(
    precondition: str,
) -> None:
    """Seeded data is nobody's locator bug, and it is nobody's to invent.

    Reported as the environment's, blocking, and the case is preserved - never
    quietly assumed true, which would make the case fail for the wrong reason.
    """
    pair = twin(8, size=2, verbs=("Click",), preconditions=[precondition])

    for source in pair.sources:
        report = convert_from(pair, source)
        unsatisfied = [p for p in report.problems if p.kind is ProblemKind.UNSATISFIED_PREREQUISITE]
        assert unsatisfied, f"{source.name}: {precondition!r} was assumed"
        for problem in unsatisfied:
            assert problem.blocks_execution
            assert problem.part is CasePart.PRECONDITIONS
            assert problem.limitation is LimitationCategory.ENVIRONMENT_REQUIRED
        assert len(report.outcomes) == len(pair.suite.qa), "and nothing is dropped"


# --- 7. one pipeline's improvement must not cost the other --------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_a_capture_converts_everything_its_specification_could(seed: int) -> None:
    """The strongest property here, and the regression guard §4 asks for.

    The capture of an application records everything the specification states -
    the same screens, the same URLs, the same labels - and adds the roles a
    browser reported. More evidence cannot make a conversion able to do less.
    So any case the document pipeline converts must convert from the capture
    too, and a fix that helps documents by narrowing something shared will fail
    here rather than in a measurement nobody runs.
    """
    pair = twin(seed)
    from_document = convert_from(pair, pair.document)
    from_capture = convert_from(pair, pair.walkthrough)

    converted_from_document = {o.test_id for o in from_document.outcomes if o.case is not None}
    converted_from_capture = {o.test_id for o in from_capture.outcomes if o.case is not None}

    lost = sorted(converted_from_document - converted_from_capture)
    assert lost == [], f"the capture lost cases the specification managed: {lost}"


@pytest.mark.parametrize("seed", SEEDS)
def test_the_same_readiness_criteria_are_reported_for_both_sources(seed: int) -> None:
    """The criteria are a property of the conversion, not of the evidence.

    A criterion that existed only on one path would make the two tiers
    incomparable and would let a fix for one pipeline's numbers go unmeasured
    in the other's - which is the failure mode §4 is about.
    """
    pair = twin(seed)
    named = []
    for source in pair.sources:
        report = convert_from(pair, source)
        for outcome in report.outcomes:
            named.append({c.name for c in outcome.assessment.criteria})
    assert len({frozenset(names) for names in named}) == 1, named[0]


@pytest.mark.parametrize("seed", SEEDS)
def test_neither_pipeline_marks_an_unconvertible_case_ready(seed: int) -> None:
    """The restriction that outranks every readiness figure here.

    A case with no runner case is not ready on either path, however it was
    classified and whichever source it came from.
    """
    pair = twin(seed)
    for source in pair.sources:
        report = convert_from(pair, source)
        for outcome in report.outcomes:
            if outcome.case is None:
                assert outcome.readiness is not Readiness.EXECUTION_READY
                # Not necessarily `UNCONVERTIBLE`. A case whose steps converted
                # and which was still not emitted - no URL to start it on - is
                # `PARTIAL`, which is the honest word: part of it converted.
                # `UNCONVERTIBLE` would claim nothing could be made of it.
                assert outcome.status is not ConversionStatus.CONVERTED
                assert outcome.export_tier is None
