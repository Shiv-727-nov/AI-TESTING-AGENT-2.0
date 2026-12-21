"""Properties the conversion must hold for *any* suite, not just the sample.

The sample suite in `tests/test_testgen_phase2_conversion.py` pins what the
reported inputs produce. This module asks the harder question: for a suite
nobody has seen, is the output still faithful? It generates applications,
captures, flows and suites from seeded pseudo-random material - different
screens, control names, scripts, verbs, data shapes, outcome phrasings, case
categories and suite sizes - and asserts invariants that are true of a correct
conversion regardless of its internals:

1. **accounting** - every canonical case appears exactly once, in order, and
   the counts add up on both axes.
2. **agreement** - the artifact for a tier is exactly the cases the report
   marks exported for that tier.
3. **contract** - every exported case satisfies the target runner's shape: a
   URL, at least one step, an action the runner dispatches, an assertion type
   it evaluates, and no key it does not read.
4. **no fabrication** - every selector traces to a control the evidence or the
   approved flow recorded; every value traces to the canonical case or to a
   URL in the evidence; every assertion value traces to the case's own
   expected result or to a destination the evidence knows. This is the property
   that matters most: a converter's characteristic failure is plausibility.
5. **equivalence** - the operations an exported case performs are the
   operations its canonical steps described, in order.
6. **determinism and purity** - identical inputs give byte-identical output,
   and the inputs come back unchanged.
7. **preservation** - the canonical case survives in the report, field for
   field, including for cases nothing could be made of.

None of these assertions reads the implementation's intermediate values, so a
change that makes the converter wrong cannot make them pass by construction.
"""

import copy
import json
import random
from typing import Any

import pytest

from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import (
    PLAYWRIGHT_RUNNER,
    ExportTier,
    Operation,
    Readiness,
    RunnerProfile,
    convert_suite,
)
from app.testgen.phase2.evidence import PATH, URL, match_key
from app.testgen.phase2.intent import (
    AMBIGUOUS_VERBS,
    VERB_OPERATIONS,
    leading_verb,
    quoted_literal,
    read_field_pairs,
    read_operation,
)
from tests.test_testgen_phase2_conversion import RUNNER_ACTIONS, RUNNER_EXPECTED_TYPES

#: Seeds, each a different generated application and suite. Fixed so a failure
#: is reproducible, and plural so one lucky shape proves nothing.
SEEDS = [1, 2, 3, 5, 8, 13, 21, 34, 55, 89]

#: Material the generator draws from. Deliberately unlike the sample suite:
#: other languages, punctuation, roles and phrasings, because the next
#: application will not be a shop demo.
#: Screen ids a flow may actually carry: `Identifier` forbids a slash, so the
#: nested observed keys that `canonical_screen_key` folds are exercised by the
#: real corpus rather than invented here.
SCREEN_KEYS = ["home", "orders.html", "settings", "search", "basket.html", "checkout.v2"]
CONTROL_ROLES = ["textbox", "button", "link", "checkbox", "combobox", "searchbox", "region"]
CONTROL_NAMES = [
    "E-mail",
    "Zip:",
    "Søg",
    "Continue",
    "Rechercher",
    "Отправить",
    "Order total:",
    "Gift message",
    "Promo code",
    "Deliver on:",
]
ELEMENT_TYPES = ["text_input", "button", "link", "dropdown", "checkbox", "signature_pad"]
VERBS = {
    Operation.CLICK: ["Click", "Tap", "Submit"],
    Operation.ENTER_TEXT: ["Enter", "Type", "Fill in"],
    Operation.CHOOSE_OPTION: ["Select", "Choose"],
    Operation.NAVIGATE: ["Open", "Navigate to"],
    Operation.PRESS_KEY: ["Press"],
    Operation.HOVER: ["Hover over"],
    Operation.SCROLL: ["Scroll"],
    Operation.WAIT: ["Wait for"],
    Operation.INSPECT: ["Verify", "Read", "Observe"],
}
CATEGORIES = ["positive", "negative", "validation", "business_rule", "edge"]
PRIORITIES = ["critical", "high", "medium", "low"]


class Application:
    """A generated application, with the artifacts a conversion reads.

    The three inputs are built together and kept consistent - a flow that
    cites segments that exist, segments that record the controls the flow
    names - because an inconsistent fixture would test the fixture.
    """

    def __init__(self, rng: random.Random) -> None:
        self.rng = rng
        self.host = f"https://{rng.choice(['shop', 'portal', 'app'])}.example.test"
        self.screens: dict[str, list[tuple[str, str]]] = {}
        for key in rng.sample(SCREEN_KEYS, rng.randint(1, 4)):
            names = rng.sample(CONTROL_NAMES, rng.randint(0, 5))
            self.screens[key] = [(rng.choice(CONTROL_ROLES), name) for name in names]
        self.segments = self._segments()
        self.flow = self._flow()

    def url_of(self, key: str) -> str:
        return f"{self.host}/" if key == "home" else f"{self.host}/{key}"

    def _segments(self) -> list[SourceSegment]:
        segments = []
        for index, (key, controls) in enumerate(self.screens.items()):
            segments.append(
                SourceSegment.model_validate(
                    {
                        "segment_id": f"seg_gen0001_{index:04d}",
                        "text": f"Screen {key} with {len(controls)} control(s).",
                        "source_type": "html",
                        "ordinal": index,
                        "metadata": {
                            "input_format": "walkthrough",
                            "observation_kind": "screen",
                            "observation_index": index,
                            "url": self.url_of(key),
                            "screen_key": key,
                            "controls": [{"role": role, "name": name} for role, name in controls],
                        },
                    }
                )
            )
        return segments

    def _flow(self) -> Flow:
        screens = []
        for index, (key, controls) in enumerate(self.screens.items()):
            refs = [{"segment_id": f"seg_gen0001_{index:04d}", "confidence": "explicit"}]
            screens.append(
                {
                    "screen_id": key,
                    "name": key.title(),
                    "source_refs": refs,
                    # Elements overlap the recorded controls and sometimes add
                    # one the capture never saw, with a type that may or may
                    # not normalise to a role.
                    "elements": [
                        {
                            "element_id": f"e{position}",
                            "label": name,
                            "element_type": self.rng.choice(ELEMENT_TYPES),
                            "source_refs": refs,
                        }
                        for position, (_, name) in enumerate(controls)
                    ],
                }
            )
        return Flow.model_validate(
            {
                "schema_version": 1,
                "name": "Generated",
                "source_refs": [{"segment_id": "seg_gen0001_0000", "confidence": "explicit"}],
                "screens": screens,
            }
        )

    @property
    def control_names(self) -> list[str]:
        return [name for controls in self.screens.values() for _, name in controls]

    def suite(self, size: int) -> TestSuite:
        cases = [self._case(index) for index in range(size)]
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
                        "source_refs": [
                            {"segment_id": "seg_gen0001_0000", "confidence": "explicit"}
                        ],
                    }
                ],
            }
        )

    def _case(self, index: int) -> dict[str, Any]:
        rng = self.rng
        key = rng.choice(list(self.screens))
        position = list(self.screens).index(key)
        refs = [{"segment_id": f"seg_gen0001_{position:04d}", "confidence": "explicit"}]
        return {
            "test_id": f"QA-GEN-{index:03d}",
            "title": f"generated case {index}",
            "category": rng.choice(CATEGORIES),
            "screen_id": key,
            "preconditions": (
                [] if rng.random() < 0.8 else [rng.choice(["A user exists", "Cart is empty"])]
            ),
            "steps": [self._step(key) for _ in range(rng.randint(1, 5))],
            "expected_result": self._outcome(key),
            "priority": rng.choice(PRIORITIES),
            "source_refs": refs,
        }

    def _step(self, key: str) -> dict[str, Any]:
        rng = self.rng
        operation = rng.choice(list(VERBS))
        verb = rng.choice(VERBS[operation])
        here = [name for _, name in self.screens[key]]
        subject = rng.choice(here) if here and rng.random() < 0.8 else "the thing"
        action = f"{verb} the {subject}"
        data: str | None = None

        if operation is Operation.ENTER_TEXT:
            if len(here) >= 2 and rng.random() < 0.4:
                action = f"{verb} the form"
                data = ", ".join(
                    f"{name.rstrip(':')}: value{position}" for position, name in enumerate(here[:3])
                )
            else:
                data = rng.choice(["value-1", "a@b.test", "  padded  ", "42"])
        elif operation is Operation.CHOOSE_OPTION:
            data = rng.choice(["Option A", None])
        elif operation is Operation.PRESS_KEY:
            data = rng.choice(["Enter", "Tab", None])
        elif operation is Operation.WAIT:
            data = rng.choice(["2000", None])
        elif operation is Operation.INSPECT:
            if rng.random() < 0.5:
                action = f"{verb} that the page shows 'Quoted {subject}'"
        elif operation is Operation.NAVIGATE:
            action = f"{verb} {self.url_of(key)}" if rng.random() < 0.5 else action
        return {"action": action, "test_data": data}

    def _outcome(self, key: str) -> str:
        rng = self.rng
        here = [name for _, name in self.screens[key]]
        choices = [
            f"The user is redirected to {key}",
            f"The page shows 'Saved {key}'",
            "The operation completes successfully",
            "No alert is shown",
            f"The page title contains 'Title {key}'",
            f"The user stays on {self.url_of(key)}",
            "The record is updated in the system",
            f"The user is not redirected to {rng.choice(SCREEN_KEYS)}",
        ]
        if here:
            choices.append(f"The '{rng.choice(here)}' is visible")
        return rng.choice(choices)


def generated(seed: int, size: int = 8) -> tuple[Application, TestSuite, Any]:
    rng = random.Random(seed)
    application = Application(rng)
    suite = application.suite(size)
    report = convert_suite(suite, application.flow, application.segments)
    return application, suite, report


# --- 1. accounting and agreement ----------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_every_canonical_case_is_accounted_for_exactly_once(seed: int) -> None:
    _, suite, report = generated(seed)

    assert [outcome.test_id for outcome in report.outcomes] == [case.test_id for case in suite.qa]
    assert sum(report.counts().values()) == len(suite.qa)
    assert sum(report.readiness_counts().values()) == len(suite.qa)
    assert len(report.to_dict()["cases"]) == len(suite.qa)


@pytest.mark.parametrize("seed", SEEDS)
def test_the_artifact_is_exactly_what_the_report_says_it_is(seed: int) -> None:
    _, _, report = generated(seed)

    for tier in ExportTier:
        payload = report.to_dict(tier)
        exported = [case["test_id"] for case in payload["cases"] if case["exported"]]
        assert [case["id"] for case in report.artifact(tier)] == exported
        assert payload["summary"]["exported"] == len(exported)
        assert [
            case["runner_case"] for case in payload["cases"] if case["exported"]
        ] == report.artifact(tier)

    ready = {case["id"] for case in report.artifact()}
    wider = {case["id"] for case in report.artifact(ExportTier.WITH_EXPLORATORY)}
    assert ready <= wider, "the tiers are additive"


@pytest.mark.parametrize("seed", SEEDS)
def test_readiness_decides_the_tier_and_nothing_else_does(seed: int) -> None:
    _, _, report = generated(seed)

    for outcome in report.outcomes:
        if outcome.readiness is Readiness.EXECUTION_READY:
            assert outcome.exported_in(ExportTier.EXECUTION_READY)
        elif outcome.readiness is Readiness.EXPLORATORY:
            assert not outcome.exported_in(ExportTier.EXECUTION_READY)
            assert outcome.exported_in(ExportTier.WITH_EXPLORATORY)
        else:
            assert all(not outcome.exported_in(tier) for tier in ExportTier)
            assert outcome.problems, outcome.test_id


# --- 2. the runner contract ----------------------------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_every_exported_case_satisfies_the_runner_contract(seed: int) -> None:
    _, _, report = generated(seed)

    for case in report.artifact(ExportTier.WITH_EXPLORATORY):
        assert sorted(case) == sorted(PLAYWRIGHT_RUNNER.case_keys), case
        assert case["id"] and case["name"]
        assert case["url"].startswith("https://")
        assert case["steps"], case["id"]
        assert case["steps"][0] == {"action": "goto", "value": case["url"]}
        for step in case["steps"]:
            assert step["action"] in RUNNER_ACTIONS
            assert set(step) <= {"action", "selector", "value"}
            assert all(value not in (None, "") for value in step.values())
        for expectation in case["expected"]:
            assert expectation["type"] in RUNNER_EXPECTED_TYPES
            assert set(expectation) <= {"type", "value", "selector"}


@pytest.mark.parametrize("seed", SEEDS)
def test_an_execution_ready_case_always_verifies_something(seed: int) -> None:
    _, _, report = generated(seed)

    for outcome in report.outcomes:
        if outcome.readiness is not Readiness.EXECUTION_READY:
            continue
        assert outcome.case is not None
        assert outcome.case.expected, outcome.test_id
        for expectation in outcome.case.expected:
            support = next(
                support
                for support in PLAYWRIGHT_RUNNER.claims.values()
                if support.assertion == expectation.type
            )
            if support.needs_value:
                assert expectation.value, expectation
            if support.needs_target:
                assert expectation.selector, expectation


# --- 3. nothing is fabricated --------------------------------------------------


def recorded_selectors(application: Application) -> set[str]:
    """Every target the evidence or the approved flow could justify."""
    selectors = set()
    for controls in application.screens.values():
        for role, name in controls:
            selectors.add(f'role={role}[name="{name}"]')
    for screen in application.flow.screens:
        for element in screen.elements:
            for role in CONTROL_ROLES + ["textbox", "button", "link", "combobox"]:
                selectors.add(f'role={role}[name="{element.label}"]')
    return selectors


@pytest.mark.parametrize("seed", SEEDS)
def test_no_selector_is_invented(seed: int) -> None:
    """Every target names a control the evidence or the flow recorded."""
    application, _, report = generated(seed)
    justified = recorded_selectors(application)

    for case in report.artifact(ExportTier.WITH_EXPLORATORY):
        for step in case["steps"]:
            selector = step.get("selector")
            if selector is None:
                continue
            assert selector in justified, selector


@pytest.mark.parametrize("seed", SEEDS)
def test_no_value_is_invented(seed: int) -> None:
    """Every value traces to the canonical step or to a recorded URL.

    The three legitimate sources, and no fourth: the case's own `test_data`
    (whole, or one field of a `Label: value` list), a literal the step quoted,
    or a URL the evidence recorded.
    """
    application, suite, report = generated(seed)
    urls = {application.url_of(key) for key in application.screens}
    canonical = {case.test_id: case for case in suite.qa}

    for case in report.artifact(ExportTier.WITH_EXPLORATORY):
        allowed: set[str] = set(urls)
        for step in canonical[case["id"]].steps:
            if step.test_data:
                allowed.add(step.test_data)
                pairs = read_field_pairs(step.test_data)
                allowed.update(value for _, value in pairs or ())
            quoted = quoted_literal(f"{step.action} {step.test_data or ''}")
            if quoted:
                allowed.add(quoted)
        for step in case["steps"]:
            value = step.get("value")
            if value is None:
                continue
            assert value in allowed, (case["id"], step)


@pytest.mark.parametrize("seed", SEEDS)
def test_no_assertion_value_is_invented(seed: int) -> None:
    """Every assertion value is quoted in the case or known to the evidence."""
    application, suite, report = generated(seed)
    canonical = {case.test_id: case for case in suite.qa}

    for case in report.artifact(ExportTier.WITH_EXPLORATORY):
        expected_result = canonical[case["id"]].expected_result
        allowed = {quoted_literal(expected_result) or "", ""}
        allowed.update(match.group().rstrip(".,;") for match in URL.finditer(expected_result))
        allowed.update(match.group() for match in PATH.finditer(expected_result))
        allowed.update(key for key in application.screens if key.lower() in expected_result.lower())
        for expectation in case["expected"]:
            assert expectation["value"] in allowed, (case["id"], expectation)


@pytest.mark.parametrize("seed", SEEDS)
def test_a_visibility_assertion_names_the_control_it_is_about(seed: int) -> None:
    """The exact-name rule, as a property: never a substring neighbour.

    The selector has to be a control the evidence recorded *under that exact
    accessible name*. Which role it carries is the evidence's business - the
    same name can be a searchbox on one screen and a checkbox on another, and
    the case says which screen it runs on - but a visibility claim about
    "'Save'" may never resolve to a control called "Save changes".
    """
    application, _, report = generated(seed)
    by_name: dict[str, set[str]] = {}
    for controls in application.screens.values():
        for role, name in controls:
            by_name.setdefault(match_key(name), set()).add(f'role={role}[name="{name}"]')

    for case in report.artifact(ExportTier.WITH_EXPLORATORY):
        for expectation in case["expected"]:
            if expectation["type"] not in {"element_visible", "element_not_visible"}:
                continue
            key = match_key(expectation["value"])
            assert expectation["selector"] in by_name[key], expectation
            assert f'name="{expectation["value"]}"' in expectation["selector"]


# --- 4. equivalence with the canonical case ------------------------------------


def operations_of(case: dict[str, Any], runner: RunnerProfile) -> list[Operation]:
    """The emitted actions read back as canonical operations."""
    by_action = {support.action: operation for operation, support in runner.operations.items()}
    return [by_action[step["action"]] for step in case["steps"]]


@pytest.mark.parametrize("seed", SEEDS)
def test_an_exported_case_performs_the_operations_its_canonical_case_described(
    seed: int,
) -> None:
    """Order and kind preserved, with the one documented expansion.

    A multi-field entry step becomes one entry per field, so an `enter_text`
    may repeat; nothing else may. Anything stronger would forbid the expansion
    and anything weaker would allow a step to be silently reordered or
    swapped for a different operation.

    **Kind** is a verb's own meaning: the single operation it maps to, or - for
    a verb that genuinely means two things - one of the two it could mean.
    `check` is a toggle or a verification and the case decides which; what is
    forbidden, and what this asserts, is an emitted operation the verb could
    not have meant at all. The permitted set is read from the verb tables, not
    from the converter's resolution, so a substitution cannot satisfy it.
    """
    _, suite, report = generated(seed)
    canonical = {case.test_id: case for case in suite.qa}

    def allowed(action: str) -> set[Operation]:
        verb = leading_verb(action)
        if verb in AMBIGUOUS_VERBS:
            return set(AMBIGUOUS_VERBS[verb])
        read = VERB_OPERATIONS.get(verb)
        return {read} if read is not None else set()

    for case in report.artifact(ExportTier.WITH_EXPLORATORY):
        emitted = operations_of(case, PLAYWRIGHT_RUNNER)
        steps = canonical[case["id"]].steps
        if steps and read_operation(steps[0].action)[0] is not Operation.NAVIGATE:
            assert emitted[0] is Operation.NAVIGATE, "the opening navigation"
            emitted = emitted[1:]

        # The expected multiplicity is derived from the canonical data and the
        # documented expansion, not from what was emitted: a multi-field entry
        # step becomes one entry per field, and every other step becomes one.
        expanded: list[set[Operation]] = []
        for step in steps:
            permitted = allowed(step.action)
            fields = (
                len(read_field_pairs(step.test_data) or ())
                if permitted == {Operation.ENTER_TEXT} and step.test_data
                else 0
            )
            expanded.extend([permitted] * max(fields, 1))

        assert len(emitted) == len(expanded), case["id"]
        for position, (operation, permitted) in enumerate(zip(emitted, expanded, strict=True)):
            assert operation in permitted, (case["id"], position, operation, permitted)


# --- 5. determinism, purity and preservation -----------------------------------


@pytest.mark.parametrize("seed", SEEDS)
def test_conversion_is_deterministic_and_leaves_its_inputs_alone(seed: int) -> None:
    application, suite, first = generated(seed)
    before = (
        suite.model_dump(mode="json"),
        application.flow.model_dump(mode="json"),
        [segment.model_dump(mode="json") for segment in application.segments],
    )
    snapshot = copy.deepcopy(before)

    second = convert_suite(suite, application.flow, application.segments)

    for tier in ExportTier:
        assert json.dumps(first.to_dict(tier), sort_keys=True) == json.dumps(
            second.to_dict(tier), sort_keys=True
        )
    assert (
        suite.model_dump(mode="json"),
        application.flow.model_dump(mode="json"),
        [segment.model_dump(mode="json") for segment in application.segments],
    ) == snapshot


@pytest.mark.parametrize("seed", SEEDS)
def test_the_canonical_case_is_preserved_for_every_outcome(seed: int) -> None:
    _, suite, report = generated(seed)
    canonical = {case.test_id: case for case in suite.qa}

    for outcome in report.outcomes:
        case = canonical[outcome.test_id]
        echoed = outcome.canonical
        assert echoed["title"] == case.title
        assert echoed["category"] == case.category.value
        assert echoed["priority"] == case.priority.value
        assert echoed["screen_id"] == case.screen_id
        assert echoed["expected_result"] == case.expected_result
        assert echoed["preconditions"] == list(case.preconditions)
        assert echoed["source_refs"] == [ref.segment_id for ref in case.source_refs]
        assert [step["action"] for step in echoed["steps"]] == [step.action for step in case.steps]


@pytest.mark.parametrize("seed", SEEDS)
def test_every_exported_step_cites_evidence_this_project_holds(seed: int) -> None:
    application, _, report = generated(seed)
    known = {segment.segment_id for segment in application.segments}

    for outcome in report.outcomes:
        if outcome.case is None:
            continue
        assert set(outcome.case.url_source_refs) <= known
        for step in outcome.case.steps:
            assert set(step.source_refs) <= known
        for expectation in outcome.case.expected:
            assert set(expectation.source_refs) <= known


# --- 6. shape and scale --------------------------------------------------------


@pytest.mark.parametrize("size", [0, 1, 2, 40])
def test_suites_of_any_size_convert_consistently(size: int) -> None:
    _, _, report = generated(7, size=size)

    assert len(report.outcomes) == size
    assert sum(report.counts().values()) == size
    assert len(report.artifact()) <= size
    assert report.to_dict()["summary"]["cases_total"] == size


def test_a_large_suite_converts_without_special_handling() -> None:
    """Two hundred cases: no case limit, no truncation, no quadratic surprise."""
    _, suite, report = generated(11, size=200)

    assert len(report.outcomes) == 200
    assert {outcome.test_id for outcome in report.outcomes} == {case.test_id for case in suite.qa}
    assert sum(report.readiness_counts().values()) == 200


def test_a_mixed_source_project_resolves_from_whichever_source_has_it() -> None:
    """A capture for one screen and prose for another, in one project.

    The modalities are not a mode: the capture's screen resolves a target
    structurally, the prose screen resolves one only because its segment states
    a selector, and both are read through the same index.
    """
    application, _, _ = generated(3)
    prose = SourceSegment.model_validate(
        {
            "segment_id": "seg_gen0001_9999",
            "text": (
                "The legacy page at https://legacy.example.test/login has an email box "
                "at input[name='email']."
            ),
            "source_type": "text",
            "ordinal": 99,
            "metadata": {},
        }
    )
    flow = Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Mixed",
            "source_refs": [{"segment_id": "seg_gen0001_0000", "confidence": "explicit"}],
            "screens": [
                *[screen.model_dump(mode="json") for screen in application.flow.screens],
                {
                    "screen_id": "legacy",
                    "name": "Legacy",
                    "source_refs": [{"segment_id": "seg_gen0001_9999", "confidence": "explicit"}],
                },
            ],
        }
    )
    suite = TestSuite.model_validate(
        {
            "qa": [
                {
                    "test_id": "QA-LEGACY-001",
                    "title": "signs in on the legacy page",
                    "category": "positive",
                    "screen_id": "legacy",
                    "steps": [{"action": "Enter the email", "test_data": "a@b.test"}],
                    "expected_result": "The user is redirected to /dashboard",
                    "priority": "high",
                    "source_refs": [{"segment_id": "seg_gen0001_9999", "confidence": "explicit"}],
                }
            ],
            "developer": [],
        }
    )

    report = convert_suite(suite, flow, [*application.segments, prose])

    case = report.cases[0]
    assert case.url == "https://legacy.example.test/login"
    assert case.steps[1].selector == "input[name='email']"
    assert case.steps[1].source_refs == ("seg_gen0001_9999",)
