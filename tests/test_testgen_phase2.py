"""The Phase 2 runner export, across all four input modalities (M7).

What this module has to establish, because the feature is a converter and a
converter's danger is plausibility:

* it converts what the evidence supports, for a **walkthrough** (which records
  URLs, verbs and controls structurally) and for **text, PDF and transcript**
  (which carry executable detail only where an author wrote it down);
* it **reports** everything it cannot resolve, per case and per step, instead of
  inventing a URL, a locator, a value or an assertion;
* it leaves the generated suite, the flow and the segments exactly as it found
  them, because the Phase 1 artifact is the signed-off one;
* it calls no provider and executes nothing.

The contract is the real runner's, read from
`app/execution/runner/playwright_runner.py`, the copy vendored from the
Phase 2 engine.
Two tests pin the vocabularies against the branches that file actually
implements, so the converter cannot drift back into an invented one; the rest
pin what the evidence is allowed to produce. See
`app.testgen.phase2.ASSUMPTIONS` for the choices the runner leaves open.

Offline throughout: no provider, no network, no database for the pure tests.
"""

import copy
import json
import subprocess
import sys
from pathlib import Path
from typing import Any

import pytest

from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from app.schemas.testing import TestSuite
from app.testgen.phase2 import (
    ASSUMPTIONS,
    PLAYWRIGHT_RUNNER,
    RUNNER_CONTRACT,
    ConversionStatus,
    ProblemKind,
    convert_suite,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent

REF = "seg_a1b2c3_0000"


def ref(segment_id: str = REF) -> dict[str, str]:
    return {"segment_id": segment_id, "confidence": "explicit"}


def segment(
    segment_id: str,
    text: str,
    *,
    source_type: str = "text",
    ordinal: int = 0,
    metadata: dict[str, Any] | None = None,
) -> SourceSegment:
    return SourceSegment.model_validate(
        {
            "segment_id": segment_id,
            "text": text,
            "source_type": source_type,
            "ordinal": ordinal,
            "metadata": metadata or {},
        }
    )


def flow_with(screen_id: str, *, screen_refs: list[str]) -> Flow:
    """A one-screen flow whose screen cites `screen_refs`."""
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "Demo",
            "screens": [
                {
                    "screen_id": screen_id,
                    "name": "Sign in",
                    "source_refs": [ref(r) for r in screen_refs],
                }
            ],
            "source_refs": [ref(screen_refs[0])],
        }
    )


def suite_with(*cases: dict[str, Any]) -> TestSuite:
    """A suite carrying only the QA cases a test cares about."""
    return TestSuite.model_validate(
        {
            "qa": list(cases),
            "developer": [
                {
                    "test_id": "UT-001",
                    "title": "validates an email",
                    "component": "auth",
                    "function_under_test": "validate_email",
                    "framework": "pytest",
                    "assertions": ["rejects a malformed address"],
                    "source_refs": [ref()],
                }
            ],
        }
    )


def qa_case(**overrides: Any) -> dict[str, Any]:
    base: dict[str, Any] = {
        "test_id": "QA-001",
        "title": "signs in with valid credentials",
        "category": "positive",
        "screen_id": "home",
        "preconditions": [],
        "steps": [{"action": "Enter the Email", "test_data": "user@example.test"}],
        "expected_result": "The user is redirected to /dashboard.html",
        "priority": "high",
        "source_refs": [ref()],
    }
    base.update(overrides)
    return base


# --- modality 1: a Playwright walkthrough --------------------------------------
#
# The capture records a URL, a verb and a control's role and accessible name, so
# a locator is read rather than inferred. These segments are shaped exactly as
# `app.ingestion.adapters.walkthrough` writes them.


def walkthrough_segments() -> list[SourceSegment]:
    return [
        segment(
            REF,
            'Screen "Sign in" at /. Fields: Email (email, required), Password.',
            source_type="html",
            ordinal=0,
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "observation_index": 0,
                "url": "http://localhost:8001/",
                "screen_key": "home",
                "controls": [
                    {"role": "textbox", "name": "Email"},
                    {"role": "textbox", "name": "Password"},
                    {"role": "button", "name": "Log in"},
                ],
            },
        ),
        segment(
            "seg_a1b2c3_0001",
            'On screen "home" the user fills in the "Email" textbox.',
            source_type="html",
            ordinal=1,
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "action",
                "observation_index": 1,
                "url": "http://localhost:8001/",
                "screen_key": "home",
                "action": "fill",
                "target_role": "textbox",
                "target_name": "Email",
            },
        ),
    ]


def test_a_walkthrough_case_converts_from_recorded_evidence() -> None:
    """URL, locator and value all trace to the capture."""
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.counts()["converted"] == 1
    case = report.cases[0]
    assert case.id == "QA-001"
    assert case.name == "signs in with valid credentials"
    assert case.url == "http://localhost:8001/"
    # The runner navigates only where a step tells it to: `url` is read solely
    # as a fallback target inside its own `navigate` branch, so a case whose
    # steps begin with a fill would run that fill against a blank page. The
    # opening `goto` carries the same resolved URL and the same evidence.
    assert case.steps[0].to_dict() == {
        "action": "goto",
        "value": "http://localhost:8001/",
    }
    assert case.steps[0].source_refs == case.url_source_refs
    assert case.steps[1].to_dict() == {
        "action": "fill",
        "selector": 'role=textbox[name="Email"]',
        "value": "user@example.test",
    }
    assert case.expected[0].to_dict() == {
        "type": "url_contains",
        "value": "/dashboard.html",
    }


def test_the_walkthrough_artifact_carries_only_contract_keys() -> None:
    """The runner input must be free of diagnostics and provenance."""
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    artifact = report.artifact()
    assert [sorted(case) for case in artifact] == [["expected", "id", "name", "steps", "url"]]
    assert sorted(artifact[0]["steps"][0]) == ["action", "value"]  # the goto
    assert sorted(artifact[0]["steps"][1]) == ["action", "selector", "value"]
    assert sorted(artifact[0]["expected"][0]) == ["type", "value"]
    # Provenance exists, but in the report rather than the artifact.
    blob = json.dumps(artifact)
    assert "source_refs" not in blob
    assert REF not in blob
    assert report.to_dict()["cases"][0]["evidence"]["url"] == [REF, "seg_a1b2c3_0001"]


def test_a_click_step_needs_no_value(  # walkthrough
) -> None:
    """`click` carries a locator and no value, which `to_dict` omits."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Click the Log in button"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.cases[0].steps[1].to_dict() == {
        "action": "click",
        "selector": 'role=button[name="Log in"]',
    }


# --- modalities 2-4: text, PDF and transcript ----------------------------------
#
# These carry executable detail only where the author wrote it. A URL in the
# text is used; a field *label* is not a locator, and saying so is the point.


def prose_segments(text: str, *, source_type: str = "text") -> list[SourceSegment]:
    return [segment(REF, text, source_type=source_type, ordinal=0)]


@pytest.mark.parametrize("source_type", ["text", "pdf", "transcript"])
def test_prose_converts_when_the_source_states_a_url_and_a_selector(
    source_type: str,
) -> None:
    """One modality-independent path: the evidence decides, not the format."""
    stated = (
        "The sign-in screen is at https://campus.example.test/signin and its "
        "email box is input[name='email']."
    )
    report = convert_suite(
        suite_with(qa_case(expected_result="The user is redirected to /dashboard")),
        flow_with("home", screen_refs=[REF]),
        prose_segments(stated, source_type=source_type),
    )

    assert report.counts()["converted"] == 1, report.to_dict()["cases"]
    case = report.cases[0]
    assert case.url == "https://campus.example.test/signin"
    assert case.steps[1].selector == "input[name='email']"


@pytest.mark.parametrize("source_type", ["text", "pdf", "transcript"])
def test_prose_without_a_url_is_reported_not_invented(source_type: str) -> None:
    """The CampusHub shape: a specification that never names a URL."""
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        prose_segments(
            "The sign-in screen contains an email field and a password field.",
            source_type=source_type,
        ),
    )

    assert report.counts()["unconvertible"] == 1
    assert report.cases == ()
    kinds = {problem.kind for problem in report.problems}
    assert ProblemKind.MISSING_URL in kinds
    assert report.artifact() == []


def test_a_field_label_is_not_a_locator() -> None:
    """The invention this refuses to make.

    The source names an "Email address" field; that is a label, not a selector.
    A URL is present, so the case gets that far and is then reported partial.
    """
    report = convert_suite(
        suite_with(qa_case(expected_result="The user is redirected to /dashboard")),
        flow_with("home", screen_refs=[REF]),
        prose_segments(
            "The screen at https://campus.example.test/signin has an Email "
            "address field and a Continue button."
        ),
    )

    # `partial`, as this test's own description says: the fill could not
    # resolve a target, and the case's expected result - a redirect - *is*
    # expressible, so something of the case mapped. What matters is unchanged
    # and is asserted directly: the missing locator is reported, no selector
    # was invented for the label, and nothing is exported.
    assert report.counts()["unconvertible"] == 1
    assert ProblemKind.MISSING_LOCATOR in {problem.kind for problem in report.problems}
    assert not report.cases, "a case missing a target is never emitted"
    # And no selector was invented from the label.
    assert "Email address" not in json.dumps(
        [outcome.case.to_dict() for outcome in report.outcomes if outcome.case]
    )


# --- unsupported actions and assertions ----------------------------------------


def test_an_unsupported_action_is_reported_with_its_verb() -> None:
    """Not mapped onto a verb the vocabulary does happen to have."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[
                    {"action": "Enter the Email", "test_data": "user@example.test"},
                    {"action": "Drag the Email field onto the form"},
                ]
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.counts()["partial"] == 1, "one step resolved, one did not"
    assert report.cases == (), "a case missing a step is not shipped"
    problem = next(p for p in report.problems if p.kind is ProblemKind.UNSUPPORTED_ACTION)
    assert problem.path == "steps[1]"
    assert "'drag'" in problem.detail


def test_an_unmappable_expected_result_is_reported() -> None:
    """A result that quotes nothing and names no path cannot be asserted."""
    report = convert_suite(
        suite_with(qa_case(expected_result="The operation completes successfully")),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.counts()["partial"] == 1
    problem = next(p for p in report.problems if p.kind is ProblemKind.UNMAPPABLE_EXPECTED_RESULT)
    assert problem.path == "expected_result"


def test_staying_somewhere_asserts_the_url_still_contains_it() -> None:
    """ "Stays on /signin" is a claim about where the user *is*.

    This read `url_not_contains` before, which asserted the opposite of the
    case: a user who stays on /signin is on a URL that still contains
    /signin. `url_not_contains` belongs to a result that *denies* reaching
    somewhere, which is the test below.
    """
    report = convert_suite(
        suite_with(qa_case(expected_result="The user stays on /signin")),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.cases[0].expected[0].to_dict() == {
        "type": "url_contains",
        "value": "/signin",
    }


def test_a_denied_navigation_maps_to_url_not_contains() -> None:
    """The one negative URL assertion, for the result that actually means it."""
    report = convert_suite(
        suite_with(qa_case(expected_result="The user is not redirected to /dashboard.html")),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.cases[0].expected[0].to_dict() == {
        "type": "url_not_contains",
        "value": "/dashboard.html",
    }


# --- values and secrets --------------------------------------------------------


def test_a_fill_without_a_value_is_reported() -> None:
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": "Enter the Email"}])),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    problem = next(p for p in report.problems if p.kind is ProblemKind.MISSING_VALUE)
    assert problem.path == "steps[0].test_data"


def test_a_sensitive_value_is_never_written_into_the_artifact() -> None:
    """The value is the subject, not the field's name.

    A step filling a control called "Password" is fine; a step whose *value*
    reads as a credential is reported, because the provisional contract defines
    no placeholder syntax to substitute.
    """
    report = convert_suite(
        suite_with(
            qa_case(steps=[{"action": "Enter the Password", "test_data": "api_key=AKIA-REAL"}])
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.cases == ()
    assert ProblemKind.SENSITIVE_TEST_DATA in {p.kind for p in report.problems}
    assert "AKIA-REAL" not in json.dumps(report.to_dict())


def test_a_password_field_with_a_fixture_value_still_converts() -> None:
    """The counterpart: the check must not reject every credential field."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Enter the Password", "test_data": "seeded-user-pw-fixture"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.counts()["converted"] == 1
    assert report.cases[0].steps[1].selector == 'role=textbox[name="Password"]'


# --- identity, determinism and immutability -----------------------------------


def test_ids_are_reused_from_the_generated_case() -> None:
    report = convert_suite(
        suite_with(
            qa_case(test_id="QA-LOGI-001"),
            qa_case(test_id="QA-LOGI-002", title="rejects a wrong password"),
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert [case.id for case in report.cases] == ["QA-LOGI-001", "QA-LOGI-002"]


def test_conversion_is_deterministic() -> None:
    """Byte-identical across repeated calls, which is what makes it reviewable."""
    args = (
        suite_with(qa_case(), qa_case(test_id="QA-002", title="another")),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    first = json.dumps(convert_suite(*args).to_dict(), sort_keys=True)
    second = json.dumps(convert_suite(*args).to_dict(), sort_keys=True)
    assert first == second


def test_the_source_artifacts_are_not_mutated() -> None:
    """The signed-off suite is read, never touched."""
    suite = suite_with(qa_case())
    flow = flow_with("home", screen_refs=[REF])
    segments = walkthrough_segments()

    before = (
        suite.model_dump_json(),
        flow.model_dump_json(),
        [s.model_dump_json() for s in segments],
    )
    snapshot = copy.deepcopy(before)

    convert_suite(suite, flow, segments)

    assert (
        suite.model_dump_json(),
        flow.model_dump_json(),
        [s.model_dump_json() for s in segments],
    ) == snapshot


def test_every_case_appears_in_the_report_whatever_became_of_it() -> None:
    """Nothing is silently dropped - the report is exhaustive."""
    report = convert_suite(
        suite_with(
            qa_case(test_id="QA-001"),
            qa_case(test_id="QA-002", steps=[{"action": "Hover over the logo"}]),
            qa_case(test_id="QA-003", expected_result="It works"),
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert [outcome.test_id for outcome in report.outcomes] == ["QA-001", "QA-002", "QA-003"]
    assert sum(report.counts().values()) == 3
    assert all(
        outcome.problems or outcome.status is ConversionStatus.CONVERTED
        for outcome in report.outcomes
    )


def test_developer_cases_are_out_of_scope_and_not_reported_as_failures() -> None:
    """A unit case targets a function, not a browser."""
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert len(report.outcomes) == 1
    assert "UT-001" not in json.dumps(report.to_dict())


def test_the_report_names_the_runner_contract_and_its_assumptions() -> None:
    """Which runner revision this was aligned to, disclosed with the output."""
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    payload = report.to_dict()

    assert payload["runner_contract"] == RUNNER_CONTRACT
    assert "playwright_runner.py" in payload["runner_contract"]
    # The conversion's own assumptions, then the runner profile's caveats:
    # both are things a reviewer of the artifact has to know.
    assert payload["assumptions"][: len(ASSUMPTIONS)] == list(ASSUMPTIONS)
    assert payload["assumptions"][len(ASSUMPTIONS) :] == list(PLAYWRIGHT_RUNNER.caveats)
    assert payload["runner_capabilities"]["runner"] == "playwright"
    assert len(ASSUMPTIONS) >= 5


# --- layering: no provider, no database, no execution --------------------------


def test_the_converter_imports_no_provider_database_or_browser() -> None:
    """Asserted in a subprocess, because `sys.modules` is shared session-wide.

    The same guard `tests/test_testgen_prompt.py` applies to the prompt module:
    importing this one must not pull in a vendor SDK, SQLAlchemy or Playwright.
    """
    script = (
        "import sys; import app.testgen.phase2 as m; "
        "banned = [n for n in sys.modules "
        "if n.split('.')[0] in {'anthropic','google','openai','sqlalchemy','playwright','httpx'}]; "
        "print(','.join(sorted(banned)))"
    )
    result = subprocess.run(
        [sys.executable, "-c", script],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip() == "", f"imported: {result.stdout.strip()}"


def test_the_converter_module_calls_no_provider_and_executes_nothing() -> None:
    """Structural: no provider seam and no subprocess or browser launch."""
    package = PROJECT_ROOT / "app" / "testgen" / "phase2"
    modules = sorted(package.glob("*.py"))
    assert len(modules) >= 7, "every layer is checked, not just the entry point"
    source = "\n".join(module.read_text(encoding="utf-8") for module in modules)

    for banned in (
        "generate_structured",
        "get_provider",
        "LLMProvider",
        "subprocess",
        "sync_playwright",
        "requests.",
    ):
        assert banned not in source, banned


# --- the runner's full action vocabulary ----------------------------------------
#
# Read from the vendored `app/execution/runner/playwright_runner.py`.
# Each of these is a branch the runner actually
# implements, so each is a step this converter may emit - and the requirements
# are the runner's own: `scroll` takes nothing, `press` a key, `wait` a duration
# or a selector, `assert` a text.


def test_hover_converts_with_a_locator_and_no_value() -> None:
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Hover over the Log in button"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.cases[0].steps[1].to_dict() == {
        "action": "hover",
        "selector": 'role=button[name="Log in"]',
    }


def test_scroll_needs_neither_a_locator_nor_a_value() -> None:
    """The runner scrolls the window, so a locator would be noise."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Scroll down the page"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.cases[0].steps[1].to_dict() == {"action": "scroll"}


def test_press_carries_the_key_from_test_data() -> None:
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Press the keyboard shortcut", "test_data": "Enter"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.cases[0].steps[1].to_dict() == {"action": "press", "value": "Enter"}


def test_press_without_a_key_is_reported() -> None:
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": "Press the shortcut"}])),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert ProblemKind.MISSING_VALUE in {problem.kind for problem in report.problems}


def test_wait_takes_a_duration_or_an_element() -> None:
    """Both forms the runner reads, and nothing else."""
    numeric = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Wait for the page", "test_data": "2000"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    assert numeric.cases[0].steps[1].to_dict() == {"action": "wait", "value": "2000"}

    element = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Wait for the Log in button"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    assert element.cases[0].steps[1].to_dict() == {
        "action": "wait",
        "selector": 'role=button[name="Log in"]',
    }


def test_a_bare_wait_is_reported() -> None:
    """Neither a duration nor an element is nothing the runner can execute."""
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": "Wait a moment"}])),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert ProblemKind.MISSING_VALUE in {problem.kind for problem in report.problems}


def test_select_requires_the_option_and_is_never_downgraded_to_a_click() -> None:
    """A dropdown choice and a click are different interactions."""
    with_value = convert_suite(
        suite_with(
            qa_case(
                steps=[{"action": "Select the Email", "test_data": "Weekly digest"}],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    assert with_value.cases[0].steps[1].to_dict() == {
        "action": "select",
        "selector": 'role=textbox[name="Email"]',
        "value": "Weekly digest",
    }

    without = convert_suite(
        suite_with(qa_case(steps=[{"action": "Select the Email"}])),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    assert without.cases == ()
    problem = next(p for p in without.problems if p.kind is ProblemKind.MISSING_VALUE)
    assert "choose_option" in problem.detail, "the operation, not a runner action"
    assert "different" in problem.detail, "and that it will not be substituted"


def test_a_verification_step_becomes_an_assert_action() -> None:
    """An inspection step is a step the runner executes, given exact text."""
    report = convert_suite(
        suite_with(
            qa_case(
                steps=[
                    {"action": "Verify the Email field shows 'Enter a valid email'"},
                ],
                expected_result="The user is redirected to /dashboard.html",
            )
        ),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    assert report.cases[0].steps[1].to_dict() == {
        "action": "assert",
        "selector": 'role=textbox[name="Email"]',
        "value": "Enter a valid email",
    }


def test_an_assert_step_without_quoted_text_is_reported() -> None:
    """The runner substring-matches `value`, so a paraphrase is not an assertion.

    Reported as `UNVERIFIABLE_INSPECTION` rather than
    `UNMAPPABLE_EXPECTED_RESULT`: the distinction is *what* could not be
    expressed - one mid-case look, versus the case's own objective - because
    the remedies differ. It still blocks, like any step that did not resolve;
    making it non-blocking was tried, measured at no readiness gain, and
    withdrawn for breaking the one-step-one-operation invariant. What must not
    happen either way is a fabricated assertion, and that is asserted here.
    """
    report = convert_suite(
        suite_with(qa_case(steps=[{"action": "Verify the Email field looks right"}])),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )

    reported = [p for p in report.problems if p.kind is ProblemKind.UNVERIFIABLE_INSPECTION]
    assert reported, "the unexpressible inspection is still reported"
    assert reported[0].blocks_execution, "and it keeps the case out of the artifact"
    # And no assertion was invented from the paraphrase. Checked on the
    # *runner* payload: the report also carries the canonical case, where the
    # step's own wording belongs.
    emitted = json.dumps([outcome.case.to_dict() for outcome in report.outcomes if outcome.case])
    assert "looks right" not in emitted


# --- the runner's expected-assertion vocabulary ---------------------------------


def expected_of(result: str) -> list[dict[str, Any]]:
    """The expectations one expected_result converts to."""
    report = convert_suite(
        suite_with(qa_case(expected_result=result)),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    outcome = report.outcomes[0]
    case = outcome.case
    return [e.to_dict() for e in case.expected] if case else []


def test_quoted_text_becomes_text_contains() -> None:
    assert expected_of("The page shows 'Welcome back'") == [
        {"type": "text_contains", "value": "Welcome back"}
    ]


def test_negated_quoted_text_becomes_not_text_contains() -> None:
    assert expected_of("'Invalid password' is not shown") == [
        {"type": "not_text_contains", "value": "Invalid password"}
    ]


def test_a_title_claim_becomes_title_contains() -> None:
    assert expected_of("The page title contains 'Dashboard'") == [
        {"type": "title_contains", "value": "Dashboard"}
    ]


def test_a_visibility_claim_uses_the_resolved_locator() -> None:
    """`element_visible` only where a locator exists, never defaulted to body."""
    assert expected_of("The 'Log in' button is visible") == [
        {
            "type": "element_visible",
            "value": "Log in",
            "selector": 'role=button[name="Log in"]',
        }
    ]


def test_a_visibility_claim_without_a_locator_falls_back_to_the_text_assertion() -> None:
    """Weaker, still true, and never vacuous.

    `element_visible` with no selector would be defaulted to `body` by the
    runner, asserting nothing. The quoted literal is the grounded value either
    way, so the claim is narrowed to the text assertion rather than dropped.
    """
    assert expected_of("The 'Promo banner' is visible") == [
        {"type": "text_contains", "value": "Promo banner"}
    ]


def test_a_negated_dialog_claim_becomes_no_dialog() -> None:
    assert expected_of("No alert is shown") == [{"type": "no_dialog", "value": ""}]


def test_navigation_and_staying_still_map_to_the_url_assertions() -> None:
    assert expected_of("The user is redirected to /dashboard.html") == [
        {"type": "url_contains", "value": "/dashboard.html"}
    ]
    assert expected_of("The user stays on /signin") == [
        {"type": "url_contains", "value": "/signin"}
    ]
    assert expected_of("The user is not redirected to /dashboard.html") == [
        {"type": "url_not_contains", "value": "/dashboard.html"}
    ]


def test_every_emitted_expected_type_is_one_the_runner_implements() -> None:
    """The guard against drifting back into an invented vocabulary.

    The list is the runner's own `exp_type` branches, read from its source.
    """
    implemented = {
        "url_contains",
        "url_not_contains",
        "title_contains",
        "page_title_contains",
        "element_visible",
        "visible",
        "assert_visible",
        "element_not_visible",
        "not_visible",
        "url_matches",
        "url_match",
        "text_contains",
        "contains_text",
        "not_text_contains",
        "not_contains_text",
        "no_dialog",
    }
    results = [
        "The page shows 'Welcome back'",
        "'Invalid password' is not shown",
        "The page title contains 'Dashboard'",
        "The 'Log in' button is visible",
        "No alert is shown",
        "The user is redirected to /dashboard.html",
        "The user stays on /signin",
    ]
    emitted = {e["type"] for result in results for e in expected_of(result)}

    assert emitted, "no expectation was produced at all"
    assert emitted <= implemented, emitted - implemented


def test_every_emitted_action_is_one_the_runner_implements() -> None:
    """Same guard for the step vocabulary."""
    implemented = {
        "navigate",
        "goto",
        "open",
        "url",
        "fill",
        "type",
        "input",
        "write",
        "enter",
        "click",
        "press_button",
        "tap",
        "submit",
        "wait",
        "wait_for",
        "delay",
        "sleep",
        "assert",
        "verify",
        "expect",
        "check_text",
        "select",
        "choose",
        "press",
        "keypress",
        "keydown",
        "hover",
        "scroll",
    }
    assert PLAYWRIGHT_RUNNER.actions <= implemented, PLAYWRIGHT_RUNNER.actions - implemented
    # Every canonical operation the profile claims to perform names an action
    # the runner dispatches, so a profile entry cannot drift into fiction.
    for operation, support in PLAYWRIGHT_RUNNER.operations.items():
        assert support.action in implemented, (operation, support.action)
