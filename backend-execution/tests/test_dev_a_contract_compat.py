"""The result contract an orchestrating backend reads.

Four things were added to `POST /execute/functional`'s result so a caller can
turn it into a verdict without guessing from error strings:
`runner_contract_version`, a nested `failure` object, a `kind` on each failed
step, and `Expected N` labels on the results of a case's `expected[]` list.
This module pins all four, and pins the two properties that make them worth
having:

* **a failure is attributed, not merely reported.** An assertion that did not
  hold, a locator that did not resolve and a browser that did not start are
  three different findings, and only the first is a statement about the
  application. A reader that cannot tell them apart sends someone to debug an
  application that was never judged.
* **nothing is fabricated.** A field is absent when the runner has no evidence
  for it, and no `failure` object appears on a passing result at all. An empty
  string or a zero would read as evidence.

Structure: section 1 is the translation table, in process and with no browser.
Section 2 drives the real runner against an in-process page, so the shapes
asserted are ones the runner actually produces rather than ones a fixture
claims. Section 3 feeds those same shapes through the *orchestrator's own*
reader when a checkout of it is available, which is the only way to prove
compatibility rather than assert it. Section 4 is the regression guard for
everything that was already in the result.

No network: the only HTTP is a `localhost` server this module starts.
"""

import http.server
import json
import os
import socketserver
import sys
import threading
from pathlib import Path
from typing import Any, Dict, Optional

import pytest

backend_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if backend_dir not in sys.path:
    sys.path.insert(0, backend_dir)

from contracts.runner_contract import (  # noqa: E402
    ASSERTION_LABEL_PREFIX,
    FAILURE_KIND_BY_CLASSIFICATION,
    RUNNER_CONTRACT_VERSION,
    FailureKind,
    assertion_step_label,
    build_failure,
    declared_selector,
    failure_code_for,
    failure_kind_for,
    is_assertion_step,
)
from contracts.schemas import FailureClassification, LocatorStrategy  # noqa: E402
from utils.playwright_runner import execute_playwright_test  # noqa: E402

# --- the page the real runner drives -----------------------------------------

_PAGE = """<!doctype html><html><head><title>Contract Fixture</title></head>
<body>
  <main>
    <h1 id="headline">Order summary</h1>
    <button id="pay" data-testid="pay-btn">Pay now</button>
    <p id="total">Total: 42.00</p>
  </main>
</body></html>"""


class _Handler(http.server.BaseHTTPRequestHandler):
    def do_GET(self) -> None:  # noqa: N802 - http.server's own spelling
        body = _PAGE.encode("utf-8")
        self.send_response(200)
        self.send_header("Content-Type", "text/html; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args: Any) -> None:
        """Silence the per-request logging; the test output is the assertions."""


@pytest.fixture(scope="module")
def site() -> Any:
    with socketserver.TCPServer(("127.0.0.1", 0), _Handler) as httpd:
        thread = threading.Thread(target=httpd.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{httpd.server_address[1]}/"
        finally:
            httpd.shutdown()


def _run(case: Dict[str, Any]) -> Dict[str, Any]:
    """One case through the real runner, as `tests/test_playwright_isolated.py`
    drives it: no safety override, because a loopback target needs none."""
    return execute_playwright_test(case, take_screenshots=False)


def _failed_steps(result: Dict[str, Any]) -> list:
    return [s for s in result.get("steps") or [] if s.get("status") != "passed"]


# =============================================================== 1. translation


def test_every_classification_has_a_kind_or_is_deliberately_unmapped() -> None:
    """The table is total over the enum, so a new member cannot be forgotten."""
    unmapped = {
        member
        for member in FailureClassification
        if member not in FAILURE_KIND_BY_CLASSIFICATION
    }
    # `NONE` is not a failure; everything else must be attributable.
    assert unmapped == {FailureClassification.NONE}


def test_the_three_kinds_are_the_only_kinds() -> None:
    assert {k.value for k in FailureKind} == {
        "assertion_failed",
        "automation_error",
        "environment_error",
    }


@pytest.mark.parametrize(
    ("classification", "expected"),
    [
        (FailureClassification.ASSERTION_FAILURE, FailureKind.ASSERTION_FAILED),
        (FailureClassification.LOCATOR_FAILURE, FailureKind.AUTOMATION_ERROR),
        (FailureClassification.TEST_CASE_ERROR, FailureKind.AUTOMATION_ERROR),
        (FailureClassification.UNSUPPORTED_TEST, FailureKind.AUTOMATION_ERROR),
        (FailureClassification.TEST_DATA_FAILURE, FailureKind.AUTOMATION_ERROR),
        (FailureClassification.INFRASTRUCTURE_ERROR, FailureKind.ENVIRONMENT_ERROR),
        (FailureClassification.AUTH_FAILURE, FailureKind.ENVIRONMENT_ERROR),
        (FailureClassification.SAFETY_BLOCKED, FailureKind.ENVIRONMENT_ERROR),
    ],
)
def test_a_classification_maps_to_the_kind_its_raise_site_justifies(
    classification: FailureClassification, expected: FailureKind
) -> None:
    assert failure_kind_for(classification) is expected


def test_not_every_failure_is_an_assertion_failure() -> None:
    """The distinction this contract exists for, stated as an assertion."""
    automation = {
        FailureClassification.LOCATOR_FAILURE,
        FailureClassification.TEST_CASE_ERROR,
        FailureClassification.UNSUPPORTED_TEST,
        FailureClassification.TEST_DATA_FAILURE,
    }
    environment = {
        FailureClassification.INFRASTRUCTURE_ERROR,
        FailureClassification.AUTH_FAILURE,
        FailureClassification.SAFETY_BLOCKED,
    }
    for member in automation | environment:
        assert failure_kind_for(member) is not FailureKind.ASSERTION_FAILED, member


def test_an_unrecognised_error_is_not_reported_as_the_application_failing() -> None:
    """`APPLICATION_FAILURE` is also `_classify_exception`'s fallback.

    Used as a kind unconditionally it would turn every exception the runner
    does not recognise into a reported defect. Without an assertion as the
    thing that failed it yields no kind, which an orchestrator records as
    inconclusive - the honest answer.
    """
    assert failure_kind_for(FailureClassification.APPLICATION_FAILURE) is None
    assert (
        failure_kind_for(
            FailureClassification.APPLICATION_FAILURE,
            failed_step={"step": "Expected 1", "action": "no_dialog"},
        )
        is FailureKind.ASSERTION_FAILED
    )


def test_unsupported_is_narrowed_by_what_was_unsupported() -> None:
    assert failure_code_for(FailureClassification.UNSUPPORTED_TEST) == "unsupported_action"
    assert (
        failure_code_for(
            FailureClassification.UNSUPPORTED_TEST,
            failed_step={"step": "Expected 2", "action": "weird_type"},
        )
        == "unsupported_assertion"
    )


def test_a_rejected_case_is_not_described_as_a_locator_problem() -> None:
    """`TEST_CASE_ERROR` covers two situations and they are told apart.

    A step that named no usable target is `missing_target`. A case validation
    refused because it verifies nothing never reached a step at all, so
    describing it as a missing target would invent a locator problem.
    """
    assert (
        failure_code_for(
            FailureClassification.TEST_CASE_ERROR,
            failed_step={"step": 2, "action": "click"},
        )
        == "missing_target"
    )
    assert failure_code_for(FailureClassification.TEST_CASE_ERROR) == "test_case_invalid"


def test_a_passing_result_carries_no_failure_object() -> None:
    assert build_failure(FailureClassification.NONE, status="passed") is None
    # Even with a classification, a reported pass may not carry failure
    # metadata: a result that contradicts itself leaves a reader to guess.
    assert build_failure(FailureClassification.LOCATOR_FAILURE, status="passed") is None


def test_absent_evidence_is_absent_rather_than_defaulted() -> None:
    """Item H: nothing is fabricated to fill the shape out."""
    failure = build_failure(FailureClassification.LOCATOR_FAILURE, status="failed")
    assert failure is not None
    assert failure["kind"] == "automation_error"
    assert failure["code"] == "locator_not_found"
    # No step, no selector, no candidates, no detail were known.
    for absent in ("step", "action", "selector", "candidates", "detail"):
        assert absent not in failure, absent
    # The original cause is always carried through.
    assert failure["classification"] == "locator_failure"


def test_candidates_is_a_count_and_only_when_counted() -> None:
    assert "candidates" not in build_failure(
        FailureClassification.LOCATOR_FAILURE, status="failed"
    )
    failure = build_failure(
        FailureClassification.LOCATOR_FAILURE, status="failed", candidates=3
    )
    assert failure["candidates"] == 3
    # A bool is not a count, however much Python disagrees.
    assert "candidates" not in build_failure(
        FailureClassification.LOCATOR_FAILURE, status="failed", candidates=True
    )


def test_only_a_declared_selector_is_reported_as_one() -> None:
    assert declared_selector(LocatorStrategy(primary="#pay")) == "#pay"
    # Role and label are descriptions the runner turns into queries, not
    # selectors the case asked for.
    assert declared_selector(LocatorStrategy(role="button", name="Pay now")) is None
    assert declared_selector(None) is None


def test_assertion_labels_are_one_based_and_prefixed() -> None:
    assert assertion_step_label(0) == "Expected 1"
    assert assertion_step_label(1) == "Expected 2"
    assert ASSERTION_LABEL_PREFIX == "Expected"
    assert is_assertion_step({"step": "Expected 1"})
    assert not is_assertion_step({"step": 2})
    assert not is_assertion_step(None)


# ====================================================== 2. the real runner


def test_a_passing_case_with_expected_assertions_is_labelled_for_the_reader(
    site: str,
) -> None:
    """Item A, and item F on the passing path."""
    result = _run(
        {
            "id": "QA-001",
            "name": "Order summary shows the total",
            "url": site,
            "steps": [{"action": "goto", "value": site}],
            "expected": [
                {"type": "title_contains", "value": "Contract Fixture"},
                {"type": "text_contains", "selector": "#total", "value": "42.00"},
            ],
        }
    )

    assert result["status"] == "passed"
    assert result["runner_contract_version"] == RUNNER_CONTRACT_VERSION == 2
    # A pass carries no failure metadata at all.
    assert "failure" not in result

    labels = [s["step"] for s in result["steps"] if is_assertion_step(s)]
    assert labels == ["Expected 1", "Expected 2"], result["steps"]
    # The assertion type stays in `action`; the semantics are unchanged.
    actions = {s["step"]: s["action"] for s in result["steps"] if is_assertion_step(s)}
    assert actions["Expected 1"] == "title_contains"
    assert actions["Expected 2"] == "text_contains"
    assert all(s["status"] == "passed" for s in result["steps"])


def test_a_passing_case_verified_by_an_assert_step(site: str) -> None:
    """Item B: verification carried in a step rather than in `expected[]`."""
    result = _run(
        {
            "id": "QA-002",
            "name": "Headline is present",
            "url": site,
            "steps": [
                {"action": "goto", "value": site},
                {"action": "assert", "selector": "#headline", "value": "Order summary"},
            ],
        }
    )

    assert result["status"] == "passed"
    assert result["runner_contract_version"] == 2
    assert "failure" not in result
    assert any(s.get("action") == "assert" and s["status"] == "passed" for s in result["steps"])


def test_a_failed_expected_assertion_is_attributed_to_the_application(site: str) -> None:
    """Item C: the one kind that may be reported as a defect."""
    result = _run(
        {
            "id": "QA-003",
            "name": "Total is wrong",
            "url": site,
            "steps": [{"action": "goto", "value": site}],
            "expected": [{"type": "text_contains", "selector": "#total", "value": "99.99"}],
        }
    )

    assert result["status"] == "failed"
    assert result["runner_contract_version"] == 2

    failure = result["failure"]
    assert failure["kind"] == "assertion_failed"
    assert failure["code"] == "assertion_failed"
    assert failure["step"] == "Expected 1"
    assert failure["classification"] == "assertion_failure"

    failed = _failed_steps(result)
    assert len(failed) == 1
    assert failed[0]["step"] == "Expected 1"
    assert failed[0]["action"] == "text_contains"
    assert failed[0]["kind"] == "assertion_failed"
    assert failed[0]["selector"] == "#total"
    assert "99.99" in failed[0]["error"]


def test_a_locator_failure_is_not_attributed_to_the_application(site: str) -> None:
    """Item D: the automation could not act, so nothing was judged."""
    result = _run(
        {
            "id": "QA-004",
            "name": "Click a button that is not there",
            "url": site,
            "steps": [
                {"action": "goto", "value": site},
                {"action": "click", "selector": "#not-on-this-page"},
            ],
            # Present so validation accepts the case: a case with nothing to
            # verify is rejected before a browser opens, which is a different
            # failure from the one under test here.
            "expected": [{"type": "title_contains", "value": "Contract Fixture"}],
        }
    )

    assert result["status"] == "failed"
    assert result["runner_contract_version"] == 2

    failure = result["failure"]
    assert failure["kind"] == "automation_error"
    assert failure["kind"] != "assertion_failed"
    assert failure["code"] in {"locator_not_found", "missing_target"}

    failed = _failed_steps(result)
    assert failed, result["steps"]
    assert failed[-1]["kind"] == "automation_error"
    assert failed[-1]["selector"] == "#not-on-this-page"


def test_an_unreachable_target_is_an_environment_failure() -> None:
    """Item E: the browser or the network, not the application."""
    # Port 1 on loopback: nothing listens, and no DNS is involved.
    dead = "http://127.0.0.1:1/"
    result = _run(
        {
            "id": "QA-005",
            "name": "Against nothing at all",
            "url": dead,
            "steps": [{"action": "goto", "value": dead}],
            "expected": [{"type": "title_contains", "value": "anything"}],
        }
    )

    assert result["status"] == "failed"
    assert result["runner_contract_version"] == 2
    assert result["failure"]["kind"] == "environment_error"
    assert result["failure"]["kind"] != "assertion_failed"


def test_a_rejected_case_still_reports_the_contract_version() -> None:
    """Item F on the validation-rejected path, which never opens a browser."""
    result = _run({"id": "QA-006", "name": "Nothing to do", "steps": []})

    assert result["status"] == "failed"
    assert result["runner_contract_version"] == 2
    assert result["validation_status"] == "rejected"
    # Attributed, and not as the application's fault.
    assert result["failure"]["kind"] != "assertion_failed"


# ============================================ 3. the orchestrator's own reader


def _orchestrator_root() -> Optional[Path]:
    """A checkout of the Phase 1 backend, if one is reachable.

    Read from `DEV_A_REPO` when set, else the repository this service is
    *inside* (the integrated layout, where `backend-execution/` sits beside
    Phase 1's `app/`), else a sibling checkout named `ai-testing-agent-step1`
    (the two-repository layout this test was written for).

    The enclosing repository is looked at first because that is where the
    Phase 1 backend now lives, and without it section 3 - the only part of
    this suite that proves compatibility rather than asserting it - skipped
    in the very checkout where both sides are present.

    Absent is a skip and not a failure: this suite must pass in a checkout
    that has only this service, and a contract test that silently depended on
    a sibling directory would be checking whatever happened to be there.
    """
    candidates = []
    env = os.environ.get("DEV_A_REPO")
    if env:
        candidates.append(Path(env))
    here = Path(__file__).resolve()
    # `.../backend-execution/tests/this_file.py` -> the repository root.
    candidates.append(here.parents[2])
    for parent in list(here.parents)[:6]:
        candidates.append(parent.parent / "ai-testing-agent-step1")
        candidates.append(parent / "ai-testing-agent-step1")
    for candidate in candidates:
        if (candidate / "app" / "execution" / "mapping.py").is_file():
            return candidate
    return None


@pytest.fixture(scope="module")
def orchestrator() -> Any:
    root = _orchestrator_root()
    if root is None:
        pytest.skip("no Phase 1 backend checkout found (set DEV_A_REPO to point at one)")
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    try:
        from app.execution.contract import CaseResult
        from app.execution.mapping import map_result
    except Exception as exc:  # pragma: no cover - reported, never silently skipped
        pytest.skip(f"the Phase 1 backend could not be imported: {type(exc).__name__}: {exc}")
    return CaseResult, map_result


def _verdict(orchestrator: Any, result: Dict[str, Any]) -> Any:
    CaseResult, map_result = orchestrator
    # Round-tripped through JSON, because that is how it crosses the wire.
    payload = json.loads(json.dumps(result))
    return map_result(CaseResult.read(payload))


def test_the_orchestrator_records_a_pass_for_a_verified_case(
    orchestrator: Any, site: str
) -> None:
    result = _run(
        {
            "id": "QA-001",
            "name": "Order summary shows the total",
            "url": site,
            "steps": [{"action": "goto", "value": site}],
            "expected": [{"type": "text_contains", "selector": "#total", "value": "42.00"}],
        }
    )
    verdict = _verdict(orchestrator, result)

    assert verdict.status.value == "PASSED", verdict.detail
    assert verdict.verified == ("Expected 1",)


def test_the_orchestrator_records_a_pass_for_an_assert_step(
    orchestrator: Any, site: str
) -> None:
    result = _run(
        {
            "id": "QA-002",
            "name": "Headline is present",
            "url": site,
            "steps": [
                {"action": "goto", "value": site},
                {"action": "assert", "selector": "#headline", "value": "Order summary"},
            ],
        }
    )
    verdict = _verdict(orchestrator, result)

    assert verdict.status.value == "PASSED", verdict.detail


def test_the_orchestrator_records_a_failure_as_a_defect(orchestrator: Any, site: str) -> None:
    result = _run(
        {
            "id": "QA-003",
            "name": "Total is wrong",
            "url": site,
            "steps": [{"action": "goto", "value": site}],
            "expected": [{"type": "text_contains", "selector": "#total", "value": "99.99"}],
        }
    )
    verdict = _verdict(orchestrator, result)

    assert verdict.status.value == "FAILED", verdict.detail


def test_the_orchestrator_does_not_record_a_locator_failure_as_a_defect(
    orchestrator: Any, site: str
) -> None:
    result = _run(
        {
            "id": "QA-004",
            "name": "Click a button that is not there",
            "url": site,
            "steps": [
                {"action": "goto", "value": site},
                {"action": "click", "selector": "#not-on-this-page"},
            ],
        }
    )
    verdict = _verdict(orchestrator, result)

    assert verdict.status.value == "AUTOMATION_ERROR", verdict.detail
    assert verdict.status.value != "FAILED"


def test_the_orchestrator_records_an_unreachable_target_as_environmental(
    orchestrator: Any,
) -> None:
    dead = "http://127.0.0.1:1/"
    result = _run(
        {
            "id": "QA-005",
            "name": "Against nothing at all",
            "url": dead,
            "steps": [{"action": "goto", "value": dead}],
            # Without something to verify the case is rejected before any
            # navigation is attempted, which is an automation error rather
            # than the environment one under test.
            "expected": [{"type": "title_contains", "value": "anything"}],
        }
    )
    verdict = _verdict(orchestrator, result)

    assert verdict.status.value == "ENVIRONMENT_ERROR", verdict.detail


def test_the_orchestrator_reads_the_contract_version_we_emit(
    orchestrator: Any, site: str
) -> None:
    """A version it does not read would make every result inconclusive."""
    CaseResult, _ = orchestrator
    from app.execution.contract import RUNNER_CONTRACT_VERSION as THEIRS

    assert RUNNER_CONTRACT_VERSION == THEIRS

    result = _run(
        {
            "id": "QA-007",
            "name": "Version",
            "url": site,
            "steps": [{"action": "goto", "value": site}],
            "expected": [{"type": "title_contains", "value": "Contract Fixture"}],
        }
    )
    assert CaseResult.read(result).contract_version == THEIRS


# ====================================================== 4. existing behaviour


def test_the_result_still_carries_every_field_it_carried_before(site: str) -> None:
    """Items G and I: additive only. Nothing was renamed or dropped."""
    result = _run(
        {
            "id": "QA-008",
            "name": "Order summary",
            "url": site,
            "steps": [{"action": "goto", "value": site}],
            "expected": [{"type": "title_contains", "value": "Contract Fixture"}],
        }
    )

    for key in (
        "test_id",
        "name",
        "browser",
        "page_url",
        "status",
        "failure_classification",
        "duration_ms",
        "evidence_dir",
        "error",
        "steps",
        "screenshots",
        "console_errors",
        "failed_requests",
        "browser_timing",
        "trace_url",
        "network_logs_url",
        "console_errors_url",
        "video_url",
        "hitl_events",
        "artifacts",
        "feedback",
    ):
        assert key in result, key

    # The pre-existing vocabulary is untouched: `feedback` still carries the
    # same classification the result reports.
    assert result["failure_classification"] == result["feedback"]["failure_classification"]
    assert result["feedback"]["test_id"] == "QA-008"


def test_evidence_and_screenshots_survive_a_failure(site: str) -> None:
    """Item I: the new metadata did not displace the old diagnostics."""
    result = execute_playwright_test(
        {
            "id": "QA-009",
            "name": "Click a button that is not there",
            "url": site,
            "steps": [
                {"action": "goto", "value": site},
                {"action": "click", "selector": "#not-on-this-page"},
            ],
            "expected": [{"type": "title_contains", "value": "Contract Fixture"}],
        },
        take_screenshots=True,
    )

    assert result["status"] == "failed"
    assert result["evidence_dir"], "the evidence directory is still reported"
    assert result["error"], "the error text is still reported"
    assert isinstance(result["screenshots"], list)
    assert isinstance(result["artifacts"], list)
    # And the failure is still classified the way it always was.
    assert result["failure_classification"] in {"locator_failure", "test_case_error"}


def test_the_endpoint_returns_the_new_fields_through_fastapi(site: str) -> None:
    """The route wraps the result; the contract has to survive the wrapper."""
    from fastapi.testclient import TestClient

    from main import app

    with TestClient(app) as client:
        response = client.post(
            "/execute/functional",
            json={
                "id": "QA-010",
                "name": "Through the route",
                "url": site,
                "steps": [{"action": "goto", "value": site}],
                "expected": [{"type": "title_contains", "value": "Contract Fixture"}],
            },
        )

    assert response.status_code == 200
    body = response.json()
    assert body["message"] == "Functional test completed"
    inner = body["result"]
    assert inner["runner_contract_version"] == 2
    assert [s["step"] for s in inner["steps"] if is_assertion_step(s)] == ["Expected 1"]
