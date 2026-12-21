"""The sanitized diagnostic must survive into a written capture file.

The gap this covers: on 2026-10-24 a CampusOne document reconstruction was
refused with HTTP 400 and the capture file recorded `provider rejected the
request (400)` and nothing else. `app.llm.gemini` had already lifted
`status_code`, `status`, `provider_message` and `field_violations` out of the
error body, and every one of them was dropped — the capture's allowlist did not
name them, the run row stays `running` so `error_details` was never written, the
`llm_calls` rows rolled back with the run, and logging has no file handler. The
reason was recoverable from nowhere.

These tests read the file **off disk**, not the dataclass, because the question
is whether the diagnostic survives serialization — that is the step that lost it.

Offline. No provider is constructed and no network call is made; the stand-in
below is faithful because `GeminiProvider._as_llm_error` reads an SDK exception
by `getattr` and never by type.
"""

import json
from pathlib import Path

import pytest

from app.core.errors import BudgetExceededError, LLMError
from app.diagnostics import FailureKind
from app.flow.capture import (
    CAPTURE_VERSION,
    RejectedAttempt,
    sanitized_diagnostic,
    write_rejected_attempt,
)
from app.llm.gemini import GeminiProvider

#: A value that must never appear in a capture file, in any field, under any key.
SECRET_KEY = "AIzaSyTHIS-IS-NOT-A-REAL-KEY-0123456789"


class StubAPIError(Exception):
    """Stands in for `google.genai.errors.APIError`.

    The real one carries the HTTP status on `code`, the gRPC status name on
    `status`, and the parsed response body on `details`.
    """

    def __init__(self, *, code: int | None, status: str | None, body: dict | None = None) -> None:
        super().__init__(f"{code} {status}")
        self.code = code
        self.status = status
        self.details = body


def campusone_400() -> LLMError:
    """The CampusOne rejection, routed through the real provider mapping.

    Built by `GeminiProvider._as_llm_error` rather than by hand, so this tests
    what the provider actually produces instead of an assumption about it. The
    body is the shape Vertex returns for a refused `response_json_schema`; the
    run's own body was never preserved, so the prose here is representative
    while every other field is recorded fact.
    """
    return GeminiProvider._as_llm_error(
        StubAPIError(
            code=400,
            status="INVALID_ARGUMENT",
            body={
                "error": {
                    "code": 400,
                    "status": "INVALID_ARGUMENT",
                    "message": "Unable to submit request because the response schema is too complex.",
                    "details": [
                        {
                            "@type": "type.googleapis.com/google.rpc.BadRequest",
                            "fieldViolations": [
                                {
                                    "field": "generation_config.response_json_schema",
                                    "description": "schema exceeds the maximum supported complexity",
                                }
                            ],
                        }
                    ],
                }
            },
        ),
        {
            "provider": "gemini",
            "model": "gemini-3-flash-preview",
            "purpose": "flow_reconstruction_document_navigation",
            # Context keys a real call carries that must NOT be captured.
            "api_key": SECRET_KEY,
            "request": {"cloud_project": "ai-testing-agent-509802", "location": "global"},
        },
    )


def attempt_for(exc: BaseException, **overrides: object) -> RejectedAttempt:
    """A `RejectedAttempt` built the way `FlowService` builds one."""
    details = getattr(exc, "details", {}) or {}
    base: dict[str, object] = {
        "project_id": "d68c4c83-e703-46ae-9726-4c16e8f56b5c",
        "run_id": "b8b496ef-6b72-4429-ae1e-52d1d4bee62f",
        "attempt": 0,
        "purpose": "flow_reconstruction_document_navigation",
        "prompt_version": 6,
        "segment_count": 137,
        "error_type": type(exc).__name__,
        "error_code": getattr(exc, "code", "llm_error"),
        "error_message": getattr(exc, "message", str(exc)),
        "problems": [],
        "provider": details.get("provider"),
        "model": details.get("model"),
        "diagnostic": sanitized_diagnostic(exc),
    }
    return RejectedAttempt(**(base | overrides))  # type: ignore[arg-type]


def written(tmp_path: Path, exc: BaseException, **overrides: object) -> dict:
    """Write a capture and read the document back off disk."""
    path = write_rejected_attempt(tmp_path, attempt_for(exc, **overrides))
    return json.loads(path.read_text(encoding="utf-8"))


# --- the provider 400 survives ----------------------------------------------------


def test_the_campusone_400_diagnostic_survives_into_the_capture_file(tmp_path: Path) -> None:
    """The whole point: the provider's own reason is now on disk.

    Before this field existed, every assertion below except `message` was
    unavailable to anyone reading the file.
    """
    document = written(tmp_path, campusone_400())
    diagnostic = document["error"]["diagnostic"]

    assert diagnostic is not None, "the capture carried no diagnostic"
    assert diagnostic["kind"] == FailureKind.INVALID_REQUEST
    assert diagnostic["retryable"] is False, "retrying a 400 unchanged pays to be refused again"
    assert diagnostic["repairable"] is False, "the request was wrong, not the output"
    assert diagnostic["summary"] == (
        "Unable to submit request because the response schema is too complex."
    )
    assert diagnostic["evidence"]["status_code"] == 400
    assert diagnostic["evidence"]["status"] == "INVALID_ARGUMENT"
    assert diagnostic["evidence"]["field_violations"] == [
        {
            "field": "generation_config.response_json_schema",
            "description": "schema exceeds the maximum supported complexity",
        }
    ]


def test_the_generic_message_alone_is_what_the_file_used_to_carry(tmp_path: Path) -> None:
    """Pins the before-and-after, so the improvement cannot silently regress.

    `error.message` is still exactly the sanitized string it always was — that
    key's meaning is unchanged — and the actionable detail now sits beside it
    rather than nowhere.
    """
    document = written(tmp_path, campusone_400())

    assert document["error"]["message"] == "provider rejected the request (400)"
    assert "too complex" not in document["error"]["message"]
    assert "too complex" in document["error"]["diagnostic"]["summary"]


# --- nothing leaks ----------------------------------------------------------------


def test_no_credential_reaches_the_capture_file(tmp_path: Path) -> None:
    """An API key placed in the error's context must not survive anywhere.

    `app.diagnostics` applies a positive allowlist, so `api_key` is withheld
    because it is not named — not because it was matched and removed.
    """
    path = write_rejected_attempt(tmp_path, attempt_for(campusone_400()))
    blob = path.read_text(encoding="utf-8")

    assert SECRET_KEY not in blob
    assert "AIzaSy" not in blob
    assert "api_key" not in blob


def test_no_endpoint_or_request_context_reaches_the_capture_file(tmp_path: Path) -> None:
    """The `request` context key carries endpoint facts and is not allowlisted."""
    path = write_rejected_attempt(tmp_path, attempt_for(campusone_400()))
    blob = path.read_text(encoding="utf-8")

    assert "ai-testing-agent-509802" not in blob
    assert "cloud_project" not in blob
    assert "request" not in json.loads(blob)["error"]["diagnostic"]["evidence"]


def test_the_raw_exception_is_never_serialized(tmp_path: Path) -> None:
    """Only named, bounded fields — never the exception object or its repr."""
    exc = campusone_400()
    document = written(tmp_path, exc)
    diagnostic = document["error"]["diagnostic"]

    assert set(diagnostic) == {
        "kind",
        "code",
        "failure_reason",
        "summary",
        "retryable",
        "repairable",
        "billed",
        "remediation",
        "evidence",
    }
    # Every evidence value is a scalar or a flat list — nothing nested
    # unboundedly, so a chatty body cannot inflate the file.
    for value in diagnostic["evidence"].values():
        assert isinstance(value, str | int | float | bool | list) or value is None
    assert "StubAPIError(" not in json.dumps(document), "no exception repr"


def test_a_diagnostic_does_not_smuggle_raw_model_output(tmp_path: Path) -> None:
    """`raw_output` has its own top-level key and its own reasons for being there.

    It must not *also* appear inside the diagnostic, which is the part shaped for
    a browser. A caller that chooses not to capture `raw_output` must get a file
    with no model output in it at all.
    """
    echoed = "CONFIDENTIAL SOURCE TEXT the model echoed back"
    exc = LLMError(
        "the model's output did not validate",
        details={"provider": "gemini", "output_problems": [{"path": "screens.0", "msg": "bad"}]},
        raw_output=echoed,
    )

    document = written(tmp_path, exc, raw_output=None)

    assert document["raw_output"] is None
    assert echoed not in json.dumps(document)
    assert document["error"]["diagnostic"]["kind"] == FailureKind.SCHEMA_VALIDATION
    assert document["error"]["diagnostic"]["repairable"] is True


def test_raw_output_still_reaches_the_file_when_the_caller_passes_it(tmp_path: Path) -> None:
    """The control for the test above: this key's meaning is unchanged.

    The capture exists to preserve rejected output; the new field must not have
    narrowed that.
    """
    exc = LLMError("bad output", details={"output_problems": []}, raw_output='{"screens": [')

    document = written(tmp_path, exc, raw_output='{"screens": [')

    assert document["raw_output"] == '{"screens": ['


# --- existing keys and meanings are preserved -------------------------------------


def test_every_pre_existing_key_is_unchanged(tmp_path: Path) -> None:
    """Additive means additive: `capture_version` 1 readers must keep working."""
    document = written(tmp_path, campusone_400())

    assert document["capture_version"] == CAPTURE_VERSION == 1
    assert set(document) == {
        "capture_version",
        "captured_at",
        "project_id",
        "run_id",
        "attempt",
        "purpose",
        "prompt_version",
        "segment_count",
        "provider",
        "model",
        "error",
        "raw_output",
        "rejected_flow",
    }, "no top-level key was added or removed"
    assert set(document["error"]) == {"type", "code", "message", "problems", "diagnostic"}
    assert document["error"]["type"] == "LLMError"
    assert document["error"]["code"] == "llm_error"
    assert document["error"]["problems"] == []
    assert document["purpose"] == "flow_reconstruction_document_navigation"
    assert document["prompt_version"] == 6
    assert document["segment_count"] == 137


def test_the_field_is_optional_so_existing_constructions_still_work(tmp_path: Path) -> None:
    """`RejectedAttempt` is constructed positionally nowhere, but defaults matter.

    A capture written without a diagnostic reads as `null`, which is
    distinguishable from the key being absent — a reader can tell "not
    classified" from "written by an older build".
    """
    attempt = RejectedAttempt(
        project_id="p",
        run_id="r",
        attempt=0,
        purpose="flow_reconstruction",
        prompt_version=1,
        segment_count=1,
        error_type="LLMError",
        error_code="llm_error",
        error_message="x",
        problems=[],
    )

    document = json.loads(write_rejected_attempt(tmp_path, attempt).read_text(encoding="utf-8"))

    assert attempt.diagnostic is None
    assert document["error"]["diagnostic"] is None
    assert "diagnostic" in document["error"]


# --- the other failure kinds, so the field is not 400-only ------------------------


def test_a_budget_refusal_is_captured_as_spending_nothing(tmp_path: Path) -> None:
    exc = BudgetExceededError(
        "the deployment ceiling would be exceeded",
        details={"level": "deployment", "allowed": 1000.0, "would_reach": 1012.5},
    )

    diagnostic = written(tmp_path, exc)["error"]["diagnostic"]

    assert diagnostic["kind"] == FailureKind.BUDGET_REFUSED
    assert diagnostic["billed"] is False


def test_a_truncation_is_captured_as_billed_and_unrepairable(tmp_path: Path) -> None:
    """The most expensive failure there is, and the file now says so."""
    exc = LLMError(
        "the model's response was truncated",
        details={"stop_reason": "MAX_TOKENS", "max_output_tokens": 40_000, "output_tokens": 39_984},
    )

    diagnostic = written(tmp_path, exc)["error"]["diagnostic"]

    assert diagnostic["kind"] == FailureKind.TRUNCATED_OUTPUT
    assert diagnostic["billed"] is True
    assert diagnostic["retryable"] is False
    assert diagnostic["repairable"] is False


def test_the_helper_returns_none_rather_than_raising(tmp_path: Path) -> None:
    """A diagnostic must never replace the error it was trying to explain.

    If classification fails the capture is still written, because losing the
    file would cost `raw_output` too — usually the most useful part of it.
    """

    class Hostile(Exception):
        @property
        def details(self) -> dict:
            raise RuntimeError("details cannot be read")

    assert sanitized_diagnostic(Hostile()) is None

    # Constructed directly rather than through `attempt_for`, which reads
    # `exc.details` the way `FlowService` does — this exception refuses that,
    # and the point here is the helper's own contract, not the call site's.
    attempt = RejectedAttempt(
        project_id="p",
        run_id="r",
        attempt=0,
        purpose="flow_reconstruction",
        prompt_version=1,
        segment_count=1,
        error_type="Hostile",
        error_code="llm_error",
        error_message="x",
        problems=[],
        diagnostic=sanitized_diagnostic(Hostile()),
    )
    document = json.loads(write_rejected_attempt(tmp_path, attempt).read_text(encoding="utf-8"))

    assert document["error"]["diagnostic"] is None
    assert document["capture_version"] == 1, "the capture was still written"


@pytest.mark.parametrize("field", ["kind", "code", "failure_reason", "summary"])
def test_the_diagnostic_is_json_native(tmp_path: Path, field: str) -> None:
    """`FailureKind` is a `StrEnum`, so it must serialize as a plain string.

    Worth pinning: a bare `Enum` would serialize as an object or fail outright,
    and the capture writer has no custom encoder.
    """
    value = written(tmp_path, campusone_400())["error"]["diagnostic"][field]

    assert isinstance(value, str)
    assert not value.startswith("FailureKind.")
