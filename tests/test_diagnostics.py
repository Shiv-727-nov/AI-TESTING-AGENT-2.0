"""Classification and sanitization of a failure, for the processing-failure page.

Offline. No provider is constructed; the one place a vendor exception matters
uses a stand-in, because `GeminiProvider._as_llm_error` reads an SDK exception
by `getattr` and never by type — which is what makes testing it without the
vendor SDK possible at all.

Every test asserts against `app.diagnostics.diagnose`, and several assert that
it carries `app.flow.failures`' verdict through unchanged rather than forming a
second opinion.
"""

import json

import pytest

from app.core.errors import (
    AppError,
    BudgetExceededError,
    CompletenessError,
    LLMError,
    TestSuiteQualityError,
    TestSuiteSizeError,
    TraceabilityError,
)
from app.diagnostics import FailureKind, LLMDiagnostic, diagnose
from app.flow import failures
from app.llm.gemini import GeminiProvider


class StubAPIError(Exception):
    """Stands in for `google.genai.errors.APIError`.

    The real one exposes the HTTP status as `code`, the gRPC status name as
    `status`, and the parsed response body on `details`.
    `GeminiProvider._as_llm_error` reads all three with `getattr`, so this is a
    faithful stand-in and importing the vendor SDK is unnecessary.
    """

    def __init__(self, *, code: int | None, status: str | None, body: dict | None = None) -> None:
        super().__init__(f"{code} {status}")
        self.code = code
        self.status = status
        self.details = body


def body_saying(message: str, *, code: int, status: str) -> dict:
    """A provider body carrying one message, in the shape Google sends.

    Used instead of hand-setting `rejection_cause`: the cause is what
    `app.llm.provider_auth` concludes from real prose, so a test that injected
    it would assert this module against an assumption rather than against the
    classifier.
    """
    return {"error": {"code": code, "status": status, "message": message}}


def llm_error_from(
    *, code: int | None, status: str | None, body: dict | None = None, purpose: str = "x"
) -> LLMError:
    """An `LLMError` produced by the real provider mapping, not hand-built.

    Hand-building the error would test this module against an assumption about
    what `details` contains. Routing a stand-in SDK exception through
    `GeminiProvider._as_llm_error` tests it against what the provider actually
    produces.
    """
    return GeminiProvider._as_llm_error(
        StubAPIError(code=code, status=status, body=body),
        {"provider": "gemini", "purpose": purpose, "model": "gemini-3-flash-preview"},
    )


# --- provider HTTP 400: the CampusOne failure -------------------------------------


def test_the_campusone_400_is_classified_as_an_invalid_request() -> None:
    """The failure that showed `provider rejected the request (400)` and nothing else.

    `app.flow.failures` calls this `provider_error`, which is correct and not
    enough: a 400 and a 429 are both provider errors and need opposite actions.
    """
    exc = llm_error_from(
        code=400,
        status="INVALID_ARGUMENT",
        purpose="flow_reconstruction_document_navigation",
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
    )

    result = diagnose(exc)

    assert result.kind is FailureKind.INVALID_REQUEST
    assert result.failure_reason == failures.PROVIDER_ERROR, "the coarse verdict is carried through"
    assert not result.retryable, "retrying a 400 unchanged pays to be refused again"
    assert not result.repairable, "the request was wrong, not the output"
    # The provider's own prose is the actionable part, and it is already
    # restricted to fields of our request.
    assert result.summary == "Unable to submit request because the response schema is too complex."
    assert result.evidence["status_code"] == 400
    assert result.evidence["field_violations"] == [
        {
            "field": "generation_config.response_json_schema",
            "description": "schema exceeds the maximum supported complexity",
        }
    ]


def test_a_400_with_no_provider_prose_still_points_somewhere_useful() -> None:
    """The actual CampusOne case: the body was never preserved.

    With no `provider_message` and no `field_violations` there is nothing to
    quote, so the remediation names the offline check that can measure the
    request instead of inventing a cause.
    """
    result = diagnose(llm_error_from(code=400, status="INVALID_ARGUMENT"))

    assert result.kind is FailureKind.INVALID_REQUEST
    assert result.summary == "The provider rejected the request as malformed."
    assert any("request_guard" in line for line in result.remediation)


# --- transient provider failures --------------------------------------------------


@pytest.mark.parametrize(
    ("code", "status"),
    [
        (429, "RESOURCE_EXHAUSTED"),
        (503, "UNAVAILABLE"),
        (500, "INTERNAL"),
        (504, "DEADLINE_EXCEEDED"),
    ],
)
def test_a_transient_provider_failure_is_retryable_and_not_repairable(
    code: int, status: str
) -> None:
    result = diagnose(llm_error_from(code=code, status=status))

    assert result.kind is FailureKind.RETRYABLE_PROVIDER
    assert result.retryable
    assert not result.repairable


def test_a_transport_failure_with_no_status_is_retryable() -> None:
    """A timeout before any response exists carries no code and no status."""
    result = diagnose(llm_error_from(code=None, status=None))

    assert result.kind is FailureKind.RETRYABLE_PROVIDER
    assert result.retryable


def test_a_credential_rejection_is_a_configuration_problem_not_a_retry() -> None:
    """A genuine credential rejection still reads as one, and still is not retried."""
    result = diagnose(llm_error_from(code=401, status="UNAUTHENTICATED"))

    assert result.kind is FailureKind.UNSUPPORTED_MODEL_CONFIG
    assert not result.retryable
    assert "credential" in result.summary.lower()


def test_a_bare_permission_refusal_does_not_claim_a_credential_problem() -> None:
    """**The reported mis-diagnosis.**

    Every 401 and 403 used to answer "The provider rejected this deployment's
    credentials." A 403 says the caller was identified and is not permitted;
    with no cause recorded, the summary says that much and no more rather than
    naming a credential that may be perfectly valid.
    """
    result = diagnose(llm_error_from(code=403, status="PERMISSION_DENIED"))

    assert result.kind is FailureKind.UNSUPPORTED_MODEL_CONFIG
    assert not result.retryable
    assert "credential" not in result.summary.lower()


def test_depleted_credits_are_not_reported_as_retryable() -> None:
    """The 2026-12-21 failure: a billing refusal told the operator to retry.

    A reconstruction was refused with **402 `RESOURCE_EXHAUSTED`** and
    `Your prepayment credits are depleted`. `RESOURCE_EXHAUSTED` is in
    `_RETRYABLE_STATUSES` — correctly, because it is also the rate-limit
    status — so the retryable branch claimed `retryable: true` and advised
    "wait and send the same request again; nothing about it needs to change".

    Waiting does not restore a depleted balance. `app.llm.provider_auth` had
    already classified the refusal as `billing_blocked`, which carries accurate
    guidance in `_AUTH_GUIDANCE`, and that verdict was being discarded by a
    status-code check further up. The cause now outranks the status.
    """
    result = diagnose(
        llm_error_from(
            code=402,
            status="RESOURCE_EXHAUSTED",
            body=body_saying(
                "Your prepayment credits are depleted. Please go to AI Studio at "
                "https://aistudio.google.com/projects to manage your project and billing.",
                code=402,
                status="RESOURCE_EXHAUSTED",
            ),
        )
    )

    assert result.evidence["rejection_cause"] == "billing_blocked"
    assert result.evidence["auth_failure"] is False, "the credential is not implicated"
    assert not result.retryable, "a depleted balance is not restored by waiting"
    assert not result.repairable

    guidance = " ".join(result.remediation).lower()
    assert "wait and send the same request again" not in guidance
    assert "billing" in guidance or "spending limit" in guidance


def test_a_rate_limit_is_still_retryable() -> None:
    """The fix must not make every `RESOURCE_EXHAUSTED` permanent.

    The status genuinely does mean "slow down" when the cause is a rate limit,
    and that case has to keep its retry.
    """
    result = diagnose(
        llm_error_from(
            code=429,
            status="RESOURCE_EXHAUSTED",
            body=body_saying(
                "Quota exceeded: requests per minute.", code=429, status="RESOURCE_EXHAUSTED"
            ),
        )
    )

    assert result.retryable, "a rate limit is the retryable case this branch is for"
    assert result.kind is FailureKind.RETRYABLE_PROVIDER


def test_a_spend_cap_refusal_sends_the_operator_to_the_spending_limit() -> None:
    """The failure this work came from, as the operator sees it.

    A 30-page PDF reconstruction was refused with "provider rejected the
    credentials" when Vertex had said `Spend cap breached for project: …`. The
    credential was valid - ADC loaded, a token refresh was accepted, and a call
    had succeeded one second earlier in the same run. The summary now names the
    spending limit, and the remediation deliberately does **not** mention
    credentials: sending an operator to check a working key is what cost the
    debugging session.
    """
    result = diagnose(
        llm_error_from(
            code=403,
            status="PERMISSION_DENIED",
            body=body_saying(
                "Spend cap breached for project: projects/118508277519 for "
                "service: aiplatform.googleapis.com",
                code=403,
                status="PERMISSION_DENIED",
            ),
        )
    )

    assert not result.retryable, "raising a spend cap is not a retry"
    assert "spending limit" in result.summary.lower()
    guidance = " ".join(result.remediation).lower()
    assert "spending limit" in guidance or "billing" in guidance
    assert "replace the configured credential" not in guidance


#: The body Google actually returned on 2026-12-20, trimmed to the two entries
#: that matter. Kept verbatim rather than paraphrased: the point of the test is
#: that *this* shape is read, and a paraphrase would assert the parser against
#: an assumption about it.
BLOCKED_API_BODY = {
    "error": {
        "code": 403,
        "status": "PERMISSION_DENIED",
        "message": (
            "Requests to this API generativelanguage.googleapis.com method "
            "google.ai.generativelanguage.v1beta.GenerativeService.GenerateContent "
            "are blocked."
        ),
        "details": [
            {
                "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                "reason": "API_KEY_SERVICE_BLOCKED",
                "domain": "googleapis.com",
                "metadata": {
                    "methodName": (
                        "google.ai.generativelanguage.v1beta."
                        "GenerativeService.GenerateContent"
                    ),
                    "consumer": "projects/118508277519",
                    "apiName": "generativelanguage.googleapis.com",
                    "service": "generativelanguage.googleapis.com",
                },
            },
            {
                "@type": "type.googleapis.com/google.rpc.LocalizedMessage",
                "locale": "en-US",
                "message": "Requests to this API ... are blocked.",
            },
        ],
    }
}


def test_the_provider_s_own_reason_code_is_recorded() -> None:
    """`API_KEY_SERVICE_BLOCKED`, the token the body carried and nothing read.

    `_provider_reason` lifted `error.message` and `fieldViolations` and left
    `google.rpc.ErrorInfo.reason` behind, so the one machine-readable statement
    of *why* - the token an operator can look up in Google's documentation -
    never reached the stored diagnostic. The prose matched no phrase, so the
    cause fell back to the generic 403 and the body's own answer was discarded.
    """
    error = llm_error_from(code=403, status="PERMISSION_DENIED", body=BLOCKED_API_BODY)

    assert error.details["provider_reason_code"] == "API_KEY_SERVICE_BLOCKED"
    assert diagnose(error).evidence["provider_reason_code"] == "API_KEY_SERVICE_BLOCKED"


def test_a_reason_code_survives_a_withheld_credential_body() -> None:
    """A credential refusal withholds its prose and keeps the slug.

    The body is withheld for an authentication cause because prose can echo a
    key. The reason code cannot: it is a closed token, character-checked before
    it is stored. Keeping it is what tells `API_KEY_INVALID` (issue a new key)
    from `ACCESS_TOKEN_EXPIRED` (re-authenticate) - which a withheld body makes
    the same refusal.
    """
    error = llm_error_from(
        code=401,
        status="UNAUTHENTICATED",
        body={
            "error": {
                "code": 401,
                "status": "UNAUTHENTICATED",
                "message": "API key not valid. Please pass a valid API key.",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "API_KEY_INVALID",
                        "domain": "googleapis.com",
                    }
                ],
            }
        },
    )

    assert error.details["auth_failure"] is True
    assert "provider_message" not in error.details, "prose about a credential stays out"
    assert error.details["provider_reason_code"] == "API_KEY_INVALID"


def test_a_reason_that_is_not_a_slug_is_not_stored() -> None:
    """Still a field of a response body, so it is checked rather than trusted."""
    error = llm_error_from(
        code=403,
        status="PERMISSION_DENIED",
        body={
            "error": {
                "code": 403,
                "status": "PERMISSION_DENIED",
                "message": "refused",
                "details": [
                    {
                        "@type": "type.googleapis.com/google.rpc.ErrorInfo",
                        "reason": "a whole sentence, which is not a reason code",
                    }
                ],
            }
        },
    )

    assert "provider_reason_code" not in error.details


def test_a_blocked_generative_language_api_sends_the_operator_to_the_api_key() -> None:
    """The 2026-12-20 PDF reconstruction failure, as the operator sees it.

    `flow_reconstruction_document_screens` was refused with 403
    `PERMISSION_DENIED` on `generativelanguage.googleapis.com` - the AI Studio
    endpoint, reached with an API key. The key was accepted (no 401, no
    `API_KEY_INVALID`), so the remedy is the key's *project* and the key's own
    API restrictions, not a new key.

    Two things are asserted: that the cause is a permission one and never a
    credential one, and that the guidance names the Generative Language API -
    without which the only advice an operator got was "grant the calling
    principal access", which has no meaning for an API-key call.
    """
    result = diagnose(
        llm_error_from(
            code=403,
            status="PERMISSION_DENIED",
            body=body_saying(
                "Requests to this API generativelanguage.googleapis.com method "
                "google.ai.generativelanguage.v1beta.GenerativeService.GenerateContent "
                "are blocked.",
                code=403,
                status="PERMISSION_DENIED",
            ),
        )
    )

    assert not result.retryable, "a blocked API does not become unblocked by asking again"
    assert not result.repairable, "nothing about the output was wrong"
    assert result.evidence["rejection_cause"] == "insufficient_permission"
    assert result.evidence["auth_failure"] is False, "the credential was accepted"

    guidance = " ".join(result.remediation).lower()
    assert "generativelanguage.googleapis.com" in guidance
    assert "api restrictions" in guidance
    assert "re-issuing" in guidance or "replacing" in guidance, "it says what NOT to do"


def test_a_refusal_records_which_gemini_endpoint_it_came_from() -> None:
    """`evidence.endpoint` decides which of the two remedies applies.

    A 403 on Vertex is an IAM grant; a 403 on AI Studio is the API key's own
    project. The two are indistinguishable from the status, so the endpoint has
    to travel with the diagnostic - and it did not, because `app.llm.gemini`
    recorded it only inside the nested `request` map that this module withholds.
    """
    error = LLMError(
        "provider rejected the credentials",
        details={
            "provider": "gemini",
            "purpose": "flow_reconstruction_document_screens",
            "model": "gemini-3-flash-preview",
            "status_code": 403,
            "status": "PERMISSION_DENIED",
            "rejection_cause": "insufficient_permission",
            "auth_failure": False,
            "endpoint": "ai_studio",
            "auth": "api_key",
        },
    )

    evidence = diagnose(error).evidence

    assert evidence["endpoint"] == "ai_studio"
    assert evidence["auth"] == "api_key"


def test_each_authorisation_cause_names_its_own_remedy() -> None:
    """Distinct causes must not collapse back into one sentence.

    The point of recording a cause is that the next step differs, so two causes
    sharing advice would be one cause reported twice. Asserted over the table
    rather than through a provider, because it is a property of the table.
    """
    from app.diagnostics import _AUTH_GUIDANCE

    summaries = [summary for summary, _ in _AUTH_GUIDANCE.values()]
    remedies = [" ".join(steps) for _, steps in _AUTH_GUIDANCE.values()]

    assert len(set(summaries)) == len(summaries), "two causes share a summary"
    assert len(set(remedies)) == len(remedies), "two causes share a remedy"
    # And the one that matters: nothing about billing sends a reader to a key.
    billing_summary, billing_steps = _AUTH_GUIDANCE["billing_blocked"]
    assert "credential" in billing_summary, "it says what is *not* implicated"
    assert "credential" not in " ".join(billing_steps).replace(
        "credential is not implicated and does not need changing", ""
    )


def test_every_rejection_cause_the_classifier_can_report_is_covered() -> None:
    """A new cause cannot be added without deciding what to tell an operator.

    The uncovered ones are deliberate: a rate limit, a timeout, a network
    failure, a server error, a bad request and an unreadable refusal are all
    handled by their own branches above this table, not as authorisation.
    """
    from app.diagnostics import _AUTH_GUIDANCE
    from app.llm.provider_auth import RejectionCause

    handled_elsewhere = {
        RejectionCause.RATE_LIMITED,
        RejectionCause.TIMEOUT,
        RejectionCause.NETWORK,
        RejectionCause.SERVICE_FAILURE,
        RejectionCause.BAD_REQUEST,
        RejectionCause.UNKNOWN,
    }
    expected = {cause.value for cause in RejectionCause} - {
        cause.value for cause in handled_elsewhere
    }

    assert set(_AUTH_GUIDANCE) == expected


# --- unsupported model configuration ----------------------------------------------


def test_an_unsupported_thinking_level_is_a_configuration_problem() -> None:
    """Raised before any call, so it carries a level and no status at all.

    Classified from `details` alone - the presence of `thinking_level` with no
    status - rather than by matching the message, which is the constraint
    `app.flow.failures` keeps and this module inherits.
    """
    exc = LLMError(
        "model 'some-model' does not support a thinking level, but 'high' was requested",
        details={"provider": "gemini", "purpose": "flow_stage1", "thinking_level": "high"},
    )

    result = diagnose(exc)

    assert result.kind is FailureKind.UNSUPPORTED_MODEL_CONFIG
    assert not result.retryable
    assert not result.repairable
    assert result.evidence["thinking_level"] == "high"


# --- truncation -------------------------------------------------------------------


def test_a_truncated_response_is_neither_retryable_nor_repairable() -> None:
    """The distinction that stops a cut-off answer being re-asked at the same ceiling.

    This is the most expensive failure there is: it was generated and billed.
    """
    exc = LLMError(
        "the model's response was truncated",
        details={
            "provider": "gemini",
            "purpose": "test_generation_repair",
            "stop_reason": "MAX_TOKENS",
            "max_output_tokens": 40_000,
            "output_tokens": 39_984,
        },
    )

    result = diagnose(exc)

    assert result.kind is FailureKind.TRUNCATED_OUTPUT
    assert result.failure_reason == failures.OUTPUT_TRUNCATED
    assert not result.retryable
    assert not result.repairable
    assert result.billed is True, "a truncated response was generated, so it was billed"
    assert any("billed" in line for line in result.remediation)


# --- malformed structured output --------------------------------------------------


def test_malformed_output_is_repairable_and_not_retryable() -> None:
    """A response that arrived and failed the contract. The one repairable kind."""
    exc = LLMError(
        "the model's output did not validate",
        details={
            "provider": "gemini",
            "purpose": "flow_reconstruction_document_screens",
            "output_problems": [
                {"path": "screens.1.elements.1.source_refs", "msg": "Field required"}
            ],
            "problem_count": 1,
        },
        raw_output='{"screens": [',
    )

    result = diagnose(exc)

    assert result.kind is FailureKind.SCHEMA_VALIDATION
    assert result.failure_reason == failures.VALIDATION_FAILED
    assert result.repairable
    assert not result.retryable


def test_an_exhausted_repair_loop_is_no_longer_repairable() -> None:
    """`retries_exhausted` is the caller's fact and is passed straight through."""
    exc = LLMError(
        "the model's output did not validate",
        details={"provider": "gemini", "output_problems": [{"path": "a", "msg": "b"}]},
        raw_output="{",
    )

    result = diagnose(exc, retries_exhausted=True)

    assert result.kind is FailureKind.SCHEMA_VALIDATION
    assert result.failure_reason == failures.RETRIES_EXHAUSTED
    assert not result.repairable


def test_a_traceability_failure_is_repairable() -> None:
    result = diagnose(TraceabilityError("a claim cites no evidence", details={"missing_refs": 3}))

    assert result.kind is FailureKind.SCHEMA_VALIDATION
    assert result.repairable


def test_a_completeness_failure_is_repairable() -> None:
    result = diagnose(CompletenessError("evidence is unrepresented", details={"problem_count": 7}))

    assert result.kind is FailureKind.SCHEMA_VALIDATION
    assert result.repairable


def test_an_oversized_suite_is_a_validation_failure_that_is_not_repairable() -> None:
    """`TestSuiteSizeError` is deliberately non-repairable, per its own docstring.

    Checked explicitly because it subclasses `TestSuiteValidationError`, and the
    base class's repairable classification must not capture it: re-asking a
    model that already wrote too much costs a second full generation.
    """
    result = diagnose(TestSuiteSizeError("the suite overran its caps", details={"limit": 200}))

    assert result.kind is FailureKind.SCHEMA_VALIDATION
    assert not result.repairable
    assert any("smaller request" in line for line in result.remediation)


def test_a_quality_failure_stays_repairable() -> None:
    """The sibling that *is* repairable, so the size case is not over-matched."""
    result = diagnose(
        TestSuiteQualityError("a step is not executable", details={"problem_count": 4})
    )

    assert result.kind is FailureKind.SCHEMA_VALIDATION
    assert result.repairable


# --- budget refusal ---------------------------------------------------------------


def test_a_budget_refusal_is_reported_as_spending_nothing() -> None:
    """Nothing was sent, so nothing was billed - and the page must say so.

    Treating a budget refusal as a provider fault sends someone to the Google
    console to debug a number that lives in this repository.
    """
    exc = BudgetExceededError(
        "the deployment ceiling would be exceeded",
        details={
            "level": "deployment",
            "limit": "cost_inr",
            "allowed": 1000.0,
            "would_reach": 1012.5,
        },
    )

    result = diagnose(exc)

    assert result.kind is FailureKind.BUDGET_REFUSED
    assert result.failure_reason == failures.BUDGET_REFUSED
    assert result.billed is False
    assert not result.retryable
    assert not result.repairable
    assert result.evidence["would_reach"] == 1012.5


# --- safe sanitization ------------------------------------------------------------


def test_raw_model_output_never_reaches_the_ui_payload() -> None:
    """`LLMError.raw_output` is in-memory-only and must stay that way.

    Its presence is read to classify; its content is never copied.
    """
    secret = "CONFIDENTIAL DOCUMENT TEXT the model echoed back"
    exc = LLMError(
        "the model's output did not validate",
        details={"provider": "gemini", "output_problems": [{"path": "a", "msg": "b"}]},
        raw_output=secret,
    )

    payload = json.dumps(diagnose(exc).to_ui_payload())

    assert secret not in payload
    assert "CONFIDENTIAL" not in payload


def test_unlisted_detail_keys_are_withheld_by_default() -> None:
    """A positive allowlist: a key added upstream later does not leak.

    `request` is a real key `app.llm.gemini` puts in its context and it carries
    endpoint facts; `prompt` and `api_key` are the shapes that must never
    appear whatever a future caller does.
    """
    exc = LLMError(
        "the provider rejected the request (400)",
        details={
            "provider": "gemini",
            "status_code": 400,
            "api_key": "AIzaSyNOT-A-REAL-KEY",
            "prompt": "the full prompt including document text",
            "request": {"cloud_project": "ai-testing-agent-509802"},
            "some_future_key": "added later by another caller",
        },
    )

    payload = diagnose(exc).to_ui_payload()
    blob = json.dumps(payload)

    assert payload["evidence"]["status_code"] == 400
    for withheld in ("api_key", "prompt", "request", "some_future_key"):
        assert withheld not in payload["evidence"]
    assert "AIzaSy" not in blob
    assert "document text" not in blob
    assert "ai-testing-agent-509802" not in blob


def test_a_non_application_exception_copies_only_its_class_name() -> None:
    """An arbitrary exception may carry anything, including document content."""

    class Leaky(RuntimeError):
        pass

    payload = diagnose(Leaky("row 12 of the confidential spreadsheet")).to_ui_payload()

    assert payload["kind"] == FailureKind.UNKNOWN_INTERNAL
    assert payload["evidence"] == {"error_type": "Leaky"}
    assert "confidential" not in json.dumps(payload)


def test_long_provider_prose_is_clipped() -> None:
    exc = llm_error_from(
        code=400,
        status="INVALID_ARGUMENT",
        body={"error": {"message": "x" * 5_000}},
    )

    result = diagnose(exc)

    assert len(result.summary) <= 401, "clipped, with the ellipsis"


def test_the_ui_payload_is_json_serializable_for_every_kind() -> None:
    """A payload that cannot be serialized cannot reach a browser."""
    seen = set()
    for exc in (
        llm_error_from(code=400, status="INVALID_ARGUMENT"),
        llm_error_from(code=429, status="RESOURCE_EXHAUSTED"),
        LLMError("truncated", details={"stop_reason": "MAX_TOKENS"}),
        LLMError("bad output", details={"output_problems": []}, raw_output="{"),
        LLMError("no thinking", details={"thinking_level": "high"}),
        BudgetExceededError("refused", details={"level": "run"}),
        AppError("something else"),
        RuntimeError("not ours"),
    ):
        result = diagnose(exc)
        json.dumps(result.to_ui_payload())
        seen.add(result.kind)

    assert FailureKind.UNKNOWN_INTERNAL in seen
    assert len(seen) >= 6, f"only reached {sorted(seen)}"


# --- the contract with app.flow.failures ------------------------------------------


def test_every_coarse_reason_maps_to_exactly_one_kind_family() -> None:
    """The refinement must not contradict the verdict it refines.

    `diagnose` is allowed to split `provider_error` and nothing else. If a
    future edit reclassified, say, a truncation as retryable, the two layers
    would disagree about the same failure and this is where that shows.
    """
    cases: list[tuple[BaseException, str, FailureKind]] = [
        (BudgetExceededError("x"), failures.BUDGET_REFUSED, FailureKind.BUDGET_REFUSED),
        (
            LLMError("x", details={"stop_reason": "MAX_TOKENS"}),
            failures.OUTPUT_TRUNCATED,
            FailureKind.TRUNCATED_OUTPUT,
        ),
        (
            LLMError("x", details={"output_problems": []}),
            failures.VALIDATION_FAILED,
            FailureKind.SCHEMA_VALIDATION,
        ),
        (TraceabilityError("x"), failures.VALIDATION_FAILED, FailureKind.SCHEMA_VALIDATION),
    ]
    for exc, expected_reason, expected_kind in cases:
        result = diagnose(exc)
        assert failures.classify_failure(exc) == expected_reason
        assert result.failure_reason == expected_reason
        assert result.kind is expected_kind


def test_only_provider_error_is_split_into_several_kinds() -> None:
    """Pins the one place this module adds resolution."""
    kinds = {
        diagnose(llm_error_from(code=code, status=status)).kind
        for code, status in (
            (400, "INVALID_ARGUMENT"),
            (429, "RESOURCE_EXHAUSTED"),
            (403, "PERMISSION_DENIED"),
        )
    }

    assert kinds == {
        FailureKind.INVALID_REQUEST,
        FailureKind.RETRYABLE_PROVIDER,
        FailureKind.UNSUPPORTED_MODEL_CONFIG,
    }
    for code, status in ((400, "INVALID_ARGUMENT"), (429, "RESOURCE_EXHAUSTED")):
        assert failures.classify_failure(llm_error_from(code=code, status=status)) == (
            failures.PROVIDER_ERROR
        ), "all of them are one reason upstream"


def test_the_diagnostic_is_frozen() -> None:
    """A diagnostic is a record of what happened, not a mutable accumulator."""
    result = diagnose(BudgetExceededError("x"))

    assert isinstance(result, LLMDiagnostic)
    with pytest.raises((AttributeError, TypeError)):
        result.retryable = True  # type: ignore[misc]


# --- invalid screen IDs -----------------------------------------------------------


def test_an_invalid_screen_id_surfaces_as_a_repairable_validation_failure() -> None:
    """The Toolshop shape: a URL route where an `Identifier` was required.

    Run e115c644 lost a complete 20,080-token stage-1 reconstruction to four
    `/` characters. The classification that matters is `repairable`: the request
    was accepted and the output was wrong, so a bounded re-ask has something to
    correct — unlike the CampusOne 400 above, where the request itself was
    refused.
    """
    from pydantic import ValidationError

    from app.schemas.flow import Screen

    with pytest.raises(ValidationError) as caught:
        Screen.model_validate(
            {"screen_id": "product/01m5ma4df9tq943phdsdqt5qwy", "name": "Product"}
        )
    paths = [".".join(str(p) for p in err["loc"]) for err in caught.value.errors()]
    assert "screen_id" in paths, "the real contract is what rejects a route shape"

    exc = LLMError(
        "the model's output did not validate",
        details={
            "provider": "gemini",
            "purpose": "flow_reconstruction_stage1",
            "output_problems": [
                {"path": path, "msg": "String should match pattern"} for path in paths
            ],
            "problem_count": len(paths),
        },
        raw_output='{"screens": [{"screen_id": "product/01m5ma4df9tq943phdsdqt5qwy"}]}',
    )

    result = diagnose(exc)

    assert result.kind is FailureKind.SCHEMA_VALIDATION
    assert result.repairable, "a rejected output is the one kind a repair addresses"
    assert not result.retryable
    # The offending ID came back inside `raw_output`, which must not be exposed.
    assert "01m5ma4df9tq943phdsdqt5qwy" not in json.dumps(result.to_ui_payload())
