"""What a provider refusal means, and that it is never guessed as a credential.

**The failure these tests exist for.** A 30-page PDF reconstruction was refused
with `provider rejected the credentials`. Nothing was wrong with the
credentials: Application Default Credentials loaded, Google accepted a token
refresh, the ADC-discovered project matched the configured one, and a live call
had succeeded one second earlier in the same run. Vertex had said

    Spend cap breached for project: projects/… for service: aiplatform.googleapis.com

which arrives as HTTP 403 `PERMISSION_DENIED`. `app.llm.gemini` mapped every
401 *and* 403 to a credential rejection, and then skipped the provider's own
message for exactly that classification - so the one sentence naming the real
remedy was discarded by the code that had mislabelled it.

Two defects, therefore, compounding: a classification that could not tell
authorisation from billing, and a redaction rule keyed on the mistaken label.

**What is asserted here.** That the cause of a refusal is decided from what the
provider actually said, identically for every provider; that a 403 is never
reported as a credential problem without evidence; that the message survives
when it is safe and is withheld when it is not; and that no secret reaches a
stored error on any path.

Offline: no SDK, no network, no credential. `app.llm.provider_auth` is pure,
and the provider paths are driven by locally-built exceptions shaped like the
SDKs', the way the existing provider tests already do it.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.config import Settings
from app.core.errors import LLMError
from app.llm.anthropic import AnthropicProvider
from app.llm.gemini import GeminiProvider
from app.llm.openrouter import OpenRouterProvider
from app.llm.provider_auth import (
    AUTH_FAILURE_CAUSES,
    AuthMethod,
    RejectionCause,
    classify_rejection,
    mentions_credential,
    message_for,
    redact,
)

#: The exact sentence Vertex returned, from the failed run's own 403. Kept
#: verbatim because every phrase rule here is answerable from it.
SPEND_CAP = (
    "Spend cap breached for project: projects/118508277519 for service: "
    "aiplatform.googleapis.com. Correlation id: -3550793228035774639"
)

GOOGLE_KEY = "AIza-not-a-real-key-value-0123456789"


# --- 1. the reported failure --------------------------------------------------


def test_a_breached_spend_cap_is_not_a_credential_problem() -> None:
    """**The defect, as one assertion.**

    Same status code as a genuine authorisation failure, entirely different
    remedy. Reported as a credential rejection, an operator rotates a working
    key and the run fails again.
    """
    cause = classify_rejection(
        status_code=403, status="PERMISSION_DENIED", provider_message=SPEND_CAP
    )

    assert cause is RejectionCause.BILLING_BLOCKED
    assert cause not in AUTH_FAILURE_CAUSES
    assert "credential" not in message_for(cause)
    assert "spending limit" in message_for(cause)


def test_a_bare_403_names_authorisation_and_not_the_credential() -> None:
    """With no prose to read, the honest answer is the narrower one.

    The caller *was* identified - that is what distinguishes 403 from 401 - so
    naming the credential would assert something the provider did not say.
    """
    cause = classify_rejection(status_code=403, status="PERMISSION_DENIED")

    assert cause is RejectionCause.INSUFFICIENT_PERMISSION
    assert cause not in AUTH_FAILURE_CAUSES
    assert "credential" not in message_for(cause)


def test_a_401_is_still_a_credential_rejection() -> None:
    """The one status that *is* inherently about the credential, unchanged.

    The fix must not overcorrect: a provider that could not establish who is
    calling is telling us about the credential, and that wording is kept.
    """
    cause = classify_rejection(status_code=401, status="UNAUTHENTICATED")

    assert cause is RejectionCause.INVALID_CREDENTIAL
    assert cause in AUTH_FAILURE_CAUSES
    assert message_for(cause) == "provider rejected the credentials"


# --- 2. every cause, from prose a provider really sends -----------------------


@pytest.mark.parametrize(
    ("message", "expected"),
    [
        (SPEND_CAP, RejectionCause.BILLING_BLOCKED),
        ("Billing account for project 1234 is not open.", RejectionCause.BILLING_BLOCKED),
        ("The caller does not have permission", RejectionCause.INSUFFICIENT_PERMISSION),
        (
            "Vertex AI API has not been used in project 1234 before or it is disabled.",
            RejectionCause.SERVICE_DISABLED,
        ),
        ("Unsupported location for this request.", RejectionCause.INVALID_LOCATION),
        (
            "Publisher Model `publishers/google/models/x` not found.",
            RejectionCause.UNSUPPORTED_MODEL,
        ),
        (
            "Your credentials have expired. Please reauthenticate.",
            RejectionCause.EXPIRED_CREDENTIAL,
        ),
        (
            "API keys are not supported by this API. Expected OAuth2 access token.",
            RejectionCause.WRONG_AUTH_MODE,
        ),
    ],
)
def test_the_providers_own_words_decide_which_403_it_is(
    message: str, expected: RejectionCause
) -> None:
    """A 403 covers at least six different operator actions.

    Google distinguishes them in prose and nowhere else, so prose is read -
    only to *subdivide* a status that is already ambiguous, never to override
    one that is not.
    """
    assert (
        classify_rejection(status_code=403, status="PERMISSION_DENIED", provider_message=message)
        is expected
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"status_code": 402}, RejectionCause.BILLING_BLOCKED),
        ({"status_code": 429, "status": "RESOURCE_EXHAUSTED"}, RejectionCause.RATE_LIMITED),
        ({"status_code": 503}, RejectionCause.SERVICE_FAILURE),
        ({"status_code": 500, "status": "INTERNAL"}, RejectionCause.SERVICE_FAILURE),
        ({"status_code": 504, "status": "DEADLINE_EXCEEDED"}, RejectionCause.TIMEOUT),
        ({"status_code": 408}, RejectionCause.TIMEOUT),
        ({"status_code": 400, "status": "INVALID_ARGUMENT"}, RejectionCause.BAD_REQUEST),
        ({"status_code": 404}, RejectionCause.UNSUPPORTED_MODEL),
        ({"exception_names": {"APITimeoutError"}}, RejectionCause.TIMEOUT),
        ({"exception_names": {"APIConnectionError"}}, RejectionCause.NETWORK),
        ({}, RejectionCause.UNKNOWN),
    ],
)
def test_every_other_status_keeps_its_own_meaning(
    kwargs: dict[str, Any], expected: RejectionCause
) -> None:
    """The statuses that were already right must stay right.

    A fix that sharpened 403 at the cost of collapsing timeouts into
    connection failures would be a net loss; that exact regression happened
    once here and these are what caught it.
    """
    assert classify_rejection(**kwargs) is expected


def test_a_rate_limit_that_is_really_a_spend_cap_is_read_as_one() -> None:
    """A quota message and a spend cap both arrive at 429 on some projects.

    Waiting is the remedy for one and useless for the other, so the prose
    decides even at a status whose default is retryable.
    """
    cause = classify_rejection(
        status_code=429,
        status="RESOURCE_EXHAUSTED",
        provider_message="Spend cap breached for project: projects/1",
    )

    assert cause is RejectionCause.BILLING_BLOCKED


def test_a_timeout_is_not_a_connection_failure() -> None:
    """`APITimeoutError` subclasses `APIConnectionError` in the OpenAI SDKs.

    The more specific name has to win, or every timeout reads as a network
    fault and points an operator at the wrong thing.
    """
    both = {"APITimeoutError", "APIConnectionError", "Exception"}

    assert classify_rejection(exception_names=both) is RejectionCause.TIMEOUT


def test_an_incidental_mention_of_a_location_is_not_a_location_error() -> None:
    """Phrase matching must not be greedy.

    A bare "location" once matched, so a quota message that happened to name
    one was reported as a misconfigured region. A misidentified cause is worse
    than an unidentified one.
    """
    cause = classify_rejection(
        status_code=429,
        status="RESOURCE_EXHAUSTED",
        provider_message="Quota exceeded for model in location global",
    )

    assert cause is RejectionCause.RATE_LIMITED


# --- 3. missing is a refinement, not a trump card -----------------------------


def test_no_configured_credential_sharpens_an_invalid_one() -> None:
    """ "Missing" is more useful than "invalid" when nothing was configured."""
    assert (
        classify_rejection(status_code=401, status="UNAUTHENTICATED", credential_configured=False)
        is RejectionCause.MISSING_CREDENTIAL
    )


@pytest.mark.parametrize(
    ("kwargs", "expected"),
    [
        ({"status_code": 429, "status": "RESOURCE_EXHAUSTED"}, RejectionCause.RATE_LIMITED),
        ({"status_code": 503}, RejectionCause.SERVICE_FAILURE),
        (
            {"status_code": 403, "status": "PERMISSION_DENIED"},
            RejectionCause.INSUFFICIENT_PERMISSION,
        ),
        ({"exception_names": {"APITimeoutError"}}, RejectionCause.TIMEOUT),
    ],
)
def test_no_configured_credential_decides_nothing_else(
    kwargs: dict[str, Any], expected: RejectionCause
) -> None:
    """It refines one cause and must not pre-empt the rest.

    Checked first, it reported "no credential is configured" for a rate limit,
    a timeout and a server error alike - the absence of a key says nothing
    about why a provider that *answered* said what it said.
    """
    assert classify_rejection(**kwargs, credential_configured=False) is expected


# --- 4. one vocabulary across providers ---------------------------------------


def gemini_details(**kwargs: Any) -> dict[str, Any]:
    exc = type("ClientError", (Exception,), {})("x")
    exc.code = kwargs.get("code")  # type: ignore[attr-defined]
    exc.status = kwargs.get("status")  # type: ignore[attr-defined]
    exc.details = kwargs.get("body")  # type: ignore[attr-defined]
    return GeminiProvider._as_llm_error(exc, {"provider": "gemini"}).details


def anthropic_details(status_code: int | None, name: str = "APIStatusError") -> dict[str, Any]:
    exc = type(name, (Exception,), {})("x")
    exc.status_code = status_code  # type: ignore[attr-defined]
    return AnthropicProvider._as_llm_error(exc, {"provider": "anthropic"}).details


def openrouter_details(status_code: int | None, name: str = "APIStatusError") -> dict[str, Any]:
    exc = type(name, (Exception,), {})("x")
    exc.status_code = status_code  # type: ignore[attr-defined]
    return OpenRouterProvider._as_llm_error(exc, {"provider": "openrouter"}).details


@pytest.mark.parametrize("status_code", [403, 429, 500, 402, 404])
def test_all_three_providers_agree_on_what_a_status_means(status_code: int) -> None:
    """**The inconsistency this consolidation removed.**

    Before, `openrouter` separated billing, permission and authentication;
    `anthropic` treated 401 as credentials and said nothing about 403; `gemini`
    called both credentials. A refusal's meaning is a property of the refusal,
    not of which client received it.

    401 is excluded deliberately and covered below: its cause is *refined* by
    whether a credential is configured, which genuinely differs per provider
    in a given deployment. That is the one input a response cannot supply.
    """
    causes = {
        gemini_details(code=status_code)["rejection_cause"],
        anthropic_details(status_code)["rejection_cause"],
        openrouter_details(status_code)["rejection_cause"],
    }

    assert len(causes) == 1, f"status {status_code} means {causes} depending on the client"


@pytest.mark.parametrize("configured", [True, False])
def test_a_401_means_the_same_to_every_provider_given_the_same_configuration(
    configured: bool,
) -> None:
    """Holding the one local input equal, the three agree there too.

    The providers differ at 401 only because one of them is on Application
    Default Credentials - where a credential cannot be missing - while the
    others have no key set. That is the refinement doing its job, not three
    opinions about a status code.
    """
    cause = classify_rejection(
        status_code=401, status="UNAUTHENTICATED", credential_configured=configured
    )

    assert cause is (
        RejectionCause.INVALID_CREDENTIAL if configured else RejectionCause.MISSING_CREDENTIAL
    )
    assert cause in AUTH_FAILURE_CAUSES


def test_every_provider_records_a_cause_from_the_shared_vocabulary() -> None:
    """No client may invent a cause of its own.

    The value is read by `app.diagnostics` to choose what to tell an operator,
    so a provider-local slug would silently fall through to the cautious
    default and lose the diagnosis.
    """
    known = {cause.value for cause in RejectionCause}
    for status_code in (401, 402, 403, 404, 429, 500, 503):
        for details in (
            gemini_details(code=status_code),
            anthropic_details(status_code),
            openrouter_details(status_code),
        ):
            assert details["rejection_cause"] in known


@pytest.mark.parametrize("status_code", [401, 403, 429, 500])
def test_every_provider_says_whether_a_refusal_is_about_the_credential(
    status_code: int,
) -> None:
    """The boolean a reader needs, present on every provider's errors.

    It is the question that used to be answered by reading a status code, with
    billing and a disabled API wrongly inside the answer.
    """
    for details in (
        gemini_details(code=status_code),
        anthropic_details(status_code),
        openrouter_details(status_code),
    ):
        assert isinstance(details["auth_failure"], bool)
        assert details["auth_failure"] is (status_code == 401)


def test_a_provider_specific_message_is_still_allowed_to_be_better() -> None:
    """Shared cause, provider wording. OpenRouter knows things the others cannot.

    Its 402 names credits and its 503 names endpoint availability, which are
    more useful than a generic sentence - so the consolidation shares the
    classification and leaves the prose alone.
    """
    with pytest.raises(LLMError, match="insufficient credits"):
        raise OpenRouterProvider._as_llm_error(
            _status_exc("PaymentRequiredError", 402), {"provider": "openrouter"}
        )

    assert openrouter_details(402)["rejection_cause"] == RejectionCause.BILLING_BLOCKED.value


def _status_exc(name: str, status_code: int) -> Exception:
    exc = type(name, (Exception,), {})("x")
    exc.status_code = status_code  # type: ignore[attr-defined]
    return exc


# --- 5. the body is kept when safe, withheld when not -------------------------


def test_the_spend_cap_sentence_reaches_the_stored_error() -> None:
    """**The second half of the defect.**

    The classification was wrong *and* the message was discarded for exactly
    that classification, so the sentence naming the remedy was destroyed by
    the code that had mislabelled it. It is now preserved.
    """
    details = gemini_details(
        code=403,
        status="PERMISSION_DENIED",
        body={"error": {"code": 403, "status": "PERMISSION_DENIED", "message": SPEND_CAP}},
    )

    assert details["rejection_cause"] == RejectionCause.BILLING_BLOCKED.value
    assert details["provider_message"] == SPEND_CAP
    assert "Spend cap breached" in details["provider_message"]


def test_an_authentication_failures_body_is_still_withheld() -> None:
    """The safety the old rule bought, kept by a better rule.

    A credential failure's body can echo the key, so it stays out of a stored
    error. What changed is that a 403 is no longer such a failure, which is
    what used to take the explanation from every other kind of refusal too.
    """
    details = gemini_details(
        code=401,
        status="UNAUTHENTICATED",
        body={"error": {"message": f"API key not valid: {GOOGLE_KEY}"}},
    )

    assert details["auth_failure"] is True
    assert "provider_message" not in details
    assert GOOGLE_KEY not in json.dumps(details)


def test_prose_naming_a_credential_is_withheld_whatever_the_cause() -> None:
    """The gap the cause-based rule leaves, closed.

    A 403 for some unrelated reason whose message happens to name a key would
    otherwise be stored in full. Two guards, composing: the cause, and the
    words.
    """
    assert mentions_credential("Your api key lacks the scope")
    assert mentions_credential("Bearer token rejected")
    assert not mentions_credential(SPEND_CAP), "the sentence that must survive"

    details = gemini_details(
        code=403,
        status="PERMISSION_DENIED",
        body={"error": {"message": "the api key lacks permission for this model"}},
    )
    assert "provider_message" not in details


@pytest.mark.parametrize(
    "secret",
    [GOOGLE_KEY, "sk-ant-api03-0123456789abcdefghij", "ya29.0123456789abcdefghijklmno"],
)
def test_a_key_shaped_token_is_removed_from_provider_prose(secret: str) -> None:
    """Redaction catches known credential shapes without being told them."""
    cleaned = redact(f"refused for {secret} reasons")

    assert secret not in (cleaned or "")
    assert "[redacted]" in (cleaned or "")


def test_redaction_removes_a_configured_secret_of_any_shape() -> None:
    """The exact value this deployment holds, whatever it looks like.

    The shape rules cannot know a bespoke key, so the configured value is
    replaced by equality as well.
    """
    cleaned = redact("rejected: wildly-unguessable-value", "wildly-unguessable-value")

    assert cleaned == "rejected: [redacted]"


def test_redaction_leaves_an_ordinary_sentence_alone() -> None:
    """**A regression this file caught.**

    An earlier pattern matched any run of 40 or more word characters, so a long
    provider message - or a correlation id - was replaced wholesale with
    `[redacted]`, destroying the diagnosis the work exists to preserve.
    Breadth in a redactor is paid for in exactly the information an operator
    needs.
    """
    assert redact(SPEND_CAP) == SPEND_CAP
    long_prose = "word " * 400
    assert redact(long_prose) == long_prose


def test_redaction_passes_absence_through() -> None:
    assert redact(None) is None


# --- 6. configuration contracts -----------------------------------------------


def test_each_provider_answers_whether_a_credential_is_configured() -> None:
    """One question, one name, asked of every provider.

    Without it `classify_rejection` cannot tell "nothing was configured" from
    "the provider refused what we sent", and each client would invent its own
    way of knowing.
    """
    configured = Settings(
        _env_file=None, gemini_api_key="k", llm_api_key="k", openrouter_api_key="k"
    )
    bare = Settings(_env_file=None)

    assert GeminiProvider.credential_configured(
        Settings(_env_file=None, gemini_use_vertex=False, gemini_api_key="k")
    )
    assert not GeminiProvider.credential_configured(
        Settings(_env_file=None, gemini_use_vertex=False)
    )
    assert AnthropicProvider.credential_configured(configured)
    assert not AnthropicProvider.credential_configured(bare)
    assert OpenRouterProvider.credential_configured(configured)
    assert not OpenRouterProvider.credential_configured(bare)


def test_the_adc_path_is_always_credentialled() -> None:
    """ADC has no secret of ours to be missing.

    The identity is ambient, so "no credential is configured" is not a state
    that path can be in - what it can be is unauthorised, which is a different
    cause with a different fix. Reporting "missing" there would send an
    operator looking for a key the deployment never wanted.
    """
    adc = Settings(_env_file=None, gemini_use_vertex=True, gemini_project="p")

    assert GeminiProvider.credential_configured(adc)
    assert adc.gemini_api_key is None, "and no key is set"


def test_an_api_key_on_the_vertex_key_path_is_required() -> None:
    """The one Vertex configuration where a key can genuinely be missing."""
    without = Settings(
        _env_file=None, gemini_use_vertex=True, gemini_project="p", gemini_vertex_auth="api_key"
    )

    assert not GeminiProvider.credential_configured(without)


def test_the_env_examples_defaults_still_resolve() -> None:
    """Backward compatibility with the shipped configuration.

    `.env.example` ships `GEMINI_USE_VERTEX=false` with an empty key, which is
    an incomplete configuration by design - it must still be *readable*, and
    report a missing credential rather than raise on import.
    """
    shipped = Settings(_env_file=None, llm_provider="gemini", gemini_use_vertex=False)

    assert not GeminiProvider.credential_configured(shipped)
    assert (
        classify_rejection(status_code=401, credential_configured=False)
        is RejectionCause.MISSING_CREDENTIAL
    )


def test_the_auth_methods_are_named_as_a_contract() -> None:
    """A new provider declares its method rather than copying a convention."""
    assert {method.value for method in AuthMethod} == {"api_key", "adc", "none"}


# --- 7. nothing expensive runs after a known authentication failure -----------


def test_an_authorisation_refusal_is_never_retryable() -> None:
    """Retrying it unchanged pays to be refused again.

    True for every authorisation cause, including the billing one: raising a
    spend cap is an operator action, not something a retry can discover.
    """
    from app.diagnostics import diagnose

    for message in (None, SPEND_CAP, "The caller does not have permission"):
        body = {"error": {"message": message}} if message else None
        exc = type("ClientError", (Exception,), {})("x")
        exc.code = 403  # type: ignore[attr-defined]
        exc.status = "PERMISSION_DENIED"  # type: ignore[attr-defined]
        exc.details = body  # type: ignore[attr-defined]
        result = diagnose(GeminiProvider._as_llm_error(exc, {"provider": "gemini"}))

        assert not result.retryable
        assert not result.repairable


def test_a_misconfiguration_is_refused_before_any_sdk_is_loaded() -> None:
    """Cheapest possible failure: no client, no call, no spend.

    `resolve_gemini_endpoint` is pure and runs first, so a configuration that
    cannot work is refused without importing the vendor SDK - which is also
    what lets these tests run with no credential at all.
    """
    from app.llm.gemini import resolve_gemini_endpoint

    with pytest.raises(LLMError, match="no project is set"):
        resolve_gemini_endpoint(Settings(_env_file=None, gemini_use_vertex=True))
