"""What a provider refusal actually means, decided in one place.

**The failure this exists for.** A 30-page PDF reconstruction was refused with
`provider rejected the credentials`. The credentials were fine. Application
Default Credentials loaded, Google accepted a token refresh, the configured
project matched the one ADC discovered, and a live call had succeeded one
second earlier in the same run. What the provider actually said was:

    Spend cap breached for project: projects/… for service: aiplatform.googleapis.com

It arrives as HTTP 403 `PERMISSION_DENIED`, and `app.llm.gemini` mapped *every*
401 or 403 to a credential rejection — then skipped `_provider_reason` for that
message, discarding the one sentence that said which 403 it was. So an operator
was told to check a credential that was never in question, while the actual
remedy - raise the project's spend cap - appeared nowhere.

**Why one module.** The three providers had three different opinions about the
same status codes. `app.llm.openrouter` already separated billing (402) from
permission (403) from authentication (401); `app.llm.anthropic` treated 401 as
credentials and said nothing about 403; `app.llm.gemini` called both
credentials. A refusal's *meaning* is a property of the refusal, not of which
client happened to receive it, so it is decided here and each provider supplies
only what it alone knows: its exception shapes and its status fields.

**What this module refuses to do.** It never says "credentials" because a
status code was 403. A 403 from a Google API covers a disabled service, an
unpaid or capped bill, a missing IAM role, a project that does not permit the
model, and a genuinely unauthorised principal - and Google distinguishes them
in prose. Where the prose is unreadable the answer is
`INSUFFICIENT_PERMISSION`, not a guess about the key: being vague about
*which* authorisation failed costs a reader one lookup, while naming the wrong
cause costs them a day.

**Secrets never travel.** `redact` is applied to provider prose before it is
stored, so even a provider that echoed a key into a message could not put one
in `processing_runs.error_details`. Nothing here reads, logs or returns
credential material.

Pure: no SDK, no network, no settings, no clock.
"""

from __future__ import annotations

import re
from enum import StrEnum

__all__ = [
    "AUTH_FAILURE_CAUSES",
    "AuthMethod",
    "RejectionCause",
    "classify_rejection",
    "mentions_credential",
    "message_for",
    "redact",
]


class AuthMethod(StrEnum):
    """How a provider is told who is calling.

    Named as a contract rather than per provider so a diagnostic can say
    "configured for ADC" without the reader knowing which client is in use,
    and so a future provider has a value to declare rather than a convention
    to copy.
    """

    #: A secret the operator configured, sent with the request.
    API_KEY = "api_key"
    #: Application Default Credentials: an ambient identity the SDK discovers
    #: and refreshes. No secret of ours is sent and none can be "wrong"; what
    #: can be wrong is which principal it resolves to and what that principal
    #: is allowed to do.
    ADC = "adc"
    #: No credential at all - a local or fake provider.
    NONE = "none"


class RejectionCause(StrEnum):
    """Why a provider refused, at the granularity an operator must act on.

    Each value implies a *different* fix, which is the test for whether it
    deserves to exist. Two causes that call for the same action would be one
    cause reported twice.
    """

    #: No credential is configured for the selected provider.
    MISSING_CREDENTIAL = "missing_credential"
    #: A credential was sent and the provider does not recognise it.
    INVALID_CREDENTIAL = "invalid_credential"
    #: Recognised and no longer usable - expired, revoked, disabled.
    EXPIRED_CREDENTIAL = "expired_credential"
    #: The caller is who they say they are and may not do this. An IAM role, a
    #: model allowlist, a per-project restriction.
    INSUFFICIENT_PERMISSION = "insufficient_permission"
    #: The account or project cannot be billed for this call: a spend cap, a
    #: budget, an exhausted balance, billing not enabled. **The reported
    #: failure.** Nothing about the credential needs changing.
    BILLING_BLOCKED = "billing_blocked"
    #: The API itself is not enabled for the project.
    SERVICE_DISABLED = "service_disabled"
    #: The credential is valid but of the wrong kind for the endpoint - an API
    #: key sent to an endpoint that takes ADC, or the reverse.
    WRONG_AUTH_MODE = "wrong_auth_mode"
    #: The project is absent, malformed, or not the one the credential serves.
    INVALID_PROJECT = "invalid_project"
    #: The region or location does not serve this request.
    INVALID_LOCATION = "invalid_location"
    #: The model or endpoint does not exist, or not here.
    UNSUPPORTED_MODEL = "unsupported_model"
    #: Too many requests. Nothing is misconfigured.
    RATE_LIMITED = "rate_limited"
    #: The request never reached the provider: DNS, TLS, a refused connection.
    NETWORK = "network"
    #: The request reached the provider and no answer arrived in time. Distinct
    #: from `NETWORK` because the remedies differ - a timeout points at the
    #: request's size or the configured deadline, a connection failure at the
    #: network - and because every provider here already said so before this
    #: module existed. Collapsing them was a regression its own tests caught.
    TIMEOUT = "timeout"
    #: The provider failed on its own side.
    SERVICE_FAILURE = "service_failure"
    #: The request was refused on its merits - a schema, a field, a safety
    #: filter. Not an authentication or configuration problem at all.
    BAD_REQUEST = "bad_request"
    #: Refused for a reason this module cannot read. Deliberately distinct from
    #: every cause above, so an unrecognised refusal is never reported as one
    #: of them.
    UNKNOWN = "unknown"


#: The causes that are genuinely about *who is calling and with what*. The set
#: a caller consults to answer "is this an authentication problem?" - which is
#: the question that was previously answered by a status code, with
#: `BILLING_BLOCKED` and `SERVICE_DISABLED` wrongly inside it.
AUTH_FAILURE_CAUSES: frozenset[RejectionCause] = frozenset(
    {
        RejectionCause.MISSING_CREDENTIAL,
        RejectionCause.INVALID_CREDENTIAL,
        RejectionCause.EXPIRED_CREDENTIAL,
        RejectionCause.WRONG_AUTH_MODE,
    }
)


#: Phrases that identify a cause inside a provider's own prose, most specific
#: first. Matching text is brittle and is used **only** to subdivide a status
#: code that is already ambiguous - never to override one that is not. The
#: fallbacks below are safe without any of these matching, so a provider that
#: rewords a message loses precision and not correctness.
_PHRASES: tuple[tuple[RejectionCause, tuple[str, ...]], ...] = (
    (
        RejectionCause.BILLING_BLOCKED,
        (
            "spend cap",
            "budget",
            "billing account",
            "billing is not enabled",
            "billing has not been enabled",
            "insufficient credit",
            "insufficient funds",
            "payment required",
            "quota exceeded for consumer",
            "free tier",
        ),
    ),
    (
        RejectionCause.SERVICE_DISABLED,
        (
            "has not been used in project",
            "is disabled",
            "service_disabled",
            "api is not enabled",
            "enable the api",
        ),
    ),
    (
        RejectionCause.INVALID_LOCATION,
        # Deliberately not a bare "location": a refusal may mention one
        # incidentally ("model X in location Y is over quota"), and a
        # misidentified cause is worse than an unidentified one.
        (
            "invalid location",
            "unsupported location",
            "location is not supported",
            "region is not supported",
            "not available in location",
            "no endpoint in location",
        ),
    ),
    (
        RejectionCause.UNSUPPORTED_MODEL,
        (
            "not found or your project does not have access",
            "model not found",
            "is not supported",
            "unsupported model",
            "publisher model",
        ),
    ),
    (
        RejectionCause.INVALID_PROJECT,
        ("project not found", "invalid project", "project id"),
    ),
    (
        RejectionCause.EXPIRED_CREDENTIAL,
        ("expired", "revoked", "token has been", "reauthenticate", "invalid_grant"),
    ),
    (
        RejectionCause.INVALID_CREDENTIAL,
        ("api key not valid", "api_key_invalid", "invalid api key", "invalid authentication"),
    ),
    (
        RejectionCause.WRONG_AUTH_MODE,
        (
            "api keys are not supported",
            "expected oauth2 access token",
            "api key not supported",
            "use application default credentials",
        ),
    ),
    (
        RejectionCause.INSUFFICIENT_PERMISSION,
        (
            "permission",
            "iam",
            "does not have access",
            "caller does not have",
            "forbidden",
        ),
    ),
)

#: Exception class names that identify a cause before any status is read. A
#: transport failure has no status because no response ever arrived.
_TIMEOUT_NAMES = frozenset({"APITimeoutError", "TimeoutError", "TimeoutException"})
_NETWORK_NAMES = frozenset(
    {"APIConnectionError", "ConnectionError", "NetworkError", "ProtocolError"}
)


def _phrase_cause(message: str | None) -> RejectionCause | None:
    """The cause a provider's prose names, if it names one."""
    if not message:
        return None
    lowered = message.lower()
    for cause, phrases in _PHRASES:
        if any(phrase in lowered for phrase in phrases):
            return cause
    return None


def classify_rejection(
    *,
    status_code: int | None = None,
    status: str | None = None,
    provider_message: str | None = None,
    exception_names: frozenset[str] | set[str] | None = None,
    credential_configured: bool = True,
) -> RejectionCause:
    """Why the provider refused, from everything the provider actually said.

    `status_code` is the HTTP status, `status` the gRPC-style name Google and
    others set beside it, `provider_message` the prose from the structured
    error body, `exception_names` every class name in the exception's MRO, and
    `credential_configured` whether a credential was configured at all - which
    is the one thing a provider cannot tell us and which separates "missing"
    from "invalid". It *refines* that one cause and decides nothing else; see
    `_refine`.

    **Order matters and is deliberate.** A transport failure is decided before
    any status, because none exists. The provider's own prose then subdivides
    the ambiguous statuses. Only then do bare status codes decide, and the
    fallbacks never name a credential cause for a 403 - the mistake this module
    was written to make impossible.
    """
    return _refine(
        _classify(
            status_code=status_code,
            status=status,
            provider_message=provider_message,
            exception_names=exception_names,
        ),
        credential_configured=credential_configured,
    )


def _classify(
    *,
    status_code: int | None,
    status: str | None,
    provider_message: str | None,
    exception_names: frozenset[str] | set[str] | None,
) -> RejectionCause:
    """The cause from what the provider said, before any local refinement."""
    names = frozenset(exception_names or ())
    # Timeout first: `APITimeoutError` subclasses `APIConnectionError`, so the
    # more specific name has to win.
    if names & _TIMEOUT_NAMES:
        return RejectionCause.TIMEOUT
    if names & _NETWORK_NAMES:
        return RejectionCause.NETWORK

    phrase = _phrase_cause(provider_message)

    # 402 is unambiguous wherever it appears: the account cannot be charged.
    if status_code == 402:
        return RejectionCause.BILLING_BLOCKED

    if status_code == 429 or status == "RESOURCE_EXHAUSTED":
        # A spend cap and a rate limit can both arrive here; the prose decides,
        # because the remedies are days apart.
        return phrase if phrase is RejectionCause.BILLING_BLOCKED else RejectionCause.RATE_LIMITED

    if status_code == 401 or status == "UNAUTHENTICATED":
        # The only status that is *inherently* about the credential: the
        # provider could not establish who is calling.
        if phrase in {
            RejectionCause.EXPIRED_CREDENTIAL,
            RejectionCause.WRONG_AUTH_MODE,
            RejectionCause.INVALID_CREDENTIAL,
        }:
            return phrase
        return RejectionCause.INVALID_CREDENTIAL

    if status_code == 403 or status == "PERMISSION_DENIED":
        # **Never a credential cause by default.** The caller was identified;
        # what failed is what they are allowed to do, or whether anyone can be
        # billed for it. See the module docstring.
        if phrase is not None and phrase is not RejectionCause.INVALID_CREDENTIAL:
            return phrase
        return RejectionCause.INSUFFICIENT_PERMISSION

    if status_code == 404 or status == "NOT_FOUND":
        return phrase or RejectionCause.UNSUPPORTED_MODEL

    if status_code == 400 or status == "INVALID_ARGUMENT":
        # A bad key is reported here by Google AI Studio, and everything else
        # at this status is an ordinary bad request.
        if phrase in {RejectionCause.INVALID_CREDENTIAL, RejectionCause.WRONG_AUTH_MODE}:
            return phrase
        return phrase or RejectionCause.BAD_REQUEST

    if status_code in (408, 504) or status == "DEADLINE_EXCEEDED":
        return RejectionCause.TIMEOUT

    if isinstance(status_code, int) and status_code >= 500:
        return RejectionCause.SERVICE_FAILURE

    return phrase or RejectionCause.UNKNOWN


def _refine(cause: RejectionCause, *, credential_configured: bool) -> RejectionCause:
    """`MISSING_CREDENTIAL` where `INVALID_CREDENTIAL` cannot be meant.

    A refinement, deliberately, and not a short circuit. Checking it first
    reported "no credential is configured" for a rate limit, a timeout and a
    server error alike, because the absence of a key says nothing about why a
    provider that answered said what it said. Only the cause that blames the
    credential can be improved by knowing there is none.
    """
    if cause is RejectionCause.INVALID_CREDENTIAL and not credential_configured:
        return RejectionCause.MISSING_CREDENTIAL
    return cause


#: What to tell an operator, per cause. One sentence, no secrets, and no
#: instruction to check something that is not implicated: the reported failure
#: said "check the configured credentials" for a breached spend cap.
_MESSAGES: dict[RejectionCause, str] = {
    RejectionCause.MISSING_CREDENTIAL: "no credential is configured for the provider",
    RejectionCause.INVALID_CREDENTIAL: "provider rejected the credentials",
    RejectionCause.EXPIRED_CREDENTIAL: "provider credentials have expired or been revoked",
    RejectionCause.INSUFFICIENT_PERMISSION: (
        "provider refused the request: the caller lacks permission for it"
    ),
    RejectionCause.BILLING_BLOCKED: (
        "provider refused the request: the project's spending limit or billing blocks it"
    ),
    RejectionCause.SERVICE_DISABLED: "provider API is not enabled for the project",
    RejectionCause.WRONG_AUTH_MODE: ("provider refused the credential's type for this endpoint"),
    RejectionCause.INVALID_PROJECT: "provider rejected the configured project",
    RejectionCause.INVALID_LOCATION: "provider rejected the configured location",
    RejectionCause.UNSUPPORTED_MODEL: "provider does not serve the configured model here",
    RejectionCause.RATE_LIMITED: "provider rate limit exceeded",
    RejectionCause.NETWORK: "could not connect to the provider",
    RejectionCause.TIMEOUT: "provider request timed out",
    RejectionCause.SERVICE_FAILURE: "provider returned a server error",
    RejectionCause.BAD_REQUEST: "provider rejected the request",
    RejectionCause.UNKNOWN: "provider call failed",
}


#: Words that make a message about a credential rather than about a project,
#: a model or a bill. Used to decide whether a provider's prose may be stored.
_CREDENTIAL_WORDS = (
    "api key",
    "api_key",
    "apikey",
    "credential",
    "authorization",
    "bearer",
    "secret",
    "token",
    "password",
)


def mentions_credential(message: str | None) -> bool:
    """Whether provider prose is talking about a credential.

    **The guard that lets the rest of a refusal be reported.** The body of a
    credential failure can echo the key, so the Gemini client withheld it
    whenever the message was a credential rejection - and since every 403 was
    called a credential rejection, every 403 lost its explanation. Replacing
    that with "withhold when the *cause* is an authentication failure" fixes
    the 403 case and leaves one gap: a 403 for some other reason whose prose
    happens to name a key.

    So prose that mentions a credential is withheld whatever the cause. A
    message about a spend cap, a disabled API or a missing IAM role names none
    of these words and survives, which is the whole point.
    """
    if not message:
        return False
    lowered = message.lower()
    return any(word in lowered for word in _CREDENTIAL_WORDS)


def message_for(cause: RejectionCause, status_code: int | None = None) -> str:
    """The operator-facing sentence for a cause. Never contains a secret.

    `status_code` is appended for the two causes that carry no diagnosis of
    their own - a request refused on its merits, and a refusal nothing could
    read - because the number is then the only thing a reader has to go on.
    Every provider here did this before the classifier was shared, and dropping
    it was a regression their own tests caught.
    """
    message = _MESSAGES[cause]
    if cause in (RejectionCause.BAD_REQUEST, RejectionCause.UNKNOWN) and isinstance(
        status_code, int
    ):
        return f"{message} ({status_code})"
    return message


#: Credential shapes, as a last line of defence over provider prose.
#:
#: **A generic "40 or more word characters" alternative was tried and
#: removed.** It matched ordinary provider prose - any long unbroken run of
#: letters, which a correlation id or a clipped sentence supplies - and
#: replaced a whole 1024-character message with `[redacted]`, destroying the
#: diagnosis this work exists to preserve. Breadth here is not free: it is paid
#: for in exactly the information an operator needs.
#:
#: So only known credential prefixes match, and the exact-secret replacement in
#: `redact` covers whatever this deployment actually holds, in whatever shape.
#: A key in a form nobody has seen, echoed by a provider that has never echoed
#: one, is the residual risk; it is stated rather than papered over.
_TOKEN_SHAPED = re.compile(
    r"\b(?:AIza[0-9A-Za-z_\-]{20,}|sk-(?:ant-|or-)?[0-9A-Za-z_\-]{20,}"
    r"|ya29\.[0-9A-Za-z_\-]{20,}|gh[pousr]_[0-9A-Za-z]{20,})\b"
)

REDACTED = "[redacted]"


def redact(text: str | None, *secrets: str | None) -> str | None:
    """Provider prose with any configured secret, and anything key-shaped, removed.

    Applied before a provider message is stored or shown. `secrets` are the
    values this deployment actually holds, so an exact echo is removed even if
    it does not look like a key; the pattern then catches a shape we were not
    told about.

    Returns `None` for `None`, so a caller can pass an absent message through.
    """
    if text is None:
        return None
    cleaned = text
    for secret in secrets:
        if secret and len(secret) >= 8:
            cleaned = cleaned.replace(secret, REDACTED)
    return _TOKEN_SHAPED.sub(REDACTED, cleaned)
