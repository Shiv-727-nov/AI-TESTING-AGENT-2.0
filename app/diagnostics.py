"""A UI-facing diagnostic built on top of `app.flow.failures`, not beside it.

**What already exists.** `app.flow.failures.classify_failure` answers "what kind
of failure stopped this run?" with five reasons - `budget_refused`,
`output_truncated`, `provider_error`, `validation_failed`, `retries_exhausted` -
and `failure_details` adds whether anything was billed. That is the project's
classification and this module does not repeat it: every `LLMDiagnostic` starts
by calling it, and `failure_reason` carries its verdict through unchanged.

**What was missing.** Three things a frontend needs that the five reasons do not
carry:

1. `provider_error` covers genuinely different situations. A `400` means the
   request must change, a `429` means wait, and a model that has no thinking
   control means the *configuration* must change. The processing-failure page
   has to say different things and offer a retry in only one of those cases, and
   on 2026-10-24 a CampusOne document run surfaced as `provider rejected the
   request (400)` with no way to tell which.
2. `retryable` and `repairable` as separate booleans. Conflating them is how a
   truncation gets re-asked at the same ceiling.
3. A **sanitized** payload. `AppError.to_dict()` is shaped for
   `processing_runs.error_details`, not for a browser, and `LLMError.details`
   accumulates whatever a caller put in its context dict. This applies a
   positive allowlist, so a detail key added upstream later is withheld by
   default rather than leaked by default.

**Details only, never message text** - the constraint `app.flow.failures`
states and keeps, for the same reason: a message is prose that gets reworded,
and a classifier that matches on prose breaks silently when it is.

**Why this lives at `app/diagnostics.py`** rather than under `app/llm/`: it
reads both `app.core.errors` and `app.flow.failures`, and `app.llm` must not
depend on `app.flow` - `app.flow.failures` goes out of its way to stay free of
the provider package, duplicating a stop-reason constant rather than importing
one. Putting this above both keeps that direction intact.

Pure. No database, no provider, no network.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from app.core.errors import AppError, LLMError, TestSuiteSizeError
from app.flow.failures import (
    BUDGET_REFUSED,
    OUTPUT_TRUNCATED,
    PROVIDER_ERROR,
    RETRIES_EXHAUSTED,
    UNKNOWN_FAILURE,
    VALIDATION_FAILED,
    failure_details,
)
from app.llm.provider_auth import RejectionCause

__all__ = [
    "FailureKind",
    "LLMDiagnostic",
    "client_error_payload",
    "diagnose",
]

#: Detail keys withheld from an HTTP response body. A denylist here, where the
#: allowlist above is a positive one, and the difference is deliberate: that
#: one guards a *new* structure this module composes, while this one guards
#: `AppError.details`, which the frontend already reads key by key - budget
#: counters, problem lists, screen ids. Dropping to an allowlist would silently
#: remove whatever a caller had not thought to name.
#:
#: `request` is `app.llm.gemini`'s request metadata: the endpoint, the
#: credential *mode* and the cloud project. No credential is in it, and it is
#: still deployment infrastructure that a browser has no use for. It remains in
#: the telemetry file and in `processing_runs.error_details`, which is where an
#: operator reads it.
_WITHHELD_DETAIL_KEYS: frozenset[str] = frozenset({"request"})

#: The most prose copied into one diagnostic field. `app.llm.gemini` already
#: clips what it lifts from a provider error body; this bounds the payload
#: independently, so a diagnostic stays fixed-size even if that clip is relaxed.
_MAX_TEXT_CHARS = 400

#: Detail keys that may cross the boundary to a browser. A positive allowlist.
#:
#: `provider_message` and `field_violations` are here because
#: `GeminiProvider._provider_reason` already restricts them to provider prose
#: naming fields of *our* request: credentials, headers and request bodies do
#: not appear in that structure, and the API key travels in a header the SDK
#: never reflects into an error. Everything not listed is withheld - including
#: `usage`, `request`, and any context key a future caller adds.
_SAFE_EVIDENCE_KEYS: frozenset[str] = frozenset(
    {
        "attempt",
        # Why the provider refused, and whether that is about the credential
        # at all. Set by every provider through `app.llm.provider_auth`: a
        # closed slug and a boolean, carrying no secret and no prose - and
        # the pair that stops a reader inferring "bad key" from a 403.
        "auth_failure",
        "rejection_cause",
        "attempts_allowed",
        # Which Gemini endpoint the refused call went to, and how it
        # authenticated. Set by `app.llm.gemini`: two closed labels
        # ("vertex"/"ai_studio", "adc"/"api_key"), carrying no credential, no
        # project and no prose. Here because a 403's remedy depends entirely on
        # which of them it was - an IAM grant on Vertex, the key's own API
        # restrictions on AI Studio - and the stored diagnostic could not say.
        "auth",
        "endpoint",
        "calls_allowed",
        "calls_made",
        "error_type",
        "field_violations",
        "level",
        # Which stage-1b action response schema was sent, and its measurement.
        # Set by `app.flow.action_schema.run_with_action_schema_fallback`, and
        # here for the reason the navigation pair below is: a strategy name and
        # a flat dict of counts, carrying no source text and no credential.
        "action_schema_profile",
        "action_schema_strategy",
        # How far a multi-part continuation got before it stopped. Set by
        # `app.flow.continuation.IncompleteOutput`: counts and one field name,
        # carrying no source text and no model-authored content. Flat on
        # purpose — the nested per-part history is stored on the run's own
        # `error_details` instead, because the sanitizer below passes one level
        # of scalars and stringifies anything deeper.
        "continuation_accepted",
        "continuation_collection",
        "continuation_conflicts",
        "continuation_duplicates_discarded",
        "continuation_items_rejected",
        "continuation_outcome",
        "continuation_parts",
        "limit",
        "max_output_tokens",
        "model",
        # Which navigation response schema was sent, and its measurement. Set by
        # `app.flow.navigation_schema.run_with_schema_fallback`: a strategy name
        # and a flat dict of counts, carrying no source text and no credential.
        "navigation_schema_profile",
        "navigation_schema_strategy",
        "output_tokens",
        "problem_count",
        "prompt_version",
        "provider",
        "provider_message",
        # The provider's own machine-readable reason token, from
        # `google.rpc.ErrorInfo` - `API_KEY_SERVICE_BLOCKED`, `SERVICE_DISABLED`,
        # `API_KEY_INVALID`, `BILLING_DISABLED`. Set by `app.llm.gemini`, which
        # checks it against a closed character class first, so it is a slug and
        # never prose. Here because it names the refusal exactly where
        # `provider_message` only describes it, and because a reader can look
        # the token up in Google's documentation and this project's cannot.
        "provider_reason_code",
        "purpose",
        # Which response contract the refused call asked for, and a digest of
        # the reduced schema actually sent. Set by `app.llm.gemini`: a class
        # name and twelve hex characters, carrying no source text and no
        # credential. Here because the staged paths build their schema at
        # runtime - per batch, per screen - so "the stage-1 schema" is not one
        # fixed thing, and a failure that cannot say which shape it was refused
        # against cannot be compared with the run that later succeeded.
        "response_schema",
        "response_schema_fingerprint",
        # How much a `MAX_TOKENS` response managed to produce, from
        # `app.llm.truncation`. Keys and counts only — the output's *content*
        # travels as `LLMError.raw_output`, which is outside `details` and so
        # never reaches here. Allowlisted because "raise the ceiling" is advice
        # with no number attached until a failure can say how short it was.
        "salvage_complete",
        "salvage_completed_items",
        "salvage_completed_keys",
        "salvage_depth_at_cut",
        "salvage_incomplete_key",
        "salvage_text_length",
        "segment_count",
        # Which recorded screens no reconstructed screen could be matched to,
        # and how much evidence that left unasked-for. Set by
        # `app.flow.service._reconstruct_actions`: recorder screen keys and
        # counts, carrying no page text, no source content and no credential.
        # Allowlisted because "a recorded screen went unrepresented" is not
        # actionable until the operator can see *which* one — the nested
        # per-screen binding stays off this list and on the run's own
        # `error_details`, since the sanitizer passes one level of scalars.
        "reconstructed_screens",
        "recorded_screens",
        "unmatched_interaction_count",
        "unmatched_screen_count",
        "unmatched_screen_keys",
        "status",
        "status_code",
        "stop_reason",
        "thinking_level",
        "would_reach",
    }
)

#: gRPC status names worth another attempt. `INVALID_ARGUMENT` is deliberately
#: absent: the request is wrong, so retrying it unchanged pays to be refused
#: again.
_RETRYABLE_STATUSES: frozenset[str] = frozenset(
    {"RESOURCE_EXHAUSTED", "UNAVAILABLE", "DEADLINE_EXCEEDED", "INTERNAL", "ABORTED"}
)


class FailureKind(StrEnum):
    """What a processing-failure page should branch on.

    A refinement of `app.flow.failures`' five reasons, not a replacement: the
    four that already answer a distinct question map straight through, and only
    `provider_error` is split - into the three different actions it conflates.
    `LLMDiagnostic.failure_reason` always carries the original verdict.
    """

    #: `provider_error` + a 4xx that is not a rate limit. The request shape must
    #: change; retrying it unchanged cannot help.
    INVALID_REQUEST = "invalid_request"

    #: `provider_error` raised before any call, because the configured model has
    #: no control for a parameter this deployment set. Configuration must change.
    UNSUPPORTED_MODEL_CONFIG = "unsupported_model_config"

    #: `output_truncated`. Generated, billed, and not fixable by re-asking.
    TRUNCATED_OUTPUT = "truncated_output"

    #: `validation_failed` / `retries_exhausted`. A response arrived and the
    #: application rejected it.
    SCHEMA_VALIDATION = "schema_validation"

    #: `provider_error` + a rate limit, a 5xx, or a transport fault.
    RETRYABLE_PROVIDER = "retryable_provider"

    #: `budget_refused`. Nothing was sent and nothing was billed.
    BUDGET_REFUSED = "budget_refused"

    #: Anything unplaceable. Reported as unknown rather than forced into a
    #: neighbouring kind: a wrong `retryable` is worse than an honest "unknown".
    UNKNOWN_INTERNAL = "unknown_internal"


@dataclass(frozen=True)
class LLMDiagnostic:
    """One classified failure, for a frontend and for a stored record.

    `retryable` and `repairable` are different questions and both are answered:

    * `retryable` - the *same* request may succeed later (rate limit, 503).
    * `repairable` - the request was fine and the output was not, so a bounded
      re-ask carrying the problems has something specific to correct.

    A truncation is neither. A 400 is neither. A schema failure is repairable and
    not retryable. A rate limit is retryable and not repairable.

    `billed` comes from `app.flow.failures.failure_details` and keeps its three
    values: `True`, `False`, and `None` for genuinely unknown.
    """

    kind: FailureKind
    code: str
    failure_reason: str
    summary: str
    retryable: bool
    repairable: bool
    billed: bool | None = None
    remediation: tuple[str, ...] = ()
    evidence: dict[str, Any] = field(default_factory=dict)

    def to_ui_payload(self) -> dict[str, Any]:
        """The sanitized dict a browser may receive.

        Allowlisted evidence only. No raw model output, prompt text or document
        content by construction - this type never holds any.
        """
        return {
            "kind": str(self.kind),
            "code": self.code,
            "failure_reason": self.failure_reason,
            "summary": self.summary,
            "retryable": self.retryable,
            "repairable": self.repairable,
            "billed": self.billed,
            "remediation": list(self.remediation),
            "evidence": dict(self.evidence),
        }


def _clip(text: str) -> str:
    collapsed = " ".join(str(text).split())
    if len(collapsed) <= _MAX_TEXT_CHARS:
        return collapsed
    return f"{collapsed[:_MAX_TEXT_CHARS]}…"


def _safe_evidence(details: dict[str, Any] | None) -> dict[str, Any]:
    if not details:
        return {}
    kept: dict[str, Any] = {}
    for key in sorted(details):
        if key not in _SAFE_EVIDENCE_KEYS:
            continue
        value = details[key]
        if value is None or isinstance(value, bool | int | float):
            kept[key] = value
        elif isinstance(value, str):
            kept[key] = _clip(value)
        elif isinstance(value, list):
            # One level of structure, for `field_violations`. Nested values are
            # stringified rather than walked, so depth cannot grow unbounded.
            kept[key] = [
                {k: _clip(v) for k, v in item.items()} if isinstance(item, dict) else _clip(item)
                for item in value[:20]
            ]
        elif isinstance(value, dict):
            # One level of scalars, for a flat measurement such as
            # `navigation_schema_profile`. Bounded the same way as a list: at
            # most 40 keys, each value clipped, and anything deeper stringified
            # rather than walked.
            kept[key] = {
                str(k): (
                    v
                    if v is None or isinstance(v, bool | int | float)
                    else [_clip(item) for item in v[:20]]
                    if isinstance(v, list)
                    else _clip(v)
                )
                for k, v in list(value.items())[:40]
            }
        else:
            kept[key] = _clip(value)
    return kept


def _status_of(details: dict[str, Any]) -> tuple[int | None, str]:
    code = details.get("status_code")
    status = details.get("status")
    return (
        code if isinstance(code, int) and not isinstance(code, bool) else None,
        status.strip().upper() if isinstance(status, str) else "",
    )


#: What to say, and what to do next, per `RejectionCause`. Keyed by the string
#: value so this module needs no import from `app.llm`: diagnostics is read by
#: the API layer and must not pull a provider package in behind it.
#:
#: Each entry names *one* thing to change. The entry this table exists for is
#: `billing_blocked`, whose remediation says nothing about credentials - a
#: breached spend cap is not a credential problem, and telling an operator to
#: check their key is how a one-line fix became a debugging session.
_AUTH_GUIDANCE: dict[str, tuple[str, tuple[str, ...]]] = {
    "missing_credential": (
        "No credential is configured for the selected provider.",
        ("Set the provider's credential for this deployment, then retry.",),
    ),
    "invalid_credential": (
        "The provider did not recognise this deployment's credential.",
        ("Replace the configured credential; the provider rejected the one sent.",),
    ),
    "expired_credential": (
        "This deployment's credential has expired or been revoked.",
        ("Re-authenticate or issue a new credential, then retry.",),
    ),
    "wrong_auth_mode": (
        "The credential is the wrong type for the configured endpoint.",
        (
            (
                "Check the endpoint and authentication mode agree - an API key "
                "and Application Default Credentials are not interchangeable."
            ),
        ),
    ),
    "insufficient_permission": (
        "The caller was identified and is not permitted to make this request.",
        (
            (
                "The credential itself was accepted, so replacing or re-issuing "
                "it changes nothing: the identity it names may not make this call."
            ),
            # Two endpoints, two different remedies, and nothing in a 403 says
            # which applies - so both are named rather than the wrong one
            # guessed. `evidence.endpoint` says which call this was.
            (
                "On Vertex AI (evidence.endpoint = vertex): grant the principal "
                "roles/aiplatform.user on the configured project, and check the "
                "project may use this model in this location."
            ),
            (
                "On Google AI Studio (evidence.endpoint = ai_studio): the refusal "
                "belongs to the API key's own project. Enable the Generative "
                "Language API (generativelanguage.googleapis.com) on it, and "
                "widen the key's API restrictions to include that API - a key "
                "restricted to other APIs is refused with "
                "'Requests to this API ... are blocked' even though the key is valid."
            ),
        ),
    ),
    "billing_blocked": (
        (
            "The provider refused the request because the project's spending "
            "limit or billing blocks it, not because of the credential."
        ),
        (
            (
                "Raise or remove the spending limit on the provider project, "
                "or restore billing, then retry. The configured credential is "
                "not implicated and does not need changing."
            ),
        ),
    ),
    "service_disabled": (
        "The provider's API is not enabled for the configured project.",
        ("Enable the API on the provider project, then retry.",),
    ),
    "invalid_project": (
        "The provider rejected the configured project.",
        ("Check the configured project exists and that the credential serves it.",),
    ),
    "invalid_location": (
        "The provider does not serve this request from the configured location.",
        ("Choose a location the model is served from.",),
    ),
    "unsupported_model": (
        "The provider does not serve the configured model here.",
        ("Check the model name, and that the project has access to it.",),
    ),
}


def _refine_provider_error(exc: BaseException, details: dict[str, Any]) -> LLMDiagnostic:
    """Split `provider_error` into the three different actions it covers.

    Decided from `status_code` and `status` - the two fields
    `GeminiProvider._as_llm_error` sets from the SDK exception - and from the
    presence of `thinking_level` without any status at all, which is the shape
    of a refusal raised *before* the call. No message matching.
    """
    status_code, status = _status_of(details)
    evidence = _safe_evidence(details)
    provider_message = details.get("provider_message")
    code = getattr(exc, "code", "llm_error")

    if status_code is None and not status:
        # Nothing came back from the provider at all. Either a parameter this
        # deployment configured was refused before the call, or the transport
        # failed. `thinking_level` in details with no status is the former:
        # `app.llm.gemini` raises it with the level in its context and no
        # SDK exception to take a code from.
        if details.get("unsupported_by_provider"):
            return LLMDiagnostic(
                kind=FailureKind.UNSUPPORTED_MODEL_CONFIG,
                code=code,
                failure_reason=PROVIDER_ERROR,
                summary=(
                    f"The configured provider ({details.get('provider', 'unknown')}) does not "
                    "perform this stage, so no call was made."
                ),
                retryable=False,
                repairable=False,
                remediation=(
                    (
                        "Set LLM_PROVIDER to a real provider (gemini, anthropic or openrouter) "
                        "for this stage. Retrying with the same configuration cannot succeed."
                    ),
                ),
                evidence=evidence,
            )
        if "thinking_level" in details:
            return LLMDiagnostic(
                kind=FailureKind.UNSUPPORTED_MODEL_CONFIG,
                code=code,
                failure_reason=PROVIDER_ERROR,
                summary=(
                    "The configured model does not support the thinking level this "
                    "stage requested, so the call was not made."
                ),
                retryable=False,
                repairable=False,
                remediation=(
                    (
                        "Unset this stage's thinking level, or configure a model whose "
                        "capability record in app.llm.capabilities declares thinking "
                        "support."
                    ),
                ),
                evidence=evidence,
            )
        return LLMDiagnostic(
            kind=FailureKind.RETRYABLE_PROVIDER,
            code=code,
            failure_reason=PROVIDER_ERROR,
            summary="The provider could not be reached, or did not answer in time.",
            retryable=True,
            repairable=False,
            remediation=("A transport failure. The same request may succeed on another attempt.",),
            evidence=evidence,
        )

    # **The cause outranks the status.** `app.llm.provider_auth` has already
    # decided *why* the provider refused; the branches below must not re-derive
    # it from a status code and overrule it.
    #
    # The case that proved this: on 2026-12-21 a reconstruction was refused with
    # `402 RESOURCE_EXHAUSTED` and `Your prepayment credits are depleted`.
    # `RESOURCE_EXHAUSTED` is in `_RETRYABLE_STATUSES` - correctly, because it is
    # also the rate-limit status - so the branch below claimed `retryable: true`
    # and told the operator "wait and send the same request again; nothing about
    # it needs to change". Waiting does not restore a depleted balance. The
    # classifier had said `billing_blocked`, which has its own, accurate
    # guidance in `_AUTH_GUIDANCE`, and that verdict was being thrown away.
    cause = details.get("rejection_cause")
    billing_blocked = cause == RejectionCause.BILLING_BLOCKED.value

    if not billing_blocked and (
        status_code == 429
        or status in _RETRYABLE_STATUSES
        or (status_code is not None and status_code >= 500)
    ):
        return LLMDiagnostic(
            kind=FailureKind.RETRYABLE_PROVIDER,
            code=code,
            failure_reason=PROVIDER_ERROR,
            summary=(
                _clip(provider_message)
                if isinstance(provider_message, str) and provider_message
                else "The provider is temporarily unavailable or rate limited."
            ),
            retryable=True,
            repairable=False,
            remediation=(
                "Wait and send the same request again; nothing about it needs to change.",
            ),
            evidence=evidence,
        )

    if (
        status_code in (401, 403)
        or status in ("UNAUTHENTICATED", "PERMISSION_DENIED")
        # A billing refusal arrives as 402/RESOURCE_EXHAUSTED rather than 403,
        # so it needs naming here to reach its own guidance.
        or billing_blocked
    ):
        # **Which refusal this is, from the provider rather than the status.**
        # This branch used to answer "The provider rejected this deployment's
        # credentials." for every 401 and 403. A 30-page PDF reconstruction was
        # refused that way when Vertex had said `Spend cap breached for
        # project: …`: the credential was valid, ADC had loaded, a token refresh
        # had been accepted, and a call had succeeded one second earlier in the
        # same run. The operator was sent to check the one thing that was not
        # wrong, and the actual remedy appeared nowhere.
        #
        # `app.llm.provider_auth` decides the cause once for every provider and
        # the client records it on the error; this turns it into the sentence
        # and the next step. An unrecognised refusal keeps cautious wording
        # rather than claiming a cause it cannot support. `cause` is read once,
        # above the retryable branch, because that branch now has to consult it
        # too - a billing refusal must not be called retryable.
        summary, remediation = _AUTH_GUIDANCE.get(
            cause if isinstance(cause, str) else "",
            (
                "The provider refused the request on authorisation grounds.",
                ("Check the provider's own message in evidence.provider_message.",),
            ),
        )
        return LLMDiagnostic(
            kind=FailureKind.UNSUPPORTED_MODEL_CONFIG,
            code=code,
            failure_reason=PROVIDER_ERROR,
            summary=summary,
            retryable=False,
            repairable=False,
            remediation=remediation,
            evidence=evidence,
        )

    if status_code is not None and 400 <= status_code < 500:
        remediation = [
            "The request shape must change. Retrying it unchanged returns the same rejection.",
        ]
        if details.get("field_violations"):
            remediation.append(
                "The provider named specific request fields - see evidence.field_violations."
            )
        else:
            remediation.append(
                "The provider named no field. Measure the request with "
                "app.llm.request_guard.check_request to see which dimension is oversized."
            )
        return LLMDiagnostic(
            kind=FailureKind.INVALID_REQUEST,
            code=code,
            failure_reason=PROVIDER_ERROR,
            summary=(
                _clip(provider_message)
                if isinstance(provider_message, str) and provider_message
                else "The provider rejected the request as malformed."
            ),
            retryable=False,
            repairable=False,
            remediation=tuple(remediation),
            evidence=evidence,
        )

    return LLMDiagnostic(
        kind=FailureKind.UNKNOWN_INTERNAL,
        code=code,
        failure_reason=PROVIDER_ERROR,
        summary="The provider call failed for an unrecognized reason.",
        retryable=False,
        repairable=False,
        remediation=("Unclassified provider failure; read the stored diagnostic.",),
        evidence=evidence,
    )


def diagnose(exc: BaseException, *, retries_exhausted: bool = False) -> LLMDiagnostic:
    """Classify one failure for the UI, refining `app.flow.failures`' verdict.

    `retries_exhausted` is passed straight through to
    `app.flow.failures.failure_details`, because only the repair loop knows
    whether it had an attempt left, and it only ever refines a validation
    failure there - the same contract, unchanged.
    """
    record = failure_details(exc, retries_exhausted=retries_exhausted)
    reason = record["failure_reason"]
    billed = record["billed"]
    details: dict[str, Any] = getattr(exc, "details", {}) or {}
    code = getattr(exc, "code", "internal_error")

    if reason == BUDGET_REFUSED:
        diagnostic = LLMDiagnostic(
            kind=FailureKind.BUDGET_REFUSED,
            code=code,
            failure_reason=reason,
            summary="A configured spend ceiling refused this call before it was made.",
            retryable=False,
            repairable=False,
            remediation=(
                "Nothing upstream failed and nothing was spent.",
                "Raise the ceiling that bound, or reduce the size of the run.",
            ),
            evidence=_safe_evidence(details),
        )
    elif reason == OUTPUT_TRUNCATED:
        diagnostic = LLMDiagnostic(
            kind=FailureKind.TRUNCATED_OUTPUT,
            code=code,
            failure_reason=reason,
            summary="The model's answer was cut off at the output ceiling before it was complete.",
            retryable=False,
            repairable=False,
            remediation=(
                (
                    "This response was generated and billed. Re-asking at the same "
                    "ceiling truncates it again."
                ),
                (
                    "Reduce the size of the request, or raise this stage's output "
                    "ceiling if the model's capability record admits a higher one."
                ),
            ),
            evidence=_safe_evidence(details),
        )
    elif reason == PROVIDER_ERROR:
        diagnostic = _refine_provider_error(exc, details)
    elif reason in (VALIDATION_FAILED, RETRIES_EXHAUSTED):
        # `TestSuiteSizeError` is a `TestSuiteValidationError` that its own
        # docstring marks non-repairable: re-asking a model that already wrote
        # too much costs a second full generation and buys nothing.
        oversized = isinstance(exc, TestSuiteSizeError)
        exhausted = reason == RETRIES_EXHAUSTED
        diagnostic = LLMDiagnostic(
            kind=FailureKind.SCHEMA_VALIDATION,
            code=code,
            failure_reason=reason,
            summary=(
                "A generated artifact exceeded its configured size caps."
                if oversized
                else "The model's answer arrived complete and did not satisfy the contract."
            ),
            retryable=False,
            repairable=not oversized and not exhausted,
            remediation=(
                (
                    (
                        "A smaller request is the fix, not a repair: re-asking a model "
                        "that already wrote too much costs a second full generation."
                    ),
                )
                if oversized
                else (
                    ("Every allowed repair attempt has been used.",)
                    if exhausted
                    else ("A bounded repair round can correct this; the request was accepted.",)
                )
            ),
            evidence=_safe_evidence(details),
        )
    elif isinstance(exc, LLMError | AppError):
        diagnostic = LLMDiagnostic(
            kind=FailureKind.UNKNOWN_INTERNAL,
            code=code,
            failure_reason=reason,
            summary="The run failed for an unrecognized reason.",
            retryable=False,
            repairable=False,
            remediation=("Unclassified application failure; read the stored diagnostic.",),
            evidence=_safe_evidence(details),
        )
    else:
        # Not an application error at all. None of the exception's own text is
        # copied: an arbitrary exception may carry anything, including content
        # lifted from a source document, so only its class name crosses.
        diagnostic = LLMDiagnostic(
            kind=FailureKind.UNKNOWN_INTERNAL,
            code="internal_error",
            failure_reason=UNKNOWN_FAILURE,
            summary="An unexpected internal error occurred.",
            retryable=False,
            repairable=False,
            remediation=("Read the server log; this failure was not classified.",),
            evidence={"error_type": type(exc).__name__},
        )

    if diagnostic.billed is None and billed is not None:
        # `failure_details` owns this answer; carry it without re-deciding.
        return LLMDiagnostic(**{**diagnostic.__dict__, "billed": billed})
    return diagnostic


def client_error_payload(exc: AppError) -> dict[str, Any]:
    """`AppError.to_dict()` as an HTTP response body may carry it.

    Three differences from `to_dict`, and nothing else is touched - the code,
    the type, the message and every other detail key cross unchanged, because
    the frontend reads them and this is not the place to change what a refusal
    says.

    1. `details.request` is withheld. See `_WITHHELD_DETAIL_KEYS`.
    2. `details.diagnostic` is added: `diagnose(exc).to_ui_payload()`, so a
       page can branch on `kind`, offer a retry only where `retryable` is true,
       and print `remediation` instead of guessing from the message. That
       classification already existed and was written only to the capture
       file; this is what puts it in front of the person who hit the failure.
    3. `details.run_id` is left in place when a caller stamped one. It is the
       reference to the durable telemetry and capture artifacts, which outlive
       the rolled-back run row.

    Never carries a stack trace, prompt text, source content or model output:
    it adds nothing that is not already a scalar or a scrubbed list in
    `details`, and it removes one key that is.
    """
    payload = exc.to_dict()
    details = {
        key: value
        for key, value in (payload.get("details") or {}).items()
        if key not in _WITHHELD_DETAIL_KEYS
    }
    details["diagnostic"] = diagnose(exc).to_ui_payload()
    payload["details"] = details
    return payload
