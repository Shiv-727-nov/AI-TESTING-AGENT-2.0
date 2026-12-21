"""Off-by-default forensic capture of rejected flow output (M3, diagnostics).

When a reconstruction fails, the rejected artifact is the only thing that
explains *why*, and today it survives nowhere. `LLMError.raw_output` is
deliberately kept out of `details` so it never reaches
`processing_runs.error_details`, and a failed run is rolled back whole by the
router — so the model's actual output is gone by the time anyone reads the
error. Diagnosing a failure from its exception message alone cannot, for
instance, tell an empty `actions` list apart from an `action_id` that merely
does not match.

This module is the escape hatch: when `Settings.flow_debug_capture_dir` is
set, each rejected attempt is written to a local JSON file. It is **off by
default**, writes only to the filesystem, and is never part of the persisted
record — no table, no column, no migration.

**What may be written is an allowlist, not a filter.** `to_document` names
every field it emits, so a value can only be captured by being added here on
purpose. Settings are never serialized, the environment is never read, and
the only inputs are the already-scrubbed `AppError.details` fields plus the
model's own output. A capture may contain source-derived text — that is the
point of it — which is exactly why it goes to an operator's local directory
and not into the database.

`error.diagnostic` is the one derived field, and it keeps that promise rather
than bending it: `app.diagnostics.diagnose` applies its own positive allowlist
to `AppError.details`, so what lands here is a bounded set of named keys and
never the exception. It exists because a provider's own account of a rejected
request was being lost. On 2026-10-24 a CampusOne document reconstruction was
refused with `400`; the capture file recorded `provider rejected the request
(400)` and nothing else, while `status_code`, `status`, `provider_message` and
`field_violations` — which `app.llm.gemini` had already lifted out of the error
body — were dropped here because this allowlist did not name them. Nothing else
persisted them either: the run row is committed early for checkpoint FKs so it
stays `running` with an empty `error_details`, the `llm_calls` rows roll back
with the run, and logging has no file handler. The capture file was the only
durable copy, and it did not carry the reason.

Writing is best-effort by contract: the caller treats every failure here as
non-fatal, because a diagnostic must never replace the error it was trying to
explain.
"""

import json
import logging
import re
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Schema of the capture file itself, so a reader can tell formats apart.
CAPTURE_VERSION = 1

#: Anything outside this is replaced in a filename component. Keeps a stray
#: id from escaping the capture directory or producing an unopenable path.
#: `.` is excluded too, so no component can contain `..` — the extension is
#: appended outside `_safe`, and the ids that pass through here are UUIDs.
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


def sanitized_diagnostic(exc: BaseException) -> dict[str, Any] | None:
    """The allowlisted diagnostic for `exc`, or `None` if it cannot be built.

    A thin wrapper, here rather than at the call site for two reasons. It keeps
    the capture file's one derived field derived inside the module that owns the
    file's allowlist; and it keeps this module's best-effort contract intact —
    a diagnostic must never replace the error it was trying to explain, so a
    classifier that somehow raised would otherwise cost the whole capture,
    including the `raw_output` that is usually the most useful part of it.

    `app.diagnostics` is imported here and not at module scope in
    `app.flow.service` so the dependency arrives with the thing that needs it.
    It pulls in `app.core.errors` and `app.flow.failures` only — no SQLAlchemy,
    no FastAPI, no vendor SDK.
    """
    from app.diagnostics import diagnose

    try:
        return diagnose(exc).to_ui_payload()
    except Exception:  # pragma: no cover - defensive; see the docstring
        # Logged rather than swallowed: a capture whose `diagnostic` is `null`
        # should be distinguishable from one where classifying the error is
        # what broke, otherwise this field going quietly missing looks like a
        # failure the classifier simply had nothing to say about.
        logger.warning("could not classify %s for the capture", type(exc).__name__, exc_info=True)
        return None


@dataclass(frozen=True)
class RejectedAttempt:
    """One rejected generation, and the context needed to interpret it.

    Exactly one of `raw_output` / `rejected_flow` is normally set: a schema
    failure is rejected inside the provider and yields text that never parsed
    into a `Flow`, while a traceability failure yields a parsed artifact. Both
    are optional because neither is guaranteed — the service's own non-`Flow`
    check produces neither.
    """

    project_id: str
    run_id: str
    attempt: int
    purpose: str
    prompt_version: int
    segment_count: int
    error_type: str
    error_code: str
    error_message: str
    #: Already-scrubbed problem list from `AppError.details` (paths, kinds,
    #: counts). The same structure that is safe to store in the database.
    problems: list[dict[str, Any]]
    provider: str | None = None
    model: str | None = None
    #: The sanitized classification from `app.diagnostics`, as
    #: `sanitized_diagnostic` produces it. Optional and defaulted, so every
    #: existing construction of this dataclass stays valid and a capture
    #: written without one reads as `null` rather than as a missing key.
    diagnostic: dict[str, Any] | None = None
    #: The provider's rejected text, for a schema failure.
    raw_output: str | None = None
    #: The parsed artifact, for a traceability failure.
    rejected_flow: dict[str, Any] | None = None

    def to_document(self) -> dict[str, Any]:
        """The capture file's contents.

        Every emitted key is named here. Nothing is copied wholesale from
        settings, the environment, or an exception object, so a credential
        cannot reach the file by being adjacent to something that is captured.
        """
        return {
            "capture_version": CAPTURE_VERSION,
            "captured_at": datetime.now(UTC).isoformat(),
            "project_id": self.project_id,
            "run_id": self.run_id,
            "attempt": self.attempt,
            "purpose": self.purpose,
            "prompt_version": self.prompt_version,
            "segment_count": self.segment_count,
            "provider": self.provider,
            "model": self.model,
            "error": {
                "type": self.error_type,
                "code": self.error_code,
                "message": self.error_message,
                "problems": self.problems,
                # Additive. The four keys above are unchanged in name and
                # meaning, so a reader written against capture_version 1
                # continues to work; this one is new and may be ignored.
                "diagnostic": self.diagnostic,
            },
            "raw_output": self.raw_output,
            "rejected_flow": self.rejected_flow,
        }


def _safe(component: str) -> str:
    return _UNSAFE.sub("-", component)[:64] or "unknown"


def capture_filename(attempt: RejectedAttempt, *, now: datetime | None = None) -> str:
    """A sortable, collision-resistant name for one attempt.

    Timestamp first so a directory lists in run order; the run id and attempt
    number identify which call inside a reconstruction it was. Microseconds
    plus a short random suffix keep two attempts in the same run distinct even
    when they land in the same second.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S%f")
    return f"{stamp}_{_safe(attempt.run_id)}_attempt{attempt.attempt}_{uuid.uuid4().hex[:8]}.json"


def write_rejected_attempt(directory: str | Path, attempt: RejectedAttempt) -> Path:
    """Write one capture file and return its path.

    Creates the directory if it does not exist. Raises on any filesystem
    problem — the caller is responsible for deciding that a failed capture is
    non-fatal, so that decision stays visible at the call site rather than
    hidden in here.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    path = target / capture_filename(attempt)
    path.write_text(
        json.dumps(attempt.to_document(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path
