"""Per-call telemetry that survives a rolled-back run (M3, cost control).

`llm_calls` rows are written through the caller's session, and the router rolls
that session back whole when a reconstruction fails. So the calls that cost the
most — the ones that failed — left no record at all: a `MAX_TOKENS` failure
generated and was billed for a full ceiling of output tokens, and after the
rollback there was nothing to say it had happened. The only surviving evidence
was the HTTP response, which carries one error.

This module is the durable half of the audit, written the same way
`app.flow.capture` writes a rejected artifact: an append-only JSONL file per
run, outside the transaction, so a failed run can still be costed. The database
row remains the record for a run that succeeds; this is what makes a run that
fails accountable.

**What may be written is an allowlist, not a filter.** `CallTelemetry` names
every field, so a value can only be recorded by being added here on purpose.
Prompts are never written — not the system text, not the user text, not the
rejected output — and neither are settings, the environment, or an exception
object. Credentials cannot reach the file by being adjacent to something that
is captured: the auth *mode* is a label ("adc", "api_key") and no key, token or
credential object is ever passed in.

Writing is best-effort by contract, like `app.flow.capture`: the caller treats
every failure here as non-fatal, because telemetry must never replace the
operation it was measuring.
"""

import json
import re
import uuid
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

#: Schema of the telemetry file, so a reader can tell formats apart.
TELEMETRY_VERSION = 1

#: Anything outside this is replaced in a filename component, so a stray id
#: cannot escape the directory. `.` is excluded, so no component can be `..`.
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")


@dataclass(frozen=True)
class CallTelemetry:
    """One provider call, as much of it as is safe to keep.

    Every field is a scalar fact about the request or its accounting. The
    deliberate omissions are the prompt, the response body and anything derived
    from either.
    """

    run_id: str
    project_id: str
    purpose: str
    attempt: int
    status: str
    provider: str | None = None
    model: str | None = None
    #: "ai_studio" | "vertex". Which endpoint the call actually reached.
    endpoint: str | None = None
    #: "adc" | "api_key". The credential *mode*, never a credential.
    auth: str | None = None
    project: str | None = None
    location: str | None = None
    max_output_tokens: int | None = None
    thinking_level: str | None = None
    #: The response contract this call asked for, by class name, and a digest
    #: of the reduced schema actually sent. The staged paths build their schema
    #: at runtime - narrowed per batch, per screen, per declared id - so the
    #: purpose alone does not identify the shape a call was held to, and two
    #: runs of the same stage can legitimately differ. A fingerprint is what
    #: lets a failed run be compared with a later successful one. A name and
    #: twelve hex characters: no schema body, no prompt, no credential.
    response_schema: str | None = None
    response_schema_fingerprint: str | None = None
    prompt_version: int | None = None
    segment_count: int | None = None
    input_tokens: int | None = None
    output_tokens: int | None = None
    thinking_tokens: int | None = None
    latency_ms: int | None = None
    stop_reason: str | None = None
    error_type: str | None = None
    #: The error's stable `code`, never its message: a message can quote the
    #: provider's prose about our request.
    error_code: str | None = None
    #: Running totals after this call, so a truncated file still costs the run.
    calls_made: int | None = None
    run_output_tokens: int | None = None
    run_estimated_cost: float | None = None

    def to_document(self) -> dict[str, Any]:
        return {
            "telemetry_version": TELEMETRY_VERSION,
            "recorded_at": datetime.now(UTC).isoformat(),
            **asdict(self),
        }


def _safe(component: str) -> str:
    return _UNSAFE.sub("-", component)[:64] or "unknown"


def telemetry_filename(run_id: str) -> str:
    """One file per run, so a run's whole cost is read without a join."""
    return f"run_{_safe(run_id)}.jsonl"


def append_call_telemetry(directory: str | Path, call: CallTelemetry) -> Path:
    """Append one line to the run's telemetry file and return its path.

    Creates the directory if needed. Raises on any filesystem problem — the
    caller decides that a failed write is non-fatal, so that decision stays
    visible at the call site rather than hidden here.
    """
    target = Path(directory)
    target.mkdir(parents=True, exist_ok=True)
    path = target / telemetry_filename(call.run_id)
    line = json.dumps(call.to_document(), ensure_ascii=False)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(f"{line}\n")
    return path


def read_run_telemetry(directory: str | Path, run_id: str) -> list[dict[str, Any]]:
    """Every recorded call for one run, in order. For tests and for operators.

    A malformed trailing line is skipped rather than raising: the file is
    append-only and a crash mid-write should not make the rest unreadable.
    """
    path = Path(directory) / telemetry_filename(run_id)
    if not path.exists():
        return []
    records: list[dict[str, Any]] = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            records.append(json.loads(line))
        except ValueError:
            continue
    return records


def new_run_id() -> str:
    """A fallback id, for a call recorded before any run row exists."""
    return uuid.uuid4().hex
