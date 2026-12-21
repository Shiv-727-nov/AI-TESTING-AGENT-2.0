"""Off-by-default forensic capture of a rejected test suite.

**The gap this closes.** A rejected suite is rolled back whole — the
`processing_runs` row, the `llm_calls` rows and the draft itself — so when a
69-case CampusOne generation was refused on 2026-10-24 over ten executability
problems, nothing survived. The problems were readable in the 422 response and
the suite that carried them was gone. `tests/test_testgen_executability.py` has
to *reconstruct* those cases from a bug report, which is the cost of not having
this.

The flow path has had `app.flow.capture` since M3 for exactly this reason. This
is its counterpart, shaped for what a rejected *suite* needs explaining:

* which gate refused it, and at which phase — a first attempt, a deterministic
  repair, a model repair, or the final revalidation. "It failed the quality
  gate" and "it still failed after being repaired" call for different reading.
* every problem's path, kind and detail, which is what a reviewer acts on -
  from whichever list the refusing layer filled. A gate fills `problems` or
  `quality_problems`; a **provider-side schema rejection** fills
  `output_problems` instead, and reading only the first two is how a real
  ParcelPilot refusal was captured with `problem_count: 0` and nothing at all
  to say which field had been refused.
* the environment contract the prompt carried, as **counts and segment ids**.
  That answers the first question a `unreproducible_precondition` raises — was
  the model even told what this project provides? — without copying the quoted
  source prose a second time.
* the draft suite, which is the artifact nothing else preserves - or, when
  the suite never parsed, the provider's own rejected text, which is then the
  only record of what the model actually wrote.

**What may be written is an allowlist, not a filter**, the same contract
`app.flow.capture` states: `to_document` names every field it emits, so a value
reaches the file only by being added here deliberately. No settings are
serialized, no environment is read, no exception is rendered whole — the
failure is described through `app.diagnostics`, whose own positive allowlist
excludes credentials and raw provider output.

A capture **may** contain source-derived text, in the draft suite's own case
prose. That is the point of it, and it is why the file goes to an operator's
local directory and never to the database.

Writing is best-effort by contract: the caller treats every failure here as
non-fatal, because a diagnostic must never replace the error it was trying to
explain.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Schema of the capture file itself, so a reader can tell formats apart.
#: Deliberately independent of `app.flow.capture.CAPTURE_VERSION`: the two files
#: describe different artifacts and will move for different reasons.
CAPTURE_VERSION = 1

#: Written under this subdirectory of the configured capture directory, so a
#: rejected suite and a rejected flow never land in one listing. Reusing
#: `FLOW_DEBUG_CAPTURE_DIR` is deliberate - the operator has already said where
#: diagnostics may be written, and a second setting would be a second thing to
#: forget to turn on.
SUBDIRECTORY = "testgen"

#: Anything outside this is replaced in a filename component, so a stray id
#: cannot escape the capture directory. `.` is excluded too, so no component can
#: contain `..`.
_UNSAFE = re.compile(r"[^A-Za-z0-9_-]")

#: The most problems written to one file. A suite can fail every case; the
#: whole set is what makes the file useful, so this is high - but it is bounded,
#: because an unbounded list is how a diagnostic fills a disk.
MAX_PROBLEMS = 500


@dataclass(frozen=True)
class RejectedSuite:
    """One rejected generation, and the context needed to interpret it.

    `phase` is the field that distinguishes this from a flow capture, and the
    one a reader looks at first: the same gate refusing a first attempt and
    refusing a repaired suite are different failures with different remedies.
    """

    project_id: str
    run_id: str
    #: 0 for the first generation, 1 for the repaired attempt.
    attempt: int
    #: Which stage refused it: the purpose recorded on the call, e.g.
    #: "test_generation" or "test_generation_repair".
    stage: str
    #: What had been tried when it was refused. See `PHASES`.
    phase: str
    error_type: str
    error_code: str
    error_message: str
    #: `QualityProblem.to_dict()` rows, or the equivalent for another gate:
    #: already-scrubbed paths, kinds and details, the same structure that is
    #: safe to store in `processing_runs.error_details`.
    problems: list[dict[str, Any]]
    prompt_version: int | None = None
    provider: str | None = None
    model: str | None = None
    #: Segment counts the prompt carried, so a suite can be read against the
    #: catalogue it was written from.
    segment_count: int | None = None
    directive_count: int | None = None
    #: `EnvironmentContract.to_metrics()`: counts and cited segment ids, never
    #: the quoted prose. Answers "was the model told what this project
    #: provides?" without duplicating the source.
    environment: dict[str, Any] | None = None
    #: `app.diagnostics.diagnose(exc).to_ui_payload()`, whose own allowlist is
    #: what keeps an exception from being serialized whole.
    diagnostic: dict[str, Any] | None = None
    #: The rejected draft — the artifact nothing else preserves.
    draft_suite: dict[str, Any] | None = None
    #: The provider's rejected **text**, for the failure where no draft exists.
    #:
    #: A suite refused by a gate arrives parsed, and `draft_suite` above is it.
    #: A suite refused by Pydantic at the provider seam never became an object
    #: at all: `LLMError.raw_output` is the only record of it, and without this
    #: field a capture of that failure held nothing but the counts. That is
    #: exactly the shape the ParcelPilot refusal had.
    #:
    #: Bounded by the call's own `max_output_tokens`, and no wider in kind than
    #: `draft_suite`: both are model output derived from the source, which is
    #: why this file is written to an operator's local directory and never to
    #: the database. `app.flow.capture.RejectedAttempt` keeps the same field for
    #: the same reason.
    raw_output: str | None = None
    #: Deterministic repairs that were applied before this refusal, if any.
    repairs_applied: list[dict[str, Any]] = field(default_factory=list)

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
            "stage": self.stage,
            "phase": self.phase,
            "prompt_version": self.prompt_version,
            "provider": self.provider,
            "model": self.model,
            "segment_count": self.segment_count,
            "directive_count": self.directive_count,
            "environment": self.environment,
            "error": {
                "type": self.error_type,
                "code": self.error_code,
                "message": self.error_message,
                "problem_count": len(self.problems),
                "problems_truncated": len(self.problems) > MAX_PROBLEMS,
                "problems": self.problems[:MAX_PROBLEMS],
                "diagnostic": self.diagnostic,
            },
            "repairs_applied": self.repairs_applied,
            "draft_suite": self.draft_suite,
            "raw_output": self.raw_output,
        }


#: The phases a refusal can happen at, named so a reader does not have to infer
#: it from `stage` and `attempt` together.
PHASES = (
    #: The first generation was refused and nothing had been tried yet.
    "initial_validation",
    #: A deterministic repair ran and the suite was still refused.
    "after_deterministic_repair",
    #: The model repair's output was refused.
    "after_model_repair",
)


def _safe(component: str) -> str:
    return _UNSAFE.sub("-", component)[:64] or "unknown"


def capture_filename(attempt: RejectedSuite, *, now: datetime | None = None) -> str:
    """A sortable, collision-resistant name for one rejected suite.

    Timestamp first so a directory lists in run order, then the run id, the
    attempt and the phase — enough to pick the right file out of a listing
    without opening any of them.
    """
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%S%f")
    return (
        f"{stamp}_{_safe(attempt.run_id)}_attempt{attempt.attempt}"
        f"_{_safe(attempt.phase)}_{uuid.uuid4().hex[:8]}.json"
    )


def write_rejected_suite(directory: str | Path, attempt: RejectedSuite) -> Path:
    """Write one capture file and return its path.

    Creates `directory/testgen/` if it does not exist. Raises on any filesystem
    problem — the caller decides that a failed capture is non-fatal, so that
    decision stays visible at the call site rather than hidden in here.
    """
    target = Path(directory) / SUBDIRECTORY
    target.mkdir(parents=True, exist_ok=True)
    path = target / capture_filename(attempt)
    path.write_text(
        json.dumps(attempt.to_document(), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return path


def sanitized_diagnostic(exc: BaseException) -> dict[str, Any] | None:
    """The allowlisted diagnostic for `exc`, or `None` if it cannot be built.

    The same wrapper, and the same reasoning, as
    `app.flow.capture.sanitized_diagnostic`: the derivation belongs inside the
    module that owns the file's allowlist, and a classifier that somehow raised
    must not cost the whole capture — including the draft suite, which is
    usually the most useful part of it.
    """
    from app.diagnostics import diagnose

    try:
        return diagnose(exc).to_ui_payload()
    except Exception:  # pragma: no cover - defensive; see the docstring
        logger.warning(
            "could not classify %s for the test-suite capture",
            type(exc).__name__,
            exc_info=True,
        )
        return None
