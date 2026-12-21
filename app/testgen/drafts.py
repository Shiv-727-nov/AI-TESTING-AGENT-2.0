"""A rejected test-suite draft, kept so the next attempt repairs instead of regenerating.

**The failure this exists for.** On 2026-10-25 a ParcelPilot generation's first
call returned a complete 110-case suite. It parsed against the request's own
contract, reached the quality gate, and was held there by nine repairable
problems — six `missing_test_data`, two `unreproducible_precondition`, one
`unsupported_behavior_support`. The bounded repair went out to fix exactly
those nine, and its connection dropped: `ReadError`, "could not connect to the
provider". The run rolled back whole, and 33,942 generated output tokens of
nearly-valid work went with it. The next request would have started from
nothing and paid for the whole suite again.

That is not a model problem, a schema problem or a validation problem. It is
the same all-or-nothing shape the reconstruction path solved in M3 with
`app.flow.checkpoints`, and this is that mechanism applied to the one stage
that had none.

**What is kept, and when.** The moment an attempt produces a suite that
*parses* and is then refused by a gate, the parsed draft and its prompt-ready
problem lines are written to `processing_run_chunks` on the store's own
transaction — so they survive the rollback of the run that produced them, a
transport failure in the repair that follows, and a process that dies between
the two. Nothing is written for a response that never parsed: there is no
draft then, and `app.testgen.capture` already keeps the rejected text.

**When it is reused.** A later generation for the same project resumes from
the draft only when every one of these holds:

* the approved flow version is the same one,
* the prompt version is the same,
* the request's segment catalogue is the same,
* the provider-facing schema fingerprints the same, and
* the project still has **no** persisted suite.

The first four are the fingerprint below. The last is the caller's check and is
deliberately strict: once a suite exists, a new request means "generate
another one", and resuming a stale draft would quietly answer a different
question. Anything that does not match means the draft is ignored and the
ordinary first call is made — resumption is an optimisation that is allowed to
decline, never a shortcut that changes what is produced.

**It changes nothing about what is accepted.** A resumed repair is the same
bounded repair, with the same problems and the same draft it would have had
seconds later in the original run; its output is revalidated by
`TestGenerationService._validate` in full. The repair budget is unchanged: a
resumed run still makes at most one re-ask.

Pure except for the store it is handed: no provider, no network, no session of
its own.
"""

from __future__ import annotations

import hashlib
import json
import logging
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)

__all__ = [
    "DRAFT_PURPOSE",
    "ResumableDraft",
    "draft_fingerprint",
    "load_resumable_draft",
    "save_rejected_draft",
]

#: The `processing_run_chunks.purpose` these rows use. Distinct from every
#: reconstruction purpose, so a draft is never mistaken for a flow batch and
#: `reusable_index` can ask for one without seeing the others.
DRAFT_PURPOSE = "test_generation_draft"

#: One row per request, because a generation is one unit of work. The index is
#: part of the table's uniqueness constraint, not a sequence this stage walks.
DRAFT_INDEX = 0

#: How many problem lines travel with a draft. The repair prompt is bounded by
#: the same reasoning as `app.llm.gemini._validation_problems`: a round told
#: about more defects than it can fix in one answer is not more likely to
#: succeed, and an unbounded list is how a stored record grows without limit.
MAX_PROBLEM_LINES = 60


@dataclass(frozen=True)
class ResumableDraft:
    """A parsed suite that a gate refused, and why.

    `problems` are the prompt-ready lines the service derived when it refused
    the draft — the same strings `build_test_suite_repair_prompt` takes, so a
    resumed repair asks for exactly what the interrupted one would have.
    """

    suite: dict[str, Any]
    problems: tuple[str, ...]
    fingerprint: str
    run_id: uuid.UUID | None = None

    @property
    def case_count(self) -> int:
        return len(self.suite.get("qa") or []) + len(self.suite.get("developer") or [])

    def to_metrics(self) -> dict[str, Any]:
        """Counts for a run record. No case prose, no problem text."""
        return {
            "resumed_from_draft": True,
            "draft_case_count": self.case_count,
            "draft_problem_count": len(self.problems),
            "draft_fingerprint": self.fingerprint,
            "draft_run_id": str(self.run_id) if self.run_id else None,
        }


def draft_fingerprint(
    *,
    flow_version_id: uuid.UUID | str,
    prompt_version: int,
    schema_fingerprint: str | None,
    segment_ids: Sequence[str],
) -> str:
    """The identity of the request a draft answers.

    Four facts, because changing any one of them makes the draft an answer to a
    different question: the flow it was generated from, the prompt that asked,
    the provider-facing contract it was held to, and the catalogue it was
    allowed to cite. `schema_fingerprint` may be `None` for a provider that
    reports none, and is then simply absent from the digest rather than
    guessed at.

    Sixteen hex characters of SHA-256 over a canonical form, so the same
    request always produces the same value and any change produces a different
    one.
    """
    material = json.dumps(
        {
            "flow_version_id": str(flow_version_id),
            "prompt_version": prompt_version,
            "schema_fingerprint": schema_fingerprint,
            "segment_ids": sorted(dict.fromkeys(segment_ids)),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def save_rejected_draft(
    store: Any,
    run_id: uuid.UUID,
    *,
    fingerprint: str,
    suite: dict[str, Any],
    problems: Sequence[str],
    segment_ids: Sequence[str],
    prompt_version: int | None = None,
) -> bool:
    """Record a parsed-but-refused draft, best-effort.

    Returns whether it was written. Best-effort by contract, like every other
    diagnostic in this package: a draft that cannot be saved must not replace
    the failure that was being reported, so every error is swallowed and the
    caller carries on raising what it was going to raise.

    `store` is an `app.flow.checkpoints.CheckpointStore`, which writes on its
    own session — that is the whole point, because the run that produced this
    draft is about to be rolled back.
    """
    if store is None or not suite:
        return False
    try:
        store.record_completed(
            run_id,
            purpose=DRAFT_PURPOSE,
            chunk_index=DRAFT_INDEX,
            segment_ids=list(segment_ids),
            output={
                "suite": suite,
                "problems": [str(line) for line in problems][:MAX_PROBLEM_LINES],
            },
            prompt_version=prompt_version,
            fingerprint=fingerprint,
        )
    except Exception:  # pragma: no cover - a diagnostic must never fail a run
        logger.warning("could not save the rejected test-suite draft", exc_info=True)
        return False
    return True


def load_resumable_draft(
    store: Any,
    project_id: uuid.UUID,
    *,
    fingerprint: str,
    prompt_version: int | None = None,
) -> ResumableDraft | None:
    """The newest draft of this project that answers *this* request, if any.

    Returns `None` for anything that does not match exactly — a different flow
    version, prompt, catalogue or schema, a row without output, a row whose
    stored shape is not what this module writes. A draft that cannot be trusted
    is not a draft; the caller then makes the ordinary first call.

    Best-effort on the read as well: a store that cannot be reached must not
    stop a generation that would otherwise proceed.
    """
    if store is None:
        return None
    try:
        index = store.reusable_index(project_id, purpose=DRAFT_PURPOSE)
    except Exception:  # pragma: no cover - defensive, same reason as above
        logger.debug("could not read saved test-suite drafts", exc_info=True)
        return None

    checkpoint = index.get((DRAFT_INDEX, fingerprint))
    if checkpoint is None:
        return None
    if not checkpoint.reusable_for(fingerprint=fingerprint, prompt_version=prompt_version):
        return None

    output = checkpoint.output or {}
    suite = output.get("suite")
    problems = output.get("problems")
    if not isinstance(suite, dict) or not suite.get("qa"):
        return None
    lines = (
        tuple(str(line) for line in problems if isinstance(line, str))
        if isinstance(problems, list)
        else ()
    )
    if not lines:
        # A draft with no problems is not resumable: a repair prompt needs at
        # least one thing to fix, and a draft that was refused always had one.
        return None
    return ResumableDraft(suite=suite, problems=lines, fingerprint=fingerprint)
