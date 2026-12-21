"""Recording which processing stage asserted a source reference.

**Two different questions, and this module answers only the second.**
`SourceRef.confidence` and `inference_reason` are *claim* provenance: whether
the segment states the claim or the claim was derived from it. That is a fact
about the evidence and it must never change because of where a claim was last
handled. `asserted_by` is *stage* provenance: which pipeline stages produced or
carried this reference. A directly observed claim that passed through synthesis
is still directly observed, and keeping the two apart is what stops one from
being read as the other.

**Append-only, so a merge explains itself.** A stage adds its name to the end
rather than replacing what is there. When the document path unions two batches'
references, or a repair splices a corrected finding back in, the result says
which stages were involved and in what order — a single overwritten field would
report only the last one, which is the least interesting.

**Stamped on the serialised payload.** A reference can sit anywhere in an
artifact: on a screen, an element, a validation inside an element, an action, a
rule, an edge, or on the artifact root. Walking the typed models would mean a
function per container that drifts as the schema grows, so this recurses over
the dumped JSON and recognises a reference by its own shape. The caller
re-validates afterwards, so nothing reaches storage unchecked.
"""

from __future__ import annotations

from typing import Any

__all__ = ["stamp_stage"]

#: What makes an object a source reference, structurally. `segment_id` alone is
#: not enough - `SourceSegment` has one too - so the pair is required, and
#: `SourceSegment` has no `confidence`.
_REFERENCE_KEYS = ("segment_id", "confidence")


def _looks_like_reference(node: dict[str, Any]) -> bool:
    return all(key in node for key in _REFERENCE_KEYS)


def stamp_stage(payload: Any, stage: str) -> Any:
    """Append `stage` to every source reference's `asserted_by`, in place.

    Idempotent per stage in the one way that matters: a stage already at the end
    of the list is not added twice, so re-validating or re-stamping the same
    payload does not inflate the history. A stage that appears earlier *is*
    added again, because a reference that genuinely passed through extraction,
    then synthesis, then extraction again has a history worth reading.

    Returns the same object it was given, mutated, so a caller can use it
    inline. Anything that is not a dict or list is returned untouched.
    """
    if isinstance(payload, list):
        for item in payload:
            stamp_stage(item, stage)
        return payload
    if not isinstance(payload, dict):
        return payload

    if _looks_like_reference(payload):
        history = payload.get("asserted_by")
        if not isinstance(history, list):
            history = []
        if not history or history[-1] != stage:
            history = [*history, stage]
        payload["asserted_by"] = history

    for value in payload.values():
        stamp_stage(value, stage)
    return payload
