"""Shared building blocks for the Pydantic contracts.

The schemas in `app.schemas` are the payload contracts exchanged between the
backend, the LLM layer, persisted JSONB artifacts and the frontend. They
deliberately do not import SQLAlchemy or `app.models`: the ORM describes
storage, these describe payloads.
"""

from collections.abc import Iterable
from typing import Annotated

from pydantic import BaseModel, ConfigDict, StringConstraints

# Free text that must carry content; surrounding whitespace is stripped first,
# so "   " is rejected.
NonEmptyStr = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

# Free text whose surrounding whitespace is **part of the value**, so it must
# survive validation. `NonEmptyStr` strips, which is right for a title or a
# description and wrong for anything quoted: `SourceSegment.text` already keeps
# source material verbatim for this reason, and a test step's `test_data` has
# the same need — a case that enters "  Test@Example.com  " to exercise a
# trimming rule cannot be expressed by a type that trims it first.
#
# Still non-blank: `min_length` alone would admit "   ", so every field using
# this pairs it with a not-blank validator, as `SourceSegment.text` does.
VerbatimStr = Annotated[str, StringConstraints(min_length=1)]

# Stable, machine-referenceable IDs (segment_id, screen_id, element_id, ...).
# The 64-char limit matches `source_segments.segment_id` (VARCHAR(64)).
Identifier = Annotated[
    str,
    StringConstraints(
        strip_whitespace=True,
        min_length=1,
        max_length=64,
        pattern=r"^[A-Za-z0-9][A-Za-z0-9_.:\-]*$",
    ),
]


class ContractModel(BaseModel):
    """Base for every contract: unknown keys are errors, not silently dropped.

    **`revalidate_instances="always"` closes a real gap, verified against the
    installed pydantic (2.13.5) rather than assumed.**

    What pydantic already did without it: a model *validator* re-runs when an
    instance is placed into a containing contract, so a `Screen` whose
    `model_copy` left an action pointing at a removed element is still refused by
    `Screen._check_internal_references` on its way into `FlowDraft`, and
    `model_construct` is caught the same way.

    What it did *not* do: re-check the **field** constraints of an already-built
    nested instance. `Element(...).model_copy(update={"label": ""})` produces an
    element whose `label` is empty against a `NonEmptyStr` annotation, and
    placing it in a `Screen` and then a `FlowDraft` accepted it at every step —
    the copy writes straight into `__dict__`, and a nested instance was taken on
    trust. An empty label could therefore reach a persisted artifact.

    The config has to sit on the model being revalidated, which is why it is
    here on the shared base rather than on any one container: setting it on a
    container had no effect, and `"subclass-instances"` does not help because
    the instances in question are of the exact annotated class. `"always"` is
    the only value that closes it.

    What it still cannot close, because no config can: `model_copy` on a
    *container* never validates, so `flow.model_copy(update=...)` yields a
    `Flow` whose own validators have not run. That is a call-site obligation,
    and the established answer in this codebase is to re-parse the dump —
    `app.flow.staged.with_actions` and `app.flow.transcript` both do exactly
    that.
    """

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")


def duplicates(values: Iterable[str]) -> list[str]:
    """Values that occur more than once, in first-repeat order."""
    seen: set[str] = set()
    repeated: dict[str, None] = {}
    for value in values:
        if value in seen:
            repeated[value] = None
        seen.add(value)
    return list(repeated)
