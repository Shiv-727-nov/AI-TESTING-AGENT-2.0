"""Finishing an answer the provider ran out of room for, in parts.

**The gap this closes.** `app.llm.truncation` made a `MAX_TOKENS` response
*legible*: the partial text is preserved and measured, so a failure can say it
got through six screens of fifteen. It still failed. Those six screens were
generated, billed, structurally valid and then thrown away, and the only
remedies on offer were "raise the ceiling" and "divide the request" — neither of
which uses what already arrived.

This module uses it. A truncated collection becomes the first *part* of a
multi-part answer: the complete items are kept, a continuation asks only for
what is missing, and the parts are merged into one artifact that is then
validated against the full contract exactly as a single-call answer would be.

**Why a new request and not a resumed one.** No provider in this stack exposes
a resume: there is no handle on a finished generation to continue from, and
schema-constrained decoding starts over each time. So a continuation is an
ordinary structured call whose *prompt* carries an exclusion list — see
`app.flow.prompt.build_continuation_prompt`. That is the honest mechanism, and
it is why the identities of accepted items matter more here than their content.

**Six properties this is built around.**

1. **Nothing completed is asked for twice.** Accepted items are excluded by
   identity, and an item whose identity is already held is discarded rather
   than appended — so a model that ignores the instruction cannot inflate the
   result.
2. **Nothing incomplete is accepted.** Every raw item is parsed through the
   stage's own item model before it is kept. An item that fails is recorded as
   that part's problem; it is never dropped quietly and never half-kept.
3. **The *combined* result faces the whole contract.** `merge` rebuilds one
   instance of the response model from the accumulated items, so the schema,
   the cross-reference rules and — because the caller hands the merged result
   to its existing `finalize` — the semantic completeness checks all run on the
   total. A short collection is rejected there, as it always was.
4. **Disagreement is a conflict, not a silent last-write-wins.** Two parts that
   give different values for the same non-collection field, or two different
   bodies under one identity, stop the continuation and say so.
5. **Progress is the bound, not a part count.** The loop ends when a part adds
   no new item. There is deliberately no `max_parts`: a ceiling on parts is a
   ceiling on output, which is the thing this exists to avoid. What bounds
   spend is the run's own *configured* budget, enforced where every other call
   is enforced — `FlowService._call_provider` reserves before asking and
   `BudgetExceededError` propagates untouched.
6. **It survives the process dying.** Each part is checkpointed through
   `app.flow.checkpoints` on its own transaction, keyed by a fingerprint of the
   request, so a resumed run restores the accepted items and asks only for the
   remainder.

**What it does not do.** It does not close brackets, infer missing fields, or
make a truncated item whole. It does not reorder a collection. It does not
invent an expected total. And it never returns a result the caller has not
validated — `ContinuationOutcome.merged` is a model instance, and producing one
is the only way out of the loop that is not an exception.

Pure except for the callback it is handed: no provider, no database, no network
and no clock of its own.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, create_model

from app.core.errors import LLMError
from app.llm.base import LLMResult, LLMUsage
from app.llm.truncation import (
    extract_complete_items,
    extract_complete_members,
    salvage_truncated_json,
)

__all__ = [
    "CONTINUATION_DETAIL_KEY",
    "ENVELOPE_VERSION",
    "ContinuationContract",
    "ContinuationOutcome",
    "ContinuationPart",
    "ContinuationState",
    "IncompleteOutput",
    "continuation_fingerprint",
    "continuation_part_model",
    "merge",
    "run_with_continuation",
]

#: Stamped onto a failing call's `details` so a run's own record says how many
#: parts were accepted before it stopped. Allowlisted in `app.diagnostics`.
CONTINUATION_DETAIL_KEY = "continuation"

#: The durable envelope's version. Bumped when its *shape* changes, so a
#: checkpoint written under the old shape is ignored rather than misread —
#: the same rule `app.flow.checkpoints.FINGERPRINT_VERSION` follows.
#:
#: 1 - accepted items, identities, per-part records, carried fields.
ENVELOPE_VERSION = 1

#: What the provider reports when a response ran out of room. Duplicated from
#: `app.llm.gemini` rather than imported, so this module stays free of the
#: provider package — the same reason `app.flow.failures` duplicates it.
TRUNCATED_STOP_REASON = "MAX_TOKENS"


class IncompleteOutput(LLMError):
    """A continuation that could not be finished, with everything it did get.

    An `LLMError` subclass so every existing handler — the router's 502
    mapping, `app.diagnostics`, `app.flow.failures`, `_record_chunk_failure` —
    treats it exactly as it treats any other provider failure. What it adds is
    the state: `state` carries the accepted items so a caller can checkpoint
    them, and `details` carries the counts so the stored diagnostic says where
    it got to.

    Deliberately **not** marked repairable. A repair re-asks the same question;
    this failed because the answer is bigger than the room available, and the
    remedies are the stage's ceiling, a smaller batch, or a provider that will
    finish. Marking it repairable would buy the same truncation again, which is
    the reasoning `app.llm.gemini` already applies to a bare `MAX_TOKENS`.
    """

    def __init__(
        self, message: str, *, state: ContinuationState, details: Mapping[str, Any] | None = None
    ) -> None:
        # Two shapes, for two readers, and the split is deliberate.
        #
        # The nested `continuation` dict is stored verbatim:
        # `_record_chunk_failure` writes `exc.details` straight into JSONB, so a
        # per-part history survives there for forensics.
        #
        # The flat `continuation_*` scalars are for the API. `app.diagnostics`
        # sanitizes one level and stringifies anything deeper, so a nested
        # payload would reach a reader mangled — the same reason
        # `app.flow.navigation_schema` keeps its stamped profile flat.
        payload = {
            **(details or {}),
            CONTINUATION_DETAIL_KEY: state.to_metrics(),
            "continuation_parts": len(state.parts),
            "continuation_accepted": state.accepted_count,
            "continuation_collection": state.contract.collection,
            "continuation_duplicates_discarded": sum(len(part.duplicates) for part in state.parts),
            "continuation_items_rejected": sum(len(part.rejected) for part in state.parts),
            "continuation_conflicts": len(state.conflicts),
        }
        super().__init__(message, details=payload)
        self.state = state


@dataclass(frozen=True)
class CollectionSpec:
    """One identified collection a response model can be continued on."""

    name: str
    identity_fields: tuple[str, ...]
    item_label: str = "item"

    def identity_of(self, item: Any) -> str | None:
        """The item's identity, or `None` when it declares none."""
        if not isinstance(item, Mapping):
            return None
        for field_name in self.identity_fields:
            value = item.get(field_name)
            if isinstance(value, str) and value.strip():
                return value
            if isinstance(value, int | float) and not isinstance(value, bool):
                return str(value)
        return None


@dataclass(frozen=True)
class ContinuationContract:
    """Which collection of a response model may be continued, and how.

    Declarative on purpose. A callable identity function would be more general
    and could not be stored, compared across a resume, or read by a test
    asserting what a stage declared — and this has to survive in a checkpoint.

    `identity_fields` is tried in order and the first one present on an item
    wins, so one contract serves models that name their key differently. An
    item carrying none of them has no identity: it cannot be de-duplicated or
    excluded, so `run_with_continuation` refuses to continue rather than risk
    asking for it again.
    """

    #: The field holding the continuable list, e.g. `screens`, `actions`, `qa`.
    collection: str
    #: Candidate identity fields, in preference order.
    identity_fields: tuple[str, ...]
    #: What one item is called, for the prompt and for messages.
    item_label: str = "item"
    #: Fields that must agree across parts. Empty means every non-collection
    #: scalar field must agree, which is the safe default.
    carried_fields: tuple[str, ...] = ()
    #: Further collections that carry **identities of their own**, and so are
    #: de-duplicated by identity rather than unioned by value.
    #:
    #: A test suite is the case this exists for: `GeneratedTestSuite` answers
    #: with `qa` *and* `developer`, both keyed by `test_id`, and neither is
    #: subordinate to the other. Treating `developer` as a `secondary` would
    #: union it by value — which de-duplicates an exact repeat and silently
    #: accepts a *revised* case under an id already held, the one thing the
    #: identity rule exists to refuse.
    also: tuple[CollectionSpec, ...] = ()
    #: Other list fields a continuation part may also contribute to, unioned
    #: across parts rather than taken from the first one.
    #:
    #: A document batch answers with `screens` **and** `supporting_quotes`, and
    #: the quotes belong to the screens they were read for. Taking only part 0's
    #: would leave every screen a later part contributed without the quotation
    #: its spans are localised from — a quiet loss of evidence, which is exactly
    #: what this whole area exists to prevent. Appended in part order and never
    #: de-duplicated, because these carry no identity and two identical
    #: quotations from different screens are two facts.
    secondary_collections: tuple[str, ...] = ()

    @property
    def primary(self) -> CollectionSpec:
        """`collection` as a spec, so one loop can serve every collection."""
        return CollectionSpec(
            name=self.collection,
            identity_fields=self.identity_fields,
            item_label=self.item_label,
        )

    @property
    def specs(self) -> tuple[CollectionSpec, ...]:
        """Every identified collection, primary first."""
        return (self.primary, *self.also)

    def identity_of(self, item: Any) -> str | None:
        """The primary collection's identity for `item`, or `None`."""
        return self.primary.identity_of(item)


@dataclass(frozen=True)
class ContinuationPart:
    """One provider answer inside a continuation, and what it contributed."""

    index: int
    stop_reason: str | None
    #: Identities accepted from this part, in the order they arrived.
    accepted: tuple[str, ...] = ()
    #: Identities this part re-sent that were already held, so discarded.
    duplicates: tuple[str, ...] = ()
    #: Items this part sent that did not validate, as location/message pairs.
    rejected: tuple[dict[str, Any], ...] = ()
    #: Characters the part produced, so a reader can see the size pattern.
    text_length: int = 0
    #: What this part cost. Recorded for a *truncated* part too — those are read
    #: from the failure's own `details`, because a part that ran out of room was
    #: generated and billed in full and is the expensive half of a continuation.
    input_tokens: int = 0
    output_tokens: int = 0

    @property
    def progressed(self) -> bool:
        return bool(self.accepted)

    def to_dict(self) -> dict[str, Any]:
        return {
            "index": self.index,
            "stop_reason": self.stop_reason,
            "accepted": list(self.accepted),
            "duplicates": list(self.duplicates),
            "rejected": [dict(problem) for problem in self.rejected],
            "text_length": self.text_length,
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
        }


@dataclass
class ContinuationState:
    """Everything accepted so far, and how it got here.

    Mutable, unlike most contracts in this package, because it *is* the
    accumulator. It is converted to a frozen envelope for storage and rebuilt
    from one on resume, and those two functions are each other's inverse —
    `test_an_interrupted_continuation_resumes_from_its_checkpoint` is what
    keeps them so.
    """

    contract: ContinuationContract
    #: Accepted item bodies, in arrival order. Raw mappings, as the provider
    #: sent them and the item model accepted them.
    items: list[Any] = field(default_factory=list)
    #: Identities of `items`, parallel and in the same order.
    identities: list[str] = field(default_factory=list)
    parts: list[ContinuationPart] = field(default_factory=list)
    #: Non-collection scalar fields, from the first part that supplied each.
    carried: dict[str, Any] = field(default_factory=dict)
    #: `secondary_collections`, accumulated across every part.
    secondary: dict[str, list[Any]] = field(default_factory=dict)
    #: Accepted bodies of each `also` collection, keyed by its name.
    extra: dict[str, list[Any]] = field(default_factory=dict)
    #: Their identities, parallel to `extra` and in the same order.
    extra_identities: dict[str, list[str]] = field(default_factory=dict)
    #: Disagreements found between parts, which stop the continuation.
    conflicts: list[dict[str, Any]] = field(default_factory=list)

    @property
    def accepted_count(self) -> int:
        """Accepted items across **every** identified collection.

        One number rather than per-collection, because it is what the progress
        bound and the "is this a continuation?" question both turn on: a part
        that added only developer cases still made progress.
        """
        return len(self.items) + sum(len(bucket) for bucket in self.extra.values())

    def bucket(self, spec: CollectionSpec) -> tuple[list[Any], list[str]]:
        """`(items, identities)` for `spec`, created on first use.

        The primary collection keeps its own two fields so the envelope shape
        and every existing caller are unchanged; the rest live in the maps.
        """
        if spec.name == self.contract.collection:
            return self.items, self.identities
        return (
            self.extra.setdefault(spec.name, []),
            self.extra_identities.setdefault(spec.name, []),
        )

    def holds(self, identity: str) -> bool:
        """Whether any identified collection already holds `identity`.

        Deliberately across all of them. A suite's `test_id` is unique across
        `qa` and `developer` together, so an id arriving in the other list is
        the same case moved, not a new one — and asking for it again under a
        different key would duplicate work the exclusion list was meant to
        prevent.
        """
        if identity in self.identities:
            return True
        return any(identity in bucket for bucket in self.extra_identities.values())

    def all_identities(self) -> list[str]:
        """Every accepted identity, primary collection first."""
        found = list(self.identities)
        for spec in self.contract.also:
            found.extend(self.extra_identities.get(spec.name, []))
        return found

    def to_metrics(self) -> dict[str, Any]:
        """Counts and identities only — never an item's body.

        This reaches a stored `error_details` through `IncompleteOutput`, where
        model-authored content must not go, so it carries identities (which the
        caller's own catalogue already contains) and numbers.
        """
        return {
            "collection": self.contract.collection,
            "parts": len(self.parts),
            "accepted": self.accepted_count,
            "accepted_identities": self.all_identities(),
            "accepted_by_collection": {
                spec.name: len(self.bucket(spec)[0]) for spec in self.contract.specs
            },
            "duplicates_discarded": sum(len(part.duplicates) for part in self.parts),
            "items_rejected": sum(len(part.rejected) for part in self.parts),
            "conflicts": list(self.conflicts),
            "part_detail": [part.to_dict() for part in self.parts],
        }

    def to_envelope(self) -> dict[str, Any]:
        """The durable form, for a `processing_run_chunks` row."""
        return {
            "envelope_version": ENVELOPE_VERSION,
            "collection": self.contract.collection,
            "identity_fields": list(self.contract.identity_fields),
            "items": list(self.items),
            "identities": list(self.identities),
            "carried": dict(self.carried),
            "secondary": {key: list(value) for key, value in self.secondary.items()},
            "extra": {key: list(value) for key, value in self.extra.items()},
            "extra_identities": {key: list(value) for key, value in self.extra_identities.items()},
            "parts": [part.to_dict() for part in self.parts],
            "conflicts": list(self.conflicts),
        }

    @classmethod
    def from_envelope(
        cls, envelope: Mapping[str, Any] | None, contract: ContinuationContract
    ) -> ContinuationState | None:
        """Rebuild from a checkpoint, or `None` when it cannot be trusted.

        **Gated, never assumed**, in the same spirit as
        `app.flow.checkpoints.Checkpoint.reusable_for`: a mismatched envelope
        version, a different collection or a different identity rule all mean
        the stored parts were produced under rules this run does not share, so
        they are discarded rather than mixed in. The fingerprint of the request
        itself is checked by the caller, which is the other half.
        """
        if not isinstance(envelope, Mapping):
            return None
        if envelope.get("envelope_version") != ENVELOPE_VERSION:
            return None
        if envelope.get("collection") != contract.collection:
            return None
        if tuple(envelope.get("identity_fields") or ()) != contract.identity_fields:
            return None
        items = envelope.get("items")
        identities = envelope.get("identities")
        if not isinstance(items, list) or not isinstance(identities, list):
            return None
        if len(items) != len(identities):
            # One without the other cannot be de-duplicated against, so the
            # whole envelope is unusable.
            return None
        parts = [
            ContinuationPart(
                index=int(entry.get("index", position)),
                stop_reason=entry.get("stop_reason"),
                accepted=tuple(entry.get("accepted") or ()),
                duplicates=tuple(entry.get("duplicates") or ()),
                rejected=tuple(entry.get("rejected") or ()),
                text_length=int(entry.get("text_length", 0)),
                input_tokens=int(entry.get("input_tokens", 0)),
                output_tokens=int(entry.get("output_tokens", 0)),
            )
            for position, entry in enumerate(envelope.get("parts") or [])
            if isinstance(entry, Mapping)
        ]
        # A resume must continue the sequence, not restart it. Parts recorded
        # out of order mean something wrote them concurrently, and the accepted
        # set can no longer be trusted to be what the identities say.
        if [part.index for part in parts] != sorted({part.index for part in parts}):
            return None
        extra = envelope.get("extra") or {}
        extra_identities = envelope.get("extra_identities") or {}
        if not isinstance(extra, Mapping) or not isinstance(extra_identities, Mapping):
            return None
        if set(extra) - {spec.name for spec in contract.also}:
            # A stored collection this contract does not declare means the
            # envelope was produced under different rules, so none of it can
            # be trusted — the same reasoning as the identity-field gate.
            return None
        for name, bucket in extra.items():
            if not isinstance(bucket, list):
                return None
            if len(bucket) != len(extra_identities.get(name) or []):
                return None

        return cls(
            contract=contract,
            items=list(items),
            identities=[str(identity) for identity in identities],
            extra={str(key): list(value) for key, value in extra.items()},
            extra_identities={
                str(key): [str(identity) for identity in value]
                for key, value in extra_identities.items()
            },
            parts=parts,
            carried=dict(envelope.get("carried") or {}),
            secondary={
                str(key): list(value)
                for key, value in (envelope.get("secondary") or {}).items()
                if isinstance(value, list)
            },
            conflicts=list(envelope.get("conflicts") or []),
        )


@dataclass(frozen=True)
class ContinuationOutcome:
    """A finished multi-part answer: one merged model, and how it was built."""

    merged: BaseModel
    result: LLMResult[Any]
    state: ContinuationState

    @property
    def parts_used(self) -> int:
        return len(self.state.parts)

    @property
    def continued(self) -> bool:
        """Whether more than one call was needed. False for the common path."""
        return self.parts_used > 1


def continuation_fingerprint(*parts: str) -> str:
    """A digest identifying the request a stored continuation belongs to.

    Folded over the same kind of inputs `app.flow.checkpoints` digests — the
    prompt's own identity and the schema it asked against — so a changed
    prompt, a changed catalogue or a changed schema invalidates the stored
    parts instead of continuing an answer to a different question.
    """
    hasher = hashlib.sha256()
    hasher.update(f"v{ENVELOPE_VERSION}\n".encode())
    for item in parts:
        hasher.update(f"{item}\x1e".encode())
    return hasher.hexdigest()[:64]


def _item_model(schema: type[BaseModel], collection: str) -> type[BaseModel] | None:
    """The model one element of `collection` validates against, if it is one.

    Read off the response model's own annotation rather than configured
    separately, so a stage cannot declare a continuation against an item type
    its schema does not actually use.
    """
    field_info = schema.model_fields.get(collection)
    if field_info is None:
        return None
    annotation = field_info.annotation
    args = getattr(annotation, "__args__", ())
    for candidate in args:
        if isinstance(candidate, type) and issubclass(candidate, BaseModel):
            return candidate
    return None


def _validate_items(
    raw: Sequence[Any], item_model: type[BaseModel] | None
) -> tuple[list[Any], list[dict[str, Any]]]:
    """Split `raw` into items that validate and problems for those that do not.

    With no item model — a collection of scalars — everything passes through,
    because there is nothing to check it against and inventing a check here
    would be a second opinion about the contract.
    """
    if item_model is None:
        return list(raw), []
    kept: list[Any] = []
    problems: list[dict[str, Any]] = []
    for position, item in enumerate(raw):
        try:
            item_model.model_validate(item)
        except ValidationError as exc:
            problems.append(
                {
                    "position": position,
                    "problems": [
                        {
                            "loc": ".".join(str(part) for part in error.get("loc", ())),
                            "type": error.get("type"),
                            "msg": error.get("msg"),
                        }
                        for error in exc.errors()[:5]
                    ],
                }
            )
            continue
        kept.append(item)
    return kept, problems


def _absorb_into(
    state: ContinuationState,
    spec: CollectionSpec,
    raw: Sequence[Any],
    *,
    index: int,
    item_model: type[BaseModel] | None,
) -> tuple[list[str], list[str], list[dict[str, Any]]]:
    """Fold one collection's items into `state`, reporting what happened to each.

    Four outcomes per item, all recorded and none silent: accepted, discarded
    as a duplicate, rejected for not validating, or — for an item with no
    identity — rejected, because an item that cannot be named cannot be
    excluded from the next request and would be asked for again.
    """
    valid, problems = _validate_items(raw, item_model)
    items, identities = state.bucket(spec)
    accepted: list[str] = []
    duplicates: list[str] = []

    for item in valid:
        identity = spec.identity_of(item)
        if identity is None:
            problems.append(
                {
                    "position": None,
                    "collection": spec.name,
                    "problems": [
                        {
                            "loc": spec.name,
                            "type": "identity_missing",
                            "msg": (
                                f"a {spec.item_label} declaring none of "
                                f"{list(spec.identity_fields)} cannot be continued "
                                "around, because the next request could not "
                                "exclude it"
                            ),
                        }
                    ],
                }
            )
            continue
        if state.holds(identity):
            held = _held_body(state, identity)
            if held is not None and held != item:
                # The same name with a different body. Last-write-wins would
                # quietly replace a validated item with one the model revised
                # after being told not to, so it stops the continuation.
                state.conflicts.append(
                    {
                        "kind": "divergent_item",
                        "identity": identity,
                        "collection": spec.name,
                        "part": index,
                        "detail": (
                            f"part {index} returned a different {spec.item_label} "
                            f"under the identity {identity!r}, which was already "
                            "accepted"
                        ),
                    }
                )
            duplicates.append(identity)
            continue
        items.append(item)
        identities.append(identity)
        accepted.append(identity)

    return accepted, duplicates, problems


def _held_body(state: ContinuationState, identity: str) -> Any | None:
    """The body already accepted under `identity`, wherever it was accepted."""
    if identity in state.identities:
        return state.items[state.identities.index(identity)]
    for name, bucket in state.extra_identities.items():
        if identity in bucket:
            return state.extra[name][bucket.index(identity)]
    return None


def _absorb(
    state: ContinuationState,
    raw: Sequence[Any],
    *,
    index: int,
    stop_reason: str | None,
    text_length: int,
    item_model: type[BaseModel] | None,
    usage: LLMUsage | None = None,
) -> ContinuationPart:
    """Record one part: its primary items, and what it cost.

    The per-collection work is `_absorb_into`'s; this is the part record, so a
    caller that absorbed several collections for one response still ends up
    with one entry in the history.
    """
    accepted, duplicates, problems = _absorb_into(
        state, state.contract.primary, raw, index=index, item_model=item_model
    )
    part = ContinuationPart(
        index=index,
        stop_reason=stop_reason,
        accepted=tuple(accepted),
        duplicates=tuple(duplicates),
        rejected=tuple(problems),
        text_length=text_length,
        input_tokens=usage.input_tokens if usage else 0,
        output_tokens=usage.output_tokens if usage else 0,
    )
    state.parts.append(part)
    return part


def _extend_part(
    state: ContinuationState,
    part: ContinuationPart,
    accepted: Sequence[str],
    duplicates: Sequence[str],
    problems: Sequence[dict[str, Any]],
) -> ContinuationPart:
    """Fold another collection's outcome into the part already recorded.

    One response is one part however many collections it answered for, so the
    history stays one entry per provider call. Identities from every collection
    go in the same tuples: a suite's `test_id` is unique across `qa` and
    `developer`, and `rejected` carries the collection name per problem.
    """
    merged = ContinuationPart(
        index=part.index,
        stop_reason=part.stop_reason,
        accepted=(*part.accepted, *accepted),
        duplicates=(*part.duplicates, *duplicates),
        rejected=(*part.rejected, *problems),
        text_length=part.text_length,
        input_tokens=part.input_tokens,
        output_tokens=part.output_tokens,
    )
    state.parts[state.parts.index(part)] = merged
    return merged


def _canonical(value: Any) -> str:
    """A stable string for comparing two secondary entries by value.

    Sorted keys so two equal entries written in different key orders compare
    equal, and a `repr` fallback for anything JSON cannot take.
    """
    try:
        return json.dumps(value, sort_keys=True, separators=(",", ":"), default=repr)
    except (TypeError, ValueError):  # pragma: no cover - defensive
        return repr(value)


def _carry(state: ContinuationState, payload: Mapping[str, Any], *, index: int) -> None:
    """Record this part's non-collection fields, and flag any disagreement.

    The first part to supply a field owns it. A later part that gives a
    different value is a conflict rather than an update: the parts are answers
    to the same question, so two values for one field means one of them is
    wrong and the continuation cannot choose.
    """
    wanted = state.contract.carried_fields
    identified = {spec.name for spec in state.contract.specs}
    for name, value in payload.items():
        if name in identified:
            # An identified collection is absorbed by identity, never carried
            # or compared as a field.
            continue
        if name in state.contract.secondary_collections:
            # Unioned, not compared: two parts legitimately contribute
            # different entries, so a difference here is not a disagreement.
            #
            # **De-duplicated by value**, because a flow-level rule is a claim
            # about the whole document and a later part may restate one it has
            # already made. Appending blindly would put two entries with one
            # `rule_id` into the merged artifact, which `Flow._check_references`
            # rejects — failing the run over a repetition rather than over
            # anything that was actually wrong. Two *different* entries sharing
            # an id is a real disagreement and still fails there, which is
            # where it belongs.
            if isinstance(value, list):
                bucket = state.secondary.setdefault(name, [])
                seen = {_canonical(entry) for entry in bucket}
                for entry in value:
                    key = _canonical(entry)
                    if key in seen:
                        continue
                    seen.add(key)
                    bucket.append(entry)
            continue
        if wanted and name not in wanted:
            continue
        if name not in state.carried:
            state.carried[name] = value
            continue
        if state.carried[name] != value:
            state.conflicts.append(
                {
                    "kind": "divergent_field",
                    "field": name,
                    "part": index,
                    "detail": (
                        f"part {index} gave a different value for {name!r} than an "
                        "earlier part did, so the parts disagree about one answer"
                    ),
                }
            )


def continuation_part_model(
    schema: type[BaseModel], contract: ContinuationContract
) -> type[BaseModel]:
    """The model a *continuation* part is asked against: the collection alone.

    **Why the first part's schema cannot be reused.** Stage 1's response model
    carries `Field(min_length=len(requirements))` and an
    `_check_observed_minimums` validator, because a first answer really does
    have to cover every observed screen. A continuation part answers a
    different question — "which of these are still missing?" — and the honest
    answer may be two screens, or one, or none. Sending it against the whole
    model would make a correct continuation fail on arrival, and the only
    workarounds are worse: relax the real contract, or ask the model to resend
    everything so the bound is met.

    So a part is asked for the collection and nothing else, with no minimum on
    it. **Nothing is weakened**, because this model is never what judges the
    answer: `merge` rebuilds the original `schema` from the accumulated items,
    so the minimum, the validators and the cross-reference rules all apply to
    the total. A continuation that comes up short fails there, which is where
    an incomplete answer should fail.

    The item type comes from `schema`'s own annotation, so a part cannot be
    asked for a shape the real contract does not accept, and `extra="forbid"`
    matches `app.schemas.common.ContractModel` so an unexpected key is still an
    error rather than silently dropped.
    """
    fields: dict[str, Any] = {}
    names = (
        contract.collection,
        *(spec.name for spec in contract.also),
        *contract.secondary_collections,
    )
    for name in names:
        declared = schema.model_fields.get(name)
        if declared is None:
            continue
        # The field's own annotation, with a **fresh** `Field`. That is what
        # drops the bound: `min_length` lives in the `FieldInfo`'s metadata, not
        # in the annotation, so reusing the annotation keeps the element type
        # exactly as the real contract declares it — including a list of plain
        # strings, which an item-model lookup cannot describe — while leaving
        # the minimum behind.
        fields[name] = (declared.annotation, Field(default_factory=list))
    return create_model(
        f"Continued{schema.__name__}",
        __config__=ConfigDict(extra="forbid"),
        **fields,
    )


def merge(state: ContinuationState, schema: type[BaseModel]) -> BaseModel:
    """One instance of `schema` from every accepted part.

    **This is where the combined result meets the contract.** The merged
    payload goes through `schema.model_validate`, so every bound, every
    required field and every cross-reference rule the model carries is applied
    to the total rather than to any one part. A collection that is still short
    of a declared `min_length` fails here; so does a merged artifact whose
    references no longer resolve.

    Order is arrival order and nothing re-sorts it, because the stages that use
    this treat a collection's order as meaningful and a continuation has no
    basis for a different one.
    """
    payload: dict[str, Any] = {
        **state.carried,
        **{key: list(value) for key, value in state.secondary.items()},
        state.contract.collection: list(state.items),
        **{spec.name: list(state.bucket(spec)[0]) for spec in state.contract.also},
    }
    return schema.model_validate(payload)


def run_with_continuation(
    *,
    schema: type[BaseModel],
    contract: ContinuationContract,
    call: Callable[[type[BaseModel], int, ContinuationState], LLMResult[Any]],
    continuation_schema: Callable[[ContinuationState], type[BaseModel]] | None = None,
    state: ContinuationState | None = None,
    on_part: Callable[[ContinuationState], None] | None = None,
) -> ContinuationOutcome:
    """Call, and keep calling for the remainder, until one answer completes it.

    `call(schema, part_index, state)` makes one provider request and either
    returns an `LLMResult` or raises. It is a callback rather than a provider
    handle so this module needs no session, no budget and no audit log: the
    caller's own `_call_provider` does all of that, and every reservation,
    `llm_calls` row and telemetry line is written exactly where it always was.

    **The loop ends one of four ways**, and only the first is a success:

    * a call returns, its items are absorbed, and `merge` produces a valid
      instance of `schema` — the common path, reached on the first part for
      every answer that fits;
    * a part adds no new item, which is the progress bound. Raised as
      `IncompleteOutput` with everything accepted so far;
    * the parts disagree — `IncompleteOutput`, because a merge would have to
      pick a winner;
    * anything else the provider or the contract raises, which propagates
      untouched. A budget refusal, a rate limit, a blocked prompt and a schema
      rejection are not continuation problems and this adds no handling for
      them.

    **There is no part limit.** A cap on parts is a cap on output, which is the
    failure this exists to remove; what bounds the work is the run's configured
    budget, enforced inside `call`. The progress condition is what makes the
    loop total: every iteration either accepts a new item from a finite
    collection or ends it.

    `state` may be a restored checkpoint, in which case the first call is
    already a continuation. `on_part` is invoked after each part is absorbed,
    which is where a caller persists the envelope — before the next request, so
    an interruption costs at most the part in flight.
    """
    working = state if state is not None else ContinuationState(contract=contract)
    item_model = _item_model(schema, contract.collection)
    index = len(working.parts)
    # How much was already accepted when this call began. A resumed run has
    # parts behind it, so even its first answer has to be merged with them.
    resumed_from = working.accepted_count

    while True:
        active = schema
        if working.accepted_count:
            # Past the first part, the question is "what is missing?", so the
            # request carries the collection alone. `merge` still faces the
            # whole contract — see `continuation_part_model`.
            active = (
                continuation_schema(working)
                if continuation_schema is not None
                else continuation_part_model(schema, contract)
            )

        try:
            result = call(active, index, working)
        except LLMError as exc:
            if not _is_truncation(exc):
                raise
            # The scalars a truncated part did finish are kept too, so a
            # required field written before the cut is not asked for again and
            # the merged artifact can satisfy its own contract.
            _carry(working, extract_complete_members(exc.raw_output), index=index)
            part = _absorb(
                working,
                extract_complete_items(exc.raw_output, contract.collection),
                index=index,
                stop_reason=TRUNCATED_STOP_REASON,
                text_length=salvage_truncated_json(exc.raw_output).text_length,
                item_model=item_model,
                usage=_usage_from_details(exc.details),
            )
            # Every further identified collection the cut reached. A suite
            # truncated inside `developer` holds a complete `qa`, and asking
            # for that again would pay for it twice.
            for spec in contract.also:
                part = _extend_part(
                    working,
                    part,
                    *_absorb_into(
                        working,
                        spec,
                        extract_complete_items(exc.raw_output, spec.name),
                        index=index,
                        item_model=_item_model(schema, spec.name),
                    ),
                )
            if on_part is not None:
                on_part(working)
            if working.conflicts:
                raise _conflicted(working, exc) from exc
            if not part.progressed:
                # No collection gained an item, so another request would ask
                # the same question and get the same answer.
                raise _stalled(working, exc) from exc
            index += 1
            continue

        payload = result.parsed.model_dump(mode="json")
        _carry(working, payload, index=index)
        part = _absorb(
            working,
            payload.get(contract.collection) or [],
            index=index,
            stop_reason=result.stop_reason,
            text_length=len(json.dumps(payload)),
            item_model=item_model,
            usage=result.usage,
        )
        for spec in contract.also:
            part = _extend_part(
                working,
                part,
                *_absorb_into(
                    working,
                    spec,
                    payload.get(spec.name) or [],
                    index=index,
                    item_model=_item_model(schema, spec.name),
                ),
            )
        if on_part is not None:
            on_part(working)
        if working.conflicts:
            raise _conflicted(working, None)

        # **One part means nothing to combine**, and that is the path almost
        # every call takes. The provider already validated this instance
        # against `schema`, so re-deriving it from the accumulator would add no
        # check and would quietly make the common path behave differently from
        # the way it behaved before continuation existed — a round trip through
        # `model_dump` and `model_validate` is not the identity for every
        # model. So the provider's own result is returned untouched.
        if len(working.parts) == 1 and resumed_from == 0:
            return ContinuationOutcome(merged=result.parsed, result=result, state=working)

        # Several parts, so they are combined — and the combined artifact faces
        # the whole contract. A `ValidationError` here is the honest end of a
        # continuation whose parts do not add up, not something to paper over.
        merged = merge(working, schema)
        return ContinuationOutcome(
            merged=merged,
            result=_combined_result(result, merged, working),
            state=working,
        )


def _is_truncation(exc: LLMError) -> bool:
    """Whether `exc` is a ran-out-of-room failure with text worth keeping.

    Both halves are required. The stop reason says the output was cut off
    rather than declined, refused or malformed; `raw_output` is the partial
    text, which `app.llm.gemini` preserves and without which there is nothing
    to continue from. A truncation that carried no text is not continuable and
    propagates as the plain failure it is.
    """
    return exc.details.get("stop_reason") == TRUNCATED_STOP_REASON and bool(
        getattr(exc, "raw_output", None)
    )


def _usage_from_details(details: Mapping[str, Any]) -> LLMUsage:
    """A truncated part's token cost, from the failure `app.llm.gemini` raised.

    That provider puts `usage` on `details` precisely so a rejected-but-billed
    call records what it cost. Reading it here is what lets a continuation
    report the real total instead of only its final call — and a truncated part
    is the expensive one.
    """
    raw = details.get("usage")
    if not isinstance(raw, Mapping):
        return LLMUsage()

    def count(name: str) -> int:
        value = raw.get(name)
        return value if isinstance(value, int) and not isinstance(value, bool) else 0

    return LLMUsage(
        input_tokens=count("input_tokens"),
        output_tokens=count("output_tokens"),
        cache_read_input_tokens=count("cache_read_input_tokens"),
        cache_creation_input_tokens=count("cache_creation_input_tokens"),
    )


def _stalled(state: ContinuationState, exc: LLMError) -> IncompleteOutput:
    label = state.contract.item_label
    return IncompleteOutput(
        (
            f"the provider ran out of room and the continuation stopped making "
            f"progress: part {len(state.parts) - 1} added no new {label}, so "
            f"{state.accepted_count} of an unknown total were accepted"
        ),
        state=state,
        details={**exc.details, "continuation_outcome": "stalled"},
    )


def _conflicted(state: ContinuationState, exc: LLMError | None) -> IncompleteOutput:
    return IncompleteOutput(
        (
            f"the continuation's parts disagree, so they cannot be merged: "
            f"{state.conflicts[0]['detail']}"
        ),
        state=state,
        details={
            **(exc.details if exc is not None else {}),
            "continuation_outcome": "conflicted",
        },
    )


def _combined_result(
    final: LLMResult[Any], merged: BaseModel, state: ContinuationState
) -> LLMResult[Any]:
    """One `LLMResult` describing the whole continuation.

    `parsed` is the merged artifact, so a caller's existing `finalize` validates
    the total without knowing a continuation happened. Usage is **summed across
    parts** rather than taken from the last one: every part was generated and
    billed, and reporting only the final call's tokens would under-report the
    cost of exactly the runs that cost most. Latency likewise.

    `stop_reason` is the final call's, because that is the one that completed.
    The part history goes in `response_metadata`, which is where non-sensitive
    provider facts already live.
    """
    usage = LLMUsage(
        input_tokens=sum(part.input_tokens for part in state.parts),
        output_tokens=sum(part.output_tokens for part in state.parts),
        cache_read_input_tokens=final.usage.cache_read_input_tokens,
        cache_creation_input_tokens=final.usage.cache_creation_input_tokens,
    )
    return LLMResult(
        parsed=merged,
        provider=final.provider,
        model=final.model,
        usage=usage,
        latency_ms=final.latency_ms,
        stop_reason=final.stop_reason,
        response_metadata={
            **final.response_metadata,
            CONTINUATION_DETAIL_KEY: {
                "parts": len(state.parts),
                "accepted": state.accepted_count,
            },
        },
        request_metadata=final.request_metadata,
    )
