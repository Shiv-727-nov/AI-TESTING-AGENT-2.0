"""The source references a generated suite is *allowed to contain*.

**The failure this exists for.** A live run returned a QA case citing the literal
string `"segment_id"` — the field's own name as its value — at
`qa[10].source_refs[2]`. It survived Pydantic parsing, reached
`app.artifacts.traceability`, and was refused there as `malformed_segment_id`
after **both** provider calls of the run had been paid for.

Three facts explain it, and all three are properties of the contract rather than
of the prompt:

1. `SourceRef.segment_id` is typed `Identifier`, whose pattern is the generic
   `^[A-Za-z0-9][A-Za-z0-9_.:\\-]*$`. The string `"segment_id"` satisfies it, so
   **parsing accepted it**. The canonical `seg_<doc>_<ordinal>` rule lived only
   in `app.core.ids.is_valid_segment_id`, which runs after parsing.
2. `app.llm.gemini._SUPPORTED_SCHEMA_KEYS` deliberately **strips `pattern`** from
   the schema sent to the provider, so even a tightened regex would never have
   reached the decoder. `enum` *is* supported, and is the only constraint on a
   string value that does reach it.
3. The prompt renders the catalogue and tells the model to copy IDs verbatim, and
   the repair prompt repeats it. Prose did not prevent it, and prose is not where
   a decoder takes its constraints from.

So this module closes the gap at both ends, and keeps the existing
post-generation validation untouched as the final authority:

    CitedSourceRef          canonical `seg_<doc>_<ordinal>` enforced at PARSE time
    build_cited_source_ref  + an `enum` of the permitted catalogue, when it is
                            small enough to send, so the value is unemittable

**Why the enum is bounded.** It is the strongest guard available and the one
thing that makes a bad ID impossible rather than merely detected, but a schema is
also a request the provider has to accept. This repository has direct evidence
that constrained decoding rejects large constraint values with a bare
`400 INVALID_ARGUMENT`: `minItems: 15` was refused on every attempt while
`minItems: 1` and `2` always worked (see `app.llm.gemini._SUPPORTED_SCHEMA_KEYS`).
Nothing here establishes where an `enum` of strings stops being accepted, and a
catalogue may hold up to `testgen_max_segments` (400) entries. So the enum is
applied only up to `testgen_source_ref_enum_max` and the behaviour above it is
exactly today's: description plus post-generation validation. Raising that
setting is an evidence-backed decision for an operator, not a guess made here.

Pure: no database, no provider, no network.
"""

from collections.abc import Sequence
from typing import Annotated, Any

from pydantic import AfterValidator, BaseModel, Field, create_model

from app.core.ids import is_valid_segment_id
from app.schemas.source import SourceRef
from app.testgen.schemas import (
    GeneratedQATestCase,
    GeneratedTestSuite,
    GeneratedUnitTestCase,
)

__all__ = [
    "CANONICAL_SEGMENT_ID_RULE",
    "CitedSourceRef",
    "build_cited_source_ref",
    "build_generated_suite_model",
    "canonical_segment_id",
    "model_is_catalogue_constrained",
    "reference_policy",
]

#: Said in the field description and in a repair, so the model is told the rule
#: it is being held to rather than only that it broke one.
CANONICAL_SEGMENT_ID_RULE = "seg_<document>_<ordinal>, e.g. seg_1a2b3c_0007"


def canonical_segment_id(value: str) -> str:
    """Reject anything that is not a canonical segment ID.

    Delegates to `app.core.ids.is_valid_segment_id`, which is the single
    authority on the format and is already what `app.artifacts.traceability`
    and both review paths use. Deliberately not a second regex: two copies of
    an ID rule are two rules.

    This is what turns a bad reference into a *parse* failure at an exact JSON
    path - `qa[10].source_refs[2].segment_id` - which the provider marks
    repairable and the existing bounded repair already knows how to describe.
    Before it, the same value parsed cleanly and was caught one layer later,
    with the whole suite rejected rather than one field named.
    """
    if not is_valid_segment_id(value):
        raise ValueError(
            f"{value!r} is not a canonical segment ID ({CANONICAL_SEGMENT_ID_RULE}); "
            "cite an ID from the SOURCE SEGMENTS catalogue, copied verbatim"
        )
    return value


#: `Identifier`'s constraints, plus the canonical rule. Annotated rather than a
#: new `str` subclass so the JSON Schema the provider receives is unchanged in
#: shape - `pattern` is stripped there anyway, and what matters is that Pydantic
#: now refuses the value on the way in.
CanonicalSegmentId = Annotated[str, AfterValidator(canonical_segment_id)]


class CitedSourceRef(SourceRef):
    """A `SourceRef` whose `segment_id` must be canonical.

    Generation only. The stored `SourceRef` keeps `Identifier` so that every
    historical artifact stays readable: 32 flow versions and 18 suites were
    written under it, and tightening the persisted contract would make a stored
    reference unparseable rather than make a new one correct.
    """

    segment_id: CanonicalSegmentId = Field(
        description=(
            "The ID of a segment from the SOURCE SEGMENTS catalogue above, "
            f"copied verbatim. Canonical form is {CANONICAL_SEGMENT_ID_RULE}. "
            "Never a placeholder, never a field name, never an ID that is not "
            "listed."
        ),
    )


def build_cited_source_ref(allowed: Sequence[str], *, enum_max: int) -> type[SourceRef]:
    """A reference contract narrowed to `allowed`, where that can be sent.

    With a catalogue at or below `enum_max`, `segment_id` carries an `enum` of
    the permitted IDs into the schema the provider receives, so an ID outside the
    catalogue - a placeholder, an invented one, one belonging to another
    document - is **unemittable** rather than merely refused afterwards. That is
    catalogue *membership*, which no regex can express.

    Above `enum_max`, or with no catalogue at all, it falls back to
    `CitedSourceRef`: the canonical format is still enforced at parse time and
    membership is still enforced by `app.artifacts.traceability`, which is
    exactly today's behaviour. See the module docstring for why the bound exists.

    Duplicates are collapsed and order is preserved, so the same catalogue
    always produces the same schema.
    """
    unique = tuple(dict.fromkeys(allowed))
    if not unique or len(unique) > enum_max:
        return CitedSourceRef

    permitted = frozenset(unique)

    def in_catalogue(value: str) -> str:
        """Canonical, and listed. Reported with the value and the policy.

        Deliberately a validator rather than a `Literal` type. A `Literal`
        produces pydantic's own `literal_error`, whose `input` -- the offending
        value -- is dropped from the stored diagnostic on purpose, because for
        most fields it echoes model output. For a segment ID that is the one
        thing a reader needs, so the check is written here where the message can
        carry the value, the rule and the permitted set, and
        `app.llm.gemini._validation_problems` keeps dropping `input` everywhere.
        """
        canonical_segment_id(value)
        if value not in permitted:
            listed = ", ".join(sorted(permitted)[:8])
            more = "" if len(permitted) <= 8 else f", and {len(permitted) - 8} more"
            raise ValueError(
                f"{value!r} is not in this request's SOURCE SEGMENTS catalogue; "
                f"cite one of: {listed}{more}"
            )
        return value

    return create_model(
        "CataloguedSourceRef",
        __base__=CitedSourceRef,
        segment_id=(
            Annotated[str, AfterValidator(in_catalogue)],
            Field(
                description=(
                    "The ID of a segment from the SOURCE SEGMENTS catalogue "
                    "above. Only the listed IDs are permitted."
                ),
                # The constraint the *provider* receives. `enum` is one of the
                # few keywords `gemini_response_schema` keeps, and the only one
                # that can express membership - so this is what makes an ID
                # outside the catalogue unemittable rather than merely refused.
                json_schema_extra={"enum": list(unique)},
            ),
        ),
    )


def build_generated_suite_model(
    allowed: Sequence[str], *, enum_max: int
) -> type[GeneratedTestSuite]:
    """The suite contract to ask the provider for, bound to one catalogue.

    Built per run, like `app.flow.staged.build_scoped_navigation_model` is, and
    for the same reason: the legal values are a property of *this* request, so
    the only place they can be expressed is a schema made for it.

    Everything else `GeneratedTestSuite` requires is inherited untouched - both
    case lists non-empty, every blocking field in `required` - so this narrows
    the reference type and nothing else. A suite accepted here is still judged
    by `check_traceability`, the screen-coverage gate and the quality gate
    exactly as before.
    """
    ref = build_cited_source_ref(allowed, enum_max=enum_max)
    refs_field: Any = (
        list[ref],  # type: ignore[valid-type]
        Field(
            description=(
                "Every source segment this case rests on, from the SOURCE "
                "SEGMENTS catalogue above. At least one."
            ),
        ),
    )
    qa = create_model("CitedQATestCase", __base__=GeneratedQATestCase, source_refs=refs_field)
    developer = create_model(
        "CitedUnitTestCase", __base__=GeneratedUnitTestCase, source_refs=refs_field
    )
    return create_model(
        "CitedTestSuite",
        __base__=GeneratedTestSuite,
        qa=(list[qa], GeneratedTestSuite.model_fields["qa"]),  # type: ignore[valid-type]
        developer=(
            list[developer],  # type: ignore[valid-type]
            GeneratedTestSuite.model_fields["developer"],
        ),
    )


def build_additions_model(suite_model: type[GeneratedTestSuite]) -> type[BaseModel]:
    """`suite_model` with both case lists allowed to be empty.

    **The one rule a coverage pass cannot keep, and the reason it must not.**
    `GeneratedTestSuite` requires `qa` and `developer` to be non-empty, because
    a *whole* suite with no developer cases is the real failure that rule was
    added for. A coverage pass does not return a whole suite: it returns the
    cases that cover a handful of named segments, and those may all be QA
    cases, or all developer cases. Holding an addition to the whole-suite floor
    would reject a correct answer and leave the gap open - and asking the model
    for a token case on the other side to satisfy the shape would be inventing
    a test to satisfy a schema.

    Nothing else is relaxed. The element type is the same narrowed case model,
    so every field, every citation rule and the catalogue enum still apply, and
    the merged result is revalidated through the full `TestSuite` contract by
    `app.testgen.service.merge_additional_cases` before any gate sees it. The
    floor is still enforced where it means something: on the suite that is
    stored.
    """
    qa_field = suite_model.model_fields["qa"]
    developer_field = suite_model.model_fields["developer"]
    return create_model(
        "TestSuiteAdditions",
        __base__=suite_model,
        qa=(qa_field.annotation, Field(default_factory=list)),
        developer=(developer_field.annotation, Field(default_factory=list)),
    )


def reference_policy(allowed: Sequence[str], *, enum_max: int) -> dict[str, Any]:
    """What was enforced on references for this request, for the record.

    Reported on the run and in a refusal so the guard is visible rather than
    implicit: an operator can see whether the provider was *constrained* to the
    catalogue or only *checked* against it afterwards, which is the difference
    between a bad ID being impossible and being expensive.
    """
    unique = tuple(dict.fromkeys(allowed))
    constrained = bool(unique) and len(unique) <= enum_max
    return {
        "canonical_rule": CANONICAL_SEGMENT_ID_RULE,
        "catalogue_size": len(unique),
        "enum_max": enum_max,
        "provider_constrained_to_catalogue": constrained,
        "parse_time_canonical_check": True,
        "post_generation_membership_check": True,
    }


def model_is_catalogue_constrained(model: type[BaseModel]) -> bool:
    """Whether `model`'s references were narrowed to an explicit catalogue.

    Reads the built model rather than re-deriving the decision, so a test can
    assert the property that actually reached the provider.
    """
    schema = model.model_json_schema()
    for definition in (schema.get("$defs") or {}).values():
        segment = (definition.get("properties") or {}).get("segment_id")
        if isinstance(segment, dict) and segment.get("enum"):
            return True
    return False
