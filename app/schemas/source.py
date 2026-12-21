"""Source segments and the references that trace generated claims back to them."""

from typing import Annotated, Any, Self

from pydantic import Field, field_validator, model_validator
from pydantic.json_schema import SkipJsonSchema

from app.schemas.common import ContractModel, Identifier, NonEmptyStr
from app.schemas.enums import SourceConfidence, SourceType

# --- SourceRef: three separate things, deliberately not one string ------------
#
# A reference carries which evidence, how the claim relates to it, and which
# stages touched it. They answer different questions and a reviewer needs all
# three, so they are separate fields:
#
#   which evidence  - `segment_id`, the canonical id of a row in
#                     `source_segments`, and the only field ever required.
#   claim provenance - `confidence` and `inference_reason`: whether the segment
#                     *states* the claim or the claim was *derived* from it.
#   stage provenance - `asserted_by`: which pipeline stages asserted or carried
#                     this reference, oldest first and append-only.
#
# Conflating the last two is how a directly observed claim comes to look like an
# inference because of where it was last touched. A claim that passed through
# synthesis is still directly observed.
#
# `start_char`/`end_char` are an optional precise location *within* the
# segment's stored text. Absent is the normal case and means "this segment
# supports the claim" without pinpointing where - weaker, but honest.
#
# **The three server-derived fields are `SkipJsonSchema`.** They are kept out of
# every generated JSON schema, so no provider is ever shown them and no model
# can invent an offset or claim a stage. That makes "never taken from a model" a
# structural property rather than a convention, and it keeps the provider-facing
# request the size it was - which `tests/test_flow_staged.py` and
# `tests/test_provider_schema.py` both bound. Note that the class docstring is
# itself sent as the schema `description`, which is why the reasoning lives in
# this comment rather than in it.
#
# Spans are derived by `app.evidence.spans.locate_quotation`, which matches a
# candidate quotation against the stored text and refuses anything it cannot
# place uniquely.


class SourceRef(ContractModel):
    """Points a generated claim at the source segment that supports it."""

    segment_id: Identifier
    confidence: SourceConfidence = Field(
        description="'explicit' if the segment states the claim directly; "
        "'inferred' if the claim is derived from it."
    )
    inference_reason: NonEmptyStr | None = Field(
        default=None,
        description="Why the claim follows from the segment. Only allowed when "
        "confidence is 'inferred'.",
    )
    start_char: SkipJsonSchema[int | None] = Field(
        default=None,
        ge=0,
        description=(
            "Zero-based inclusive start of the supporting excerpt, in characters "
            "of the segment's stored `text`. Server-derived and verified; never "
            "taken from a model."
        ),
    )
    end_char: SkipJsonSchema[int | None] = Field(
        default=None,
        ge=0,
        description=(
            "Exclusive end of the supporting excerpt, in characters of the segment's stored `text`."
        ),
    )
    supporting_quote: SkipJsonSchema[str | None] = Field(
        default=None,
        description=(
            "A candidate exact quotation from this segment, offered by an "
            "extraction stage so the server can derive a span from it. "
            "Transient: it is localised against the stored text and then "
            "cleared, because the durable product is the verified span and the "
            "canonical text is already the source of truth. Hidden here and "
            "re-declared visibly only on the transcript and document extraction "
            "contracts, so no other provider schema gains a field."
        ),
    )
    asserted_by: SkipJsonSchema[list[NonEmptyStr]] = Field(
        default_factory=list,
        description=(
            "Processing stages that asserted or carried this reference, oldest "
            "first. Append-only, so a merge or a repair adds to the history "
            "rather than overwriting who originally made the claim."
        ),
    )

    @model_validator(mode="after")
    def _reason_only_when_inferred(self) -> Self:
        if self.confidence is SourceConfidence.EXPLICIT and self.inference_reason is not None:
            raise ValueError("inference_reason is only allowed when confidence is 'inferred'")
        return self

    @model_validator(mode="after")
    def _span_is_whole_or_absent(self) -> Self:
        """Both offsets or neither, and a non-empty half-open interval.

        Checked here because a half-specified span is meaningless and a reversed
        or empty one cannot highlight anything. Whether the span fits the
        segment's text is a different question, answered by
        `app.evidence.spans.validate_span` — this model does not have the text.
        """
        start, end = self.start_char, self.end_char
        if (start is None) != (end is None):
            raise ValueError("start_char and end_char must be given together or not at all")
        if start is not None and end is not None and end <= start:
            raise ValueError(
                f"end_char {end} must be greater than start_char {start}; the span "
                "is half-open and must select at least one character"
            )
        return self

    @property
    def has_span(self) -> bool:
        return self.start_char is not None and self.end_char is not None

    def excerpt_from(self, text: str) -> str | None:
        """The span's text, or `None` when there is no span.

        Raises nothing for an out-of-range span: it returns what Python slicing
        returns, so a caller that has not validated the span cannot mistake a
        truncated result for a verified one. Validate first.
        """
        if not self.has_span:
            return None
        return text[self.start_char : self.end_char]


SourceRefs = Annotated[
    list[SourceRef],
    Field(default_factory=list, description="Source segments this item is derived from."),
]


class SourceSegment(ContractModel):
    """An addressable slice of an input document, as shown to the LLM."""

    segment_id: Identifier
    # Kept verbatim (not stripped): it is quoted source material.
    text: str = Field(min_length=1)
    source_type: SourceType
    ordinal: int = Field(ge=0, description="Position of the segment within its document.")
    page: int | None = Field(default=None, ge=1)
    start_time: float | None = Field(default=None, ge=0, description="Seconds, for media.")
    end_time: float | None = Field(default=None, ge=0, description="Seconds, for media.")
    metadata: dict[str, Any] = Field(default_factory=dict)

    @field_validator("text")
    @classmethod
    def _text_not_blank(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("text must not be blank")
        return value

    @model_validator(mode="after")
    def _end_not_before_start(self) -> Self:
        if (
            self.start_time is not None
            and self.end_time is not None
            and self.end_time < self.start_time
        ):
            raise ValueError("end_time must be greater than or equal to start_time")
        return self
