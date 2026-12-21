"""The source-evidence contract a *generated* flow must answer, not merely pass.

**The failure this exists for.** A 119-segment CivicDesk UAT specification was
reconstructed in three batches. Batch 0 came back with 18 claims, 17 of them
carrying `source_refs`, and one element — `screens[1].elements[1]` — carrying
none. The traceability gate refused the whole batch, the bounded repair was
spent naming that exact path, and the repair returned an element with no
`source_refs` again. Both calls were billed and nothing was persisted.

**Why the repair could not have worked.** `SourceRefs` is declared once, in
`app.schemas.source`, as::

    SourceRefs = Annotated[list[SourceRef], Field(default_factory=list, ...)]

A field with a default never enters a JSON Schema's `required` array, and
`app.llm.gemini.gemini_response_schema` strips `minItems` while keeping
`required`. So the schema actually sent to the provider said:

    Element          required = ['element_id', 'label', 'element_type']
    Action           required = ['action_id', 'description']
    Rule             required = ['rule_id', 'description']
    DeclaredScreen   required = ['screen_id', 'name', 'elements', 'actions']
    Validation       required = ['description']
    NavigationEdge   required = ['from_screen_id', 'to_screen_id']

`source_refs` appears in **none** of them. The decoder was never obliged to
emit evidence for any claim; it produced it 17 times out of 18 by following the
prose, and the eighteenth was free. The repair prompt asked in words, and prose
does not constrain a decoder that has been told a field is optional.

This is the **eighth** occurrence of one mechanism in this repository. The
previous seven are recorded in `app.testgen.schemas` (`developer`,
`source_refs`, `objective`/`assertions`, `risk`, `behavior_support`/
`test_level`/`application_area`), `app.flow.document.DeclaredScreen`
(`elements`/`actions`) and `app.testgen.references` (the value of a
`segment_id`). The rule it keeps proving: **when a schema-constrained response
omits something the prompt asked for, `required` is the lever.**

**What this module does.** It rebuilds the claim models with `source_refs`
re-declared carrying no default and `min_length=1`, which closes both halves of
the hole at the two layers that can still be reached:

* `required` reaches the **decoder** — the key cannot be omitted;
* `min_length` reaches **Pydantic** — an empty list is refused when the
  response is parsed, at the exact path `screens[1].elements[1].source_refs`,
  which is a repairable failure the existing bounded repair already knows how to
  describe. `minItems` is stripped on the way to the provider, so this half is
  parse-time only, deliberately and by necessity.

The required set is not hand-picked. It is exactly the claim kinds that
`app.flow.traceability.walk_claims` marks `requires_refs=True` — screen,
element, validation, action, rule, navigation edge — and deliberately **not**
the flow root, which that walker exempts. `tests/test_flow_source_refs.py`
asserts the two agree, so a new claim kind that the gate blocks on cannot be
added without the schema following it.

**What it does not do.**

* It invents nothing. A required array is an obligation to *cite*, never a
  licence to fabricate: a model with no evidence for a control must omit the
  control, which the existing `thin_screens` reporting already surfaces
  honestly.
* It does not touch the **stored** contract. `Screen`, `Element`, `Action`,
  `Rule`, `NavigationEdge` and `Validation` keep `SourceRefs` exactly as they
  are, so every historical artifact stays readable and human edits — which may
  legitimately carry unsourced items — keep validating. This is the same split
  `DeclaredScreen` and `GeneratedTestSuite` already use.
* It does not re-implement any ID rule. Canonical form and catalogue membership
  stay where they are, in `app.core.ids` and `app.artifacts.traceability`, and
  remain the final authority on a reference's *value*. This module is only
  about a reference's *presence*.
* It is **opt-in**. Nothing here changes a schema until a caller asks for it,
  so the transcript and Playwright walkthrough pipelines keep byte-identical
  requests unless they are separately and deliberately migrated.

Pure: no database, no provider, no network, no settings.
"""

from typing import Any

from pydantic import BaseModel, Field, create_model

from app.schemas.flow import (
    Action,
    Element,
    NavigationEdge,
    Rule,
    Screen,
    Validation,
)
from app.schemas.source import SourceRef

__all__ = [
    "REQUIRED_REFS_DESCRIPTION",
    "SourcedAction",
    "SourcedElement",
    "SourcedNavigationEdge",
    "SourcedRule",
    "SourcedScreen",
    "SourcedValidation",
    "required_source_refs",
    "source_refs_are_required",
]

#: Said to the model, once, in the one place it is enforced. Phrased as an
#: obligation to cite rather than an obligation to fill: the honest answer to
#: "no segment supports this" is to leave the claim out, not to attach a
#: reference that does not support it.
REQUIRED_REFS_DESCRIPTION = (
    "REQUIRED. The segment IDs from the SOURCE SEGMENTS catalogue above that "
    "state this, copied verbatim, with at least one entry. If no segment "
    "states it, leave this whole item out rather than citing a segment that "
    "does not support it - an omitted control is a fact about the document, "
    "an unsupported one is an invention."
)


def required_source_refs(description: str = REQUIRED_REFS_DESCRIPTION) -> Any:
    """A `source_refs` field the provider must emit and may not leave empty.

    Two constraints, reaching two different layers, because neither alone is
    enough:

    * **no default** -> the field enters the JSON Schema `required` array, which
      `gemini_response_schema` keeps, so the decoder cannot omit the key. This
      is the half the CivicDesk failure needed.
    * **`min_length=1`** -> Pydantic refuses `[]` when the response is parsed.
      `minItems` is stripped on the way to the provider, so this half never
      reaches the decoder; its value is that it turns an empty list into a
      *parse* failure at an exact path, before an artifact exists, rather than a
      whole-flow traceability refusal one layer later.
    """
    return (
        list[SourceRef],
        Field(min_length=1, description=description),
    )


def _sourced(name: str, base: type[BaseModel], **overrides: Any) -> type[BaseModel]:
    """`base` with `source_refs` required, plus any nested replacements.

    Built with `create_model` rather than written out six times so that adding a
    claim kind is one line, and so the required-refs field is defined once.
    """
    return create_model(  # type: ignore[call-overload, no-any-return]
        name, __base__=base, source_refs=required_source_refs(), **overrides
    )


#: A validation owes evidence: `walk_claims` yields it with `requires_refs`
#: left at its default. Rebuilt first because `SourcedElement` nests it.
SourcedValidation = _sourced("SourcedValidation", Validation)

SourcedElement = _sourced(
    "SourcedElement",
    Element,
    validations=(
        list[SourcedValidation],  # type: ignore[valid-type]
        Element.model_fields["validations"],
    ),
)

SourcedAction = _sourced("SourcedAction", Action)
SourcedRule = _sourced("SourcedRule", Rule)
SourcedNavigationEdge = _sourced("SourcedNavigationEdge", NavigationEdge)

#: The screen contract with evidence required on the screen *and* on everything
#: it contains. `elements` and `actions` are also re-declared without defaults
#: here, for the reason `app.flow.document.DeclaredScreen` documents at length —
#: that fix is kept rather than inherited, because this class is used where
#: `DeclaredScreen` is not and the two obligations are independent.
SourcedScreen = _sourced(
    "SourcedScreen",
    Screen,
    elements=(
        list[SourcedElement],  # type: ignore[valid-type]
        Field(description=Screen.model_fields["elements"].description or ""),
    ),
    actions=(
        list[SourcedAction],  # type: ignore[valid-type]
        Field(description=Screen.model_fields["actions"].description or ""),
    ),
    rules=(
        list[SourcedRule],  # type: ignore[valid-type]
        Screen.model_fields["rules"],
    ),
)


def source_refs_are_required(model: type[BaseModel]) -> dict[str, bool]:
    """Per nested definition, whether `source_refs` is in `required`.

    Reads the generated JSON Schema rather than the Python classes, so a test
    asserts the property that **actually reaches the provider** — which is the
    distinction the CivicDesk failure turned on. A definition that has no
    `source_refs` property at all is omitted rather than reported `False`.
    """
    schema = model.model_json_schema()
    answer: dict[str, bool] = {}
    for name, definition in (schema.get("$defs") or {}).items():
        properties = definition.get("properties") or {}
        if "source_refs" in properties:
            answer[name] = "source_refs" in (definition.get("required") or [])
    properties = schema.get("properties") or {}
    if "source_refs" in properties:
        answer[schema.get("title") or model.__name__] = "source_refs" in (
            schema.get("required") or []
        )
    return answer
