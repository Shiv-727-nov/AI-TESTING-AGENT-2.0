"""Structured flow contract (persisted as `flow_versions.artifact`).

A flow is a set of screens with their elements, actions and business rules,
connected by navigation edges. IDs are local to the flow; cross-references
are checked on validation so malformed LLM output fails loudly.
"""

from collections.abc import Iterator
from typing import Literal, Self

from pydantic import Field, StrictBool, model_validator

from app.schemas.common import ContractModel, Identifier, NonEmptyStr, duplicates
from app.schemas.source import SourceRef, SourceRefs


class Validation(ContractModel):
    description: NonEmptyStr = Field(description="e.g. 'Must be a valid email address'.")
    kind: NonEmptyStr | None = Field(
        default=None, description="Free-form category, e.g. required, format, length, range."
    )
    error_message: NonEmptyStr | None = None
    source_refs: SourceRefs


class Element(ContractModel):
    element_id: Identifier = Field(description="Unique within its screen.")
    label: NonEmptyStr
    element_type: NonEmptyStr = Field(
        description="Free-form, e.g. text_input, password_input, button, dropdown, link."
    )
    required: StrictBool | None = Field(default=None, description="null when the source is silent.")
    validations: list[Validation] = Field(default_factory=list)
    source_refs: SourceRefs


class Action(ContractModel):
    action_id: Identifier = Field(description="Unique within its screen.")
    description: NonEmptyStr
    element_id: Identifier | None = Field(
        default=None, description="Element on the same screen that triggers the action."
    )
    outcome: NonEmptyStr | None = None
    source_refs: SourceRefs


class Rule(ContractModel):
    rule_id: Identifier = Field(description="Unique across the whole flow.")
    description: NonEmptyStr
    source_refs: SourceRefs


class NavigationEdge(ContractModel):
    from_screen_id: Identifier
    to_screen_id: Identifier
    action_id: Identifier | None = Field(
        default=None, description="Action on the from-screen that triggers this navigation."
    )
    condition: NonEmptyStr | None = None
    source_refs: SourceRefs


class Screen(ContractModel):
    screen_id: Identifier
    name: NonEmptyStr
    description: NonEmptyStr | None = None
    elements: list[Element] = Field(default_factory=list)
    actions: list[Action] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list, description="Rules scoped to this screen.")
    source_refs: SourceRefs

    @model_validator(mode="after")
    def _check_internal_references(self) -> Self:
        problems: list[str] = []
        if dupes := duplicates(e.element_id for e in self.elements):
            problems.append(f"duplicate element_id(s): {dupes}")
        if dupes := duplicates(a.action_id for a in self.actions):
            problems.append(f"duplicate action_id(s): {dupes}")
        element_ids = {e.element_id for e in self.elements}
        for i, action in enumerate(self.actions):
            if action.element_id is not None and action.element_id not in element_ids:
                problems.append(
                    f"actions[{i}].element_id {action.element_id!r} does not match any "
                    f"element on screen {self.screen_id!r}"
                )
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def iter_source_refs(self) -> Iterator[SourceRef]:
        yield from self.source_refs
        for element in self.elements:
            yield from element.source_refs
            for validation in element.validations:
                yield from validation.source_refs
        for action in self.actions:
            yield from action.source_refs
        for rule in self.rules:
            yield from rule.source_refs


class Flow(ContractModel):
    schema_version: Literal[1] = 1
    name: NonEmptyStr
    description: NonEmptyStr | None = None
    entry_screen_id: Identifier | None = None
    screens: list[Screen] = Field(min_length=1)
    navigation: list[NavigationEdge] = Field(default_factory=list)
    rules: list[Rule] = Field(default_factory=list, description="Rules spanning the whole flow.")
    source_refs: SourceRefs

    @model_validator(mode="after")
    def _check_references(self) -> Self:
        problems: list[str] = []
        screens = {s.screen_id: s for s in self.screens}
        if dupes := duplicates(s.screen_id for s in self.screens):
            problems.append(f"duplicate screen_id(s): {dupes}")
        if self.entry_screen_id is not None and self.entry_screen_id not in screens:
            problems.append(
                f"entry_screen_id {self.entry_screen_id!r} does not match any screen_id"
            )
        for i, edge in enumerate(self.navigation):
            for field in ("from_screen_id", "to_screen_id"):
                screen_id = getattr(edge, field)
                if screen_id not in screens:
                    problems.append(
                        f"navigation[{i}].{field} {screen_id!r} does not match any screen_id"
                    )
            source = screens.get(edge.from_screen_id)
            if (
                edge.action_id is not None
                and source is not None
                and edge.action_id not in {a.action_id for a in source.actions}
            ):
                problems.append(
                    f"navigation[{i}].action_id {edge.action_id!r} does not match any action "
                    f"on screen {edge.from_screen_id!r}"
                )
        all_rule_ids = [r.rule_id for r in self.rules]
        all_rule_ids += [r.rule_id for s in self.screens for r in s.rules]
        if dupes := duplicates(all_rule_ids):
            problems.append(f"duplicate rule_id(s): {dupes}")
        if problems:
            raise ValueError("; ".join(problems))
        return self

    def iter_source_refs(self) -> Iterator[SourceRef]:
        yield from self.source_refs
        for rule in self.rules:
            yield from rule.source_refs
        for edge in self.navigation:
            yield from edge.source_refs
        for screen in self.screens:
            yield from screen.iter_source_refs()

    def referenced_segment_ids(self) -> set[str]:
        return {ref.segment_id for ref in self.iter_source_refs()}
