"""The environment contract must reach the real generation prompt.

Offline. The prompt is built by the real `build_test_suite_prompt` and the
contract by the real `extract_environment_contract`, so what these assert is
what a provider would be sent — but nothing is sent and no provider is built.

The point of the file is the one claim the previous round could not make: the
contract was extracted and never shown to the model, which left the original
cause of the CampusOne rejection untouched.
"""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from app.schemas.flow import Flow
from app.testgen.environment import extract_environment_contract
from app.testgen.prompt import (
    ENVIRONMENT_HEADING,
    PROMPT_VERSION,
    build_test_suite_prompt,
    render_environment,
)
from app.testgen.schemas import GeneratedTestSuite
from tests.factories import explicit
from tests.test_testgen_executability import (
    CONVENTION_SEG,
    ENTRY_SEG,
    ENVIRONMENT_SEG,
    LOCKOUT_SEG,
    SPEC,
)

SEG = LOCKOUT_SEG


@pytest.fixture
def segments() -> list[SimpleNamespace]:
    return [SimpleNamespace(segment_id=sid, text=text) for sid, text in SPEC]


def payloads(rows: list[SimpleNamespace]) -> list[Any]:
    """The pure `SourceSegment` contract the prompt layer takes."""
    from app.schemas.source import SourceSegment

    return [
        SourceSegment.model_validate(
            {
                "segment_id": row.segment_id,
                "source_type": "pdf",
                "ordinal": index + 1,
                "text": row.text,
            }
        )
        for index, row in enumerate(rows)
    ]


@pytest.fixture
def flow() -> Flow:
    return Flow.model_validate(
        {
            "name": "CampusOne",
            "screens": [
                {
                    "screen_id": "sign-in",
                    "name": "Sign in",
                    "actions": [
                        {
                            "action_id": "submit-sign-in",
                            "description": "Submit credentials",
                            "source_refs": [explicit(SEG)],
                        }
                    ],
                    "source_refs": [explicit(SEG)],
                }
            ],
            "source_refs": [explicit(SEG)],
        }
    )


def context() -> Any:
    from app.testgen.prompt import PromptContext

    return PromptContext(project_name="CampusOne UAT", project_description=None)


def built(flow: Flow, segments: list[SimpleNamespace], **kwargs: Any) -> Any:
    return build_test_suite_prompt(context(), flow, payloads(segments), **kwargs)


# --- the contract reaches the prompt ---------------------------------------------


def test_the_environment_section_is_in_the_user_prompt(
    flow: Flow, segments: list[SimpleNamespace]
) -> None:
    """The claim the previous round could not make."""
    contract = extract_environment_contract(segments)

    prompt = built(flow, segments, environment=contract)

    assert ENVIRONMENT_HEADING in prompt.user
    assert "UAT environment has pre-seeded fictional users" in prompt.user
    assert "After five consecutive failed sign-in attempts" in prompt.user
    assert "STU-20481" in prompt.user


def test_every_rendered_fact_carries_its_segment_id(
    flow: Flow, segments: list[SimpleNamespace]
) -> None:
    """Provenance survives into the prompt, so a case can cite what it used."""
    contract = extract_environment_contract(segments)

    prompt = built(flow, segments, environment=contract)
    section = prompt.user.split(ENVIRONMENT_HEADING, 1)[1]

    licensing = (
        *contract.provisioned,
        *contract.simulations,
        *contract.thresholds,
        *contract.conventions,
    )
    assert licensing, "the fixture should license something"
    for fact in licensing:
        assert f"[{fact.segment_id}]" in section


def test_a_business_rule_is_recorded_but_not_offered_as_a_mechanism(
    segments: list[SimpleNamespace],
) -> None:
    """The misclassification that prompted this: a calculation is not setup.

    `seg_1b36be_0077` states how an attendance percentage is computed. It is
    already in the evidence catalogue, and an earlier classifier offered it
    under "states a case can produce by acting" — which told the model it could
    drive a calculation. It is kept as `business_rule` for audit and rendered
    nowhere.
    """
    contract = extract_environment_contract(segments)

    assert any(f.kind == "business_rule" for f in contract.business_rules)
    rendered = render_environment(contract)
    for fact in contract.business_rules:
        assert fact.quote not in rendered


def test_the_quoted_segments_are_recorded_on_the_prompt(
    flow: Flow, segments: list[SimpleNamespace]
) -> None:
    """So an audit log distinguishes a run that carried the section."""
    contract = extract_environment_contract(segments)

    prompt = built(flow, segments, environment=contract)

    assert LOCKOUT_SEG in prompt.environment_segment_ids
    assert ENVIRONMENT_SEG in prompt.environment_segment_ids
    assert ENTRY_SEG in prompt.environment_segment_ids
    assert CONVENTION_SEG in prompt.environment_segment_ids
    assert list(prompt.environment_segment_ids) == sorted(prompt.environment_segment_ids)


def test_the_section_is_absent_without_a_contract(
    flow: Flow, segments: list[SimpleNamespace]
) -> None:
    """No heading rather than an empty one: an empty section would read as
    "nothing is available", which is a different and stronger claim than
    "nobody asked"."""
    prompt = built(flow, segments)

    assert ENVIRONMENT_HEADING not in prompt.user
    assert prompt.environment_segment_ids == ()


def test_an_empty_contract_renders_nothing(flow: Flow, segments: list[SimpleNamespace]) -> None:
    empty = extract_environment_contract([])

    prompt = built(flow, segments, environment=empty)

    assert ENVIRONMENT_HEADING not in prompt.user
    assert prompt.environment_segment_ids == ()


# --- what the section tells the model ---------------------------------------------


def test_the_section_states_that_it_is_a_closed_list(
    segments: list[SimpleNamespace],
) -> None:
    """The safety property. A section read as a licence to assume capabilities
    would be worse than no section at all."""
    rendered = render_environment(extract_environment_contract(segments))

    assert "closed list" in rendered
    assert "not known to exist" in rendered
    assert "Do not invent" in rendered


def test_the_section_names_credentials_as_not_established(
    segments: list[SimpleNamespace],
) -> None:
    """No CampusOne segment gives a password, and a seeded account is not one.

    This is the fact a "enter correct password and sign in" step needs, and
    leaving it unsaid is what let that step be written with nothing to type.

    Worded as "these segments" rather than "the source", deliberately: the
    contract is read from the citable catalogue, and a document may state a
    mechanism in a section the approved flow never cited. See
    `test_the_absence_notice_is_scoped_to_the_request`.
    """
    rendered = render_environment(extract_environment_contract(segments))

    assert "NOT ESTABLISHED BY THE SEGMENTS IN THIS REQUEST" in rendered
    assert "No password or credential value appears in these segments" in rendered


def test_the_section_names_a_missing_simulation_mechanism(
    segments: list[SimpleNamespace],
) -> None:
    """The upload-failure gap, stated rather than left to be assumed."""
    contract = extract_environment_contract(segments)
    assert contract.simulations == (), "the spec documents no simulation"

    rendered = render_environment(contract)

    assert "Nothing under: SIMULATION MECHANISMS" in rendered


def test_a_documented_simulation_is_offered_and_not_listed_as_missing() -> None:
    """The positive case, so the section is not merely always pessimistic."""
    rows = [
        SimpleNamespace(
            segment_id="seg_aa11bb_0007",
            text=(
                "The UAT environment provides a simulated payment gateway whose "
                "status can be forced to Success or Declined."
            ),
        )
    ]
    contract = extract_environment_contract(rows)
    assert contract.simulations, "a documented simulation should be found"

    rendered = render_environment(contract)

    assert "SIMULATION MECHANISMS THE SOURCE DOCUMENTS" in rendered
    assert "Nothing under: SIMULATION MECHANISMS" not in rendered


def test_the_groups_say_what_each_one_licenses(
    segments: list[SimpleNamespace],
) -> None:
    """Four kinds, four different permissions. A flat list would lose that."""
    rendered = render_environment(extract_environment_contract(segments))

    assert "ALREADY PROVIDED BY THE TEST ENVIRONMENT" in rendered
    assert "STATES A CASE CAN PRODUCE BY ACTING" in rendered
    assert "IDENTIFIER AND TEST-DATA CONVENTIONS" in rendered
    # The threshold group is the preferred route and says so.
    assert "No fixture needed" in rendered


def test_rule_21_points_at_the_section(flow: Flow, segments: list[SimpleNamespace]) -> None:
    """The system prompt is what makes the model look for it.

    Rule 21 has demanded a mechanism since version 6; this is the sentence that
    finally says where to find one.
    """
    prompt = built(flow, segments, environment=extract_environment_contract(segments))

    assert "A TEST ENVIRONMENT section, where given" in prompt.system
    assert "closed list" in prompt.system


def test_the_rule_is_present_even_without_a_contract(
    flow: Flow, segments: list[SimpleNamespace]
) -> None:
    """Which is why `PROMPT_VERSION` moved, and why it moved for every run.

    A model told the rule with no section present knows to state the mechanism
    as unknown rather than inventing one.
    """
    prompt = built(flow, segments)

    assert "A TEST ENVIRONMENT section, where given" in prompt.system
    assert PROMPT_VERSION == 24


# --- the contract does not disturb anything else ----------------------------------


def test_the_catalogue_and_screen_records_are_unchanged(
    flow: Flow, segments: list[SimpleNamespace]
) -> None:
    """The section is context; it is not evidence and not a screen."""
    without = built(flow, segments)
    with_env = built(flow, segments, environment=extract_environment_contract(segments))

    assert with_env.segment_ids == without.segment_ids
    assert with_env.segment_count == without.segment_count
    assert with_env.screen_ids == without.screen_ids
    assert with_env.directive_ids == without.directive_ids
    assert with_env.limits == without.limits


def test_the_section_only_adds_to_the_prompt(flow: Flow, segments: list[SimpleNamespace]) -> None:
    """Everything the prompt said before, it still says."""
    without = built(flow, segments)
    with_env = built(flow, segments, environment=extract_environment_contract(segments))

    assert without.system == with_env.system, "the rule is in both"
    # The user prompt gains a section and loses nothing.
    for block in ("APPLICATION CONTEXT", "APPROVED FLOW", "SOURCE SEGMENTS", "TASK"):
        assert block in without.user and block in with_env.user
    assert len(with_env.user) > len(without.user)


def test_the_generated_suite_contract_is_untouched(flow: Flow) -> None:
    """No schema change: the section is prose, not a new field.

    A loosened or widened output contract would be the easy way to make these
    problems disappear, and is exactly what must not happen.
    """
    schema = GeneratedTestSuite.model_json_schema()

    assert "environment" not in json.dumps(schema)


def test_only_citable_segments_can_appear(segments: list[SimpleNamespace]) -> None:
    """A fact quoting a segment the catalogue lacks would invite a bad citation.

    The service reads the contract from `segments + directives`, which is
    exactly `citable_segment_ids`. This pins the property the renderer relies
    on: every fact's segment is one of the rows it was extracted from.
    """
    contract = extract_environment_contract(segments)
    available = {row.segment_id for row in segments}

    assert {fact.segment_id for fact in contract.facts} <= available


def test_the_absence_notice_is_scoped_to_the_request(
    segments: list[SimpleNamespace],
) -> None:
    """It must not claim the *source* establishes nothing.

    The contract is read from the citable catalogue — evidence plus directives —
    because the prompt tells the model to cite what it uses and the
    traceability gate refuses an id the catalogue lacks. CampusOne's own
    sections 2.1 and 14.2 state that the UAT environment is pre-seeded, and
    neither is cited by the approved flow, so neither reaches the catalogue.
    Saying "the source establishes nothing" would be false.
    """
    rendered = render_environment(extract_environment_contract(segments))

    assert "NOT ESTABLISHED BY THE SEGMENTS IN THIS REQUEST" in rendered
    assert "even if the wider document mentions it" in rendered
    assert "NOT ESTABLISHED BY THE SOURCE -" not in rendered
