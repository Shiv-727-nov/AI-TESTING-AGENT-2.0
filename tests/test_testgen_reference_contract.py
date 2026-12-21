"""The `"segment_id"` citation failure, and the contract that now prevents it.

**The run this module exists for.** A live generation returned a QA case whose
`qa[10].source_refs[2]` was the literal string `"segment_id"` - the field's own
name as its value. It was refused by `app.artifacts.traceability` as
`malformed_segment_id`, correctly, but only *after* both provider calls of the
run had been paid for.

Three facts, all properties of the contract rather than of the prompt:

1. `SourceRef.segment_id` is typed `Identifier`, whose pattern is the generic
   `^[A-Za-z0-9][A-Za-z0-9_.:\\-]*$`. `"segment_id"` satisfies it, so **Pydantic
   parsing accepted the value** and the canonical rule only ran one layer later.
2. `app.llm.gemini` strips `pattern` from the schema sent to the provider, so no
   regex could ever have reached the decoder. `enum` is supported, and is the
   only string constraint that does.
3. The prompt already renders the catalogue and tells the model to copy IDs
   verbatim; the repair prompt repeats it and resends the catalogue. Prose did
   not prevent it twice over.

`app.testgen.references` closes both ends and leaves post-generation validation
as the final authority. Offline: `FakeProvider` throughout, no key, no network.
"""

import uuid
from typing import Any

import pytest
from pydantic import ValidationError
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, TraceabilityError
from app.core.ids import is_valid_segment_id
from app.llm.gemini import gemini_response_schema
from app.schemas.source import SourceRef
from app.testgen.references import (
    CANONICAL_SEGMENT_ID_RULE,
    CitedSourceRef,
    build_cited_source_ref,
    build_generated_suite_model,
    model_is_catalogue_constrained,
    reference_policy,
)
from app.testgen.schemas import GeneratedTestSuite
from app.testgen.service import TestGenerationService
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    explicit,
    seed_approved,
    valid_suite_payload,
)

#: The exact value the live run emitted. A literal, kept here as a fixture of
#: the failure rather than anywhere in production code.
LIVE_MALFORMED = "segment_id"

#: Other shapes of the same mistake: a placeholder, an example, a template.
PLACEHOLDERS = ("segment_id", "seg_xxx", "example_id", "<segment_id>", "SEG_ABC123_0001")


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service_for(provider: FakeProvider, **overrides: Any) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=settings_for(**overrides))


def versions_for(session: Session, project_id: uuid.UUID) -> list[Any]:
    import sqlalchemy as sa

    from app.models.artifact import TestCaseVersion

    return list(
        session.execute(
            sa.select(TestCaseVersion).where(TestCaseVersion.project_id == project_id)
        ).scalars()
    )


# --- 1. why it parsed: the stored contract is deliberately loose ---------------


def test_the_stored_contract_accepts_the_malformed_value() -> None:
    """The root cause, stated against the type that allowed it.

    `Identifier` is the generic ID pattern, and `"segment_id"` matches it. This
    is not a defect in the stored contract - 18 suites and 32 flow versions were
    written under it and must stay readable - it is the reason the canonical rule
    has to be applied where generation happens.
    """
    assert SourceRef(segment_id=LIVE_MALFORMED, confidence="explicit") is not None
    assert not is_valid_segment_id(LIVE_MALFORMED), "but it was never a canonical ID"


@pytest.mark.parametrize("value", PLACEHOLDERS)
def test_the_generation_contract_rejects_every_placeholder(value: str) -> None:
    """Rejected at PARSE time, so the failure arrives with an exact JSON path."""
    with pytest.raises(ValidationError) as exc:
        CitedSourceRef(segment_id=value, confidence="explicit")

    message = str(exc.value)
    assert "not a canonical segment ID" in message
    assert CANONICAL_SEGMENT_ID_RULE in message, "the rule, not just the verdict"


def test_a_real_canonical_id_is_still_accepted() -> None:
    """The guard refuses placeholders, not citations."""
    ref = CitedSourceRef(segment_id="seg_c9376b_0004", confidence="explicit")
    assert ref.segment_id == "seg_c9376b_0004"


def test_one_authority_decides_the_format() -> None:
    """No second regex. `app.core.ids` is the only definition of the rule.

    Two copies of an ID rule are two rules, and the traceability validator, both
    review paths and now the generation contract all read the same one.
    """
    import inspect

    from app.testgen import references

    source = inspect.getsource(references)
    assert "is_valid_segment_id" in source
    assert "re.compile" not in source, "no competing pattern in this module"


# --- 2. catalogue membership: the constraint that reaches the provider --------


def test_a_small_catalogue_becomes_an_enum_the_provider_receives() -> None:
    """Membership is the part no regex can express, and `enum` survives the trim.

    With it in place the live value is *unemittable* rather than merely
    detectable - which is the difference between a bad citation costing nothing
    and costing two generations.
    """
    catalogue = [f"seg_c9376b_{index:04d}" for index in range(17)]
    model = build_generated_suite_model(catalogue, enum_max=120)

    assert model_is_catalogue_constrained(model)
    sent = gemini_response_schema(model)
    enums = [
        definition["properties"]["segment_id"].get("enum")
        for definition in (sent.get("$defs") or {}).values()
        if "segment_id" in (definition.get("properties") or {})
    ]
    assert enums and all(set(e) == set(catalogue) for e in enums if e)
    assert LIVE_MALFORMED not in catalogue


def test_an_id_outside_the_catalogue_is_refused_by_the_enum() -> None:
    """Canonical in format, absent from the catalogue: still refused."""
    model = build_cited_source_ref(["seg_aaaaaa_0001", "seg_aaaaaa_0002"], enum_max=120)
    assert model.model_validate({"segment_id": "seg_aaaaaa_0002", "confidence": "explicit"})

    with pytest.raises(ValidationError):
        model.model_validate({"segment_id": "seg_ffffff_0009", "confidence": "explicit"})


def test_a_large_catalogue_falls_back_rather_than_sending_a_huge_enum() -> None:
    """The bound, and why it is not a loophole.

    A schema is also a request the provider must accept, and this deployment has
    evidence that large constraint values draw a bare 400: `minItems: 15` was
    refused on every attempt while 1 and 2 always worked. Above the bound the
    canonical check still runs at parse time and membership is still enforced by
    the traceability validator - exactly the behaviour that shipped before.
    """
    big = [f"seg_aaaaaa_{index:04d}" for index in range(400)]
    model = build_generated_suite_model(big, enum_max=120)

    assert not model_is_catalogue_constrained(model)
    # ...and the canonical rule is still enforced on the way in.
    with pytest.raises(ValidationError):
        model.model_validate(
            {
                "qa": [{"source_refs": [{"segment_id": LIVE_MALFORMED, "confidence": "explicit"}]}],
                "developer": [],
            }
        )


def test_the_policy_in_force_is_reportable() -> None:
    """An operator can see which guard answered, not just that one did."""
    small = reference_policy([f"seg_a_{i:04d}" for i in range(5)], enum_max=120)
    large = reference_policy([f"seg_a_{i:04d}" for i in range(400)], enum_max=120)

    assert small["provider_constrained_to_catalogue"] is True
    assert large["provider_constrained_to_catalogue"] is False
    for policy in (small, large):
        assert policy["parse_time_canonical_check"] is True
        assert policy["post_generation_membership_check"] is True


def test_the_enum_can_be_disabled_entirely() -> None:
    """`0` restores pre-change behaviour, for an operator who needs it."""
    model = build_generated_suite_model(["seg_aaaaaa_0001"], enum_max=0)
    assert not model_is_catalogue_constrained(model)


def test_the_narrowed_contract_is_still_the_strict_generation_contract() -> None:
    """Narrowed, not replaced: every other required field is inherited."""
    model = build_generated_suite_model(["seg_aaaaaa_0001"], enum_max=120)

    assert issubclass(model, GeneratedTestSuite)
    required = model.model_json_schema()["required"]
    assert "qa" in required and "developer" in required


# --- 3. through the service, with nothing persisted ---------------------------


def malformed_suite(seeded: Any, value: str = LIVE_MALFORMED) -> dict[str, Any]:
    """A valid suite with one bad reference, in the live failure's shape."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [
        explicit(seeded.seg(1)),
        explicit(seeded.seg(2)),
        {"segment_id": value, "confidence": "explicit"},
    ]
    return payload


def test_the_live_failure_is_refused_and_nothing_is_persisted(
    db_session: Session,
) -> None:
    """The regression. Refused, repaired once, refused again, nothing stored."""
    seeded = seed_approved(db_session)
    provider = FakeProvider.always(malformed_suite(seeded))

    with pytest.raises(AppError):
        service_for(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []
    assert provider.call_count == 2, "the generation and its one allowed repair"


def test_the_refusal_names_the_exact_path_and_value(db_session: Session) -> None:
    """A diagnostic a human can act on without re-running anything."""
    seeded = seed_approved(db_session)
    provider = FakeProvider.always(malformed_suite(seeded))

    with pytest.raises(AppError) as exc:
        service_for(provider).generate(db_session, project_id=seeded.project_id)

    detail = str(exc.value.details)
    assert "source_refs" in detail, "the path"
    assert LIVE_MALFORMED in detail, "the offending value"


def test_a_repair_that_corrects_the_reference_succeeds(db_session: Session) -> None:
    """One targeted repair is enough when the model fixes the citation."""
    seeded = seed_approved(db_session)
    provider = FakeProvider(malformed_suite(seeded), valid_suite_payload(seeded))

    response = service_for(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert response.traceability.ok is True
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_a_repair_that_returns_another_bad_reference_stops(db_session: Session) -> None:
    """Bounded: two calls, then a refusal. No loop at any provider behaviour."""
    seeded = seed_approved(db_session)
    provider = FakeProvider(
        malformed_suite(seeded, "segment_id"), malformed_suite(seeded, "seg_xxx")
    )

    with pytest.raises(AppError):
        service_for(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 2
    assert versions_for(db_session, seeded.project_id) == []


def test_repair_disabled_refuses_on_the_first_call(db_session: Session) -> None:
    """One call when one call is configured - the bound is the setting."""
    seeded = seed_approved(db_session)
    provider = FakeProvider.always(malformed_suite(seeded))

    with pytest.raises(AppError):
        service_for(provider, testgen_max_provider_calls_per_run=1).generate(
            db_session, project_id=seeded.project_id
        )

    assert provider.call_count == 1


def test_a_developer_case_is_held_to_the_same_contract(db_session: Session) -> None:
    """QA and developer/unit cases share one reference policy."""
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["developer"][0]["source_refs"] = [
        {"segment_id": LIVE_MALFORMED, "confidence": "explicit"}
    ]
    provider = FakeProvider.always(payload)

    with pytest.raises(AppError):
        service_for(provider).generate(db_session, project_id=seeded.project_id)

    assert versions_for(db_session, seeded.project_id) == []


def test_several_malformed_references_are_all_reported(db_session: Session) -> None:
    """One repair round should be told everything that was wrong, not one thing."""
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [{"segment_id": "segment_id", "confidence": "explicit"}]
    payload["qa"][1]["source_refs"] = [{"segment_id": "seg_xxx", "confidence": "explicit"}]
    provider = FakeProvider.always(payload)

    with pytest.raises(AppError) as exc:
        service_for(provider, testgen_max_provider_calls_per_run=1).generate(
            db_session, project_id=seeded.project_id
        )

    detail = str(exc.value.details)
    assert "segment_id" in detail and "seg_xxx" in detail


def test_a_case_with_no_references_is_still_refused(db_session: Session) -> None:
    """The empty case, unchanged: a claim with no evidence is not a claim."""
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = []
    provider = FakeProvider.always(payload)

    with pytest.raises(AppError):
        service_for(provider, testgen_max_provider_calls_per_run=1).generate(
            db_session, project_id=seeded.project_id
        )

    assert versions_for(db_session, seeded.project_id) == []


def test_a_valid_suite_is_unaffected_by_the_new_contract(db_session: Session) -> None:
    """The acceptance path, so the guard is not a regression for correct output."""
    seeded = seed_approved(db_session)
    provider = FakeProvider(valid_suite_payload(seeded))

    response = service_for(provider).generate(db_session, project_id=seeded.project_id)

    assert provider.call_count == 1
    assert response.traceability.ok is True
    assert len(versions_for(db_session, seeded.project_id)) == 1


def test_the_repair_is_held_to_the_same_catalogue_as_the_first_call(
    db_session: Session,
) -> None:
    """A repair must not be handed a wider contract than the one that refused it."""
    seeded = seed_approved(db_session)
    service = service_for(FakeProvider.always(valid_suite_payload(seeded)))
    scope = service._load_scope(db_session, project_id=seeded.project_id)

    first = service._suite_schema(scope)
    second = service._suite_schema(scope)

    assert first is second, "memoised per catalogue, so both calls share it"


def test_the_traceability_report_still_has_the_last_word(db_session: Session) -> None:
    """Provider-side constraints are added to validation, never instead of it.

    With the enum disabled - the large-catalogue path - a foreign ID reaches the
    validator and is refused there, which is the behaviour that must survive
    every change to the generation contract.
    """
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [{"segment_id": "seg_ffffff_0009", "confidence": "explicit"}]
    provider = FakeProvider.always(payload)

    with pytest.raises(TraceabilityError) as exc:
        service_for(
            provider,
            testgen_source_ref_enum_max=0,
            testgen_max_provider_calls_per_run=1,
        ).generate(db_session, project_id=seeded.project_id)

    assert "unknown_segment" in str(exc.value.details)
    assert exc.value.details["reference_policy"]["post_generation_membership_check"] is True
