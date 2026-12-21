"""The test-generation catalogue: evidence, directives, and everything left out.

**The gap these tests pin.** A test generation's catalogue has always been the
approved flow's own citations. The audited mini-PDF showed what that misses: of
its 31 segments the flow cited 17, and six of the uncited ones were neither
requirements nor noise — they were the document's own QA and developer coverage
targets, its quality requirements, its in/out-of-scope boundaries and its
statement that certain behaviours have no requirement at all. The flow had
nowhere to put them (none of them can be a screen, an element or an action, and
citing them would have been fabrication), so test generation could not see them.

`TESTGEN_INCLUDE_TEST_RELEVANT_SEGMENTS` admits exactly that classified subset,
and the risk it carries is one sentence long: a segment saying "no requirement
exists for faculty review" *names* a behaviour, and a model reading it as
evidence could write a test for faculty review. So the tests below are weighted
toward the direction of the policy rather than its mechanics — what a directive
licenses, and what it must never license.

**The fixture mirrors the real six.** Nine extra uncited segments are seeded:
six whose text carries the same signals as the real ones (two negative-scope,
four test-constraint) and three that must stay out (a running header, an
acceptance criterion, a document-interpretation note). The classifier is
`app.flow.source_coverage`, which reads generic document structure only — so
the first test here asserts the classification itself, because every other test
in the file rests on it.

**No provider is called anywhere in this file.** `FakeProvider` only.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import LLMError, TestSuiteValidationError, TraceabilityError
from app.flow.source_coverage import SegmentRole, audit_source_coverage
from app.models import Document, SourceSegment
from app.models.artifact import FlowVersion
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import SourceType
from app.schemas.testing import TestSuite
from app.testgen.prompt import DIRECTIVES_HEADING, PromptContext, build_test_suite_prompt
from app.testgen.references import model_is_catalogue_constrained
from app.testgen.service import TestGenerationService
from app.testgen.source_scope import decide_source_scope
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    FOREIGN_SEGMENT_ID,
    MALFORMED_SEGMENT_ID,
    Seeded,
    explicit,
    seed_approved,
    valid_suite_payload,
)

pytestmark = pytest.mark.usefixtures("db_session")

# --- the fixture: nine uncited segments, six of them directives --------------
#
# Worded to carry the same generic signals the real document did, not copied
# from it: the policy must work on any specification, so a fixture that reused
# the real sentences would prove only that this document works.

#: The six that must be admitted, keyed by the role the classifier should give
#: them. These stand for seg_c9376b_0003, _0022, _0023, _0024, _0025 and _0028.
DIRECTIVE_TEXTS: dict[str, SegmentRole] = {
    "In scope: sign in, view the dashboard, submit a request, show a success or "
    "validation message. Out of scope: real authentication, email notifications "
    "and reporting.": SegmentRole.NEGATIVE_SCOPE,
    "The goal is a controlled end-to-end pipeline smoke test, not exhaustive "
    "product coverage.": SegmentRole.TEST_CONSTRAINT,
    "QA / system tests: cover the happy path, missing required sign-in fields, "
    "invalid email format, incorrect credentials, and navigation to the "
    "dashboard.": SegmentRole.TEST_CONSTRAINT,
    "Developer / unit tests: cover email format validation, trimmed password "
    "length validation, and lockout threshold validation. Keep unit tests tied "
    "to specific rules.": SegmentRole.TEST_CONSTRAINT,
    "Do not invent backend endpoints or test execution results. Quality checks: "
    "every test has a stable ID, level, title, preconditions, steps or input, "
    "and an expected result.": SegmentRole.TEST_CONSTRAINT,
    "No requirement exists for faculty review, persistence across sessions, "
    "notifications, leave balance, attendance effects, or duplicate-request "
    "detection.": SegmentRole.NEGATIVE_SCOPE,
}

#: The three that must stay out, however the policy is configured. Admitting a
#: running header as test guidance would be the error the classification exists
#: to prevent, and it costs tokens for nothing.
EXCLUDED_TEXTS: dict[str, SegmentRole] = {
    "AUTHENTICATION SPEC Synthetic sample requirements - for controlled "
    "pipeline testing Page 4": SegmentRole.METADATA,
    "End-to-end pass condition The system ingests this document, creates "
    "traceable flow data, generates tests and exports them.": SegmentRole.ACCEPTANCE,
    "Treat only statements in this document as source requirements. Do not "
    "invent APIs or additional screens.": SegmentRole.INTERPRETATION,
}

#: Which of the seeded extras is which, by position in `extra_segment_ids`.
DIRECTIVE_COUNT = len(DIRECTIVE_TEXTS)


def settings(**overrides: object) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service(provider: FakeProvider, **overrides: object) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=settings(**overrides))


#: The policy on, plus the repair allowance some tests need. The live default is
#: one provider call, so a test that wants to observe a repair opts in.
POLICY_ON: dict[str, object] = {"testgen_include_test_relevant_segments": True}
REPAIR_ENABLED: dict[str, object] = {
    "testgen_max_provider_calls_per_run": 2,
    "testgen_max_output_tokens_per_run": 32_000,
}


@pytest.fixture
def seeded(db_session: Session) -> Seeded:
    return seed_approved(db_session)


@pytest.fixture
def extra_segment_ids(db_session: Session, seeded: Seeded) -> tuple[str, ...]:
    """Nine uncited segments on a second document of the same project.

    A second document, so they are genuinely part of the project's scope and
    are loaded by the service's "every segment this project holds" query — the
    same shape the real PDF had, where the directives sat on later pages of one
    document. Ordinals continue past the seeded five so the catalogue order is
    deterministic.
    """
    document = Document(
        project_id=seeded.project_id,
        filename="test-targets.pdf",
        source_type=SourceType.PDF,
        storage_path="storage/uploads/test-targets.pdf",
        metadata_={"origin": "test_testgen_source_scope"},
    )
    db_session.add(document)
    db_session.flush()

    ids: list[str] = []
    texts = [*DIRECTIVE_TEXTS, *EXCLUDED_TEXTS]
    for offset, text in enumerate(texts):
        ordinal = 100 + offset
        segment_id = f"seg_{document.id.hex[:6]}_{ordinal:04d}"
        ids.append(segment_id)
        db_session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=segment_id,
                text=text,
                source_type=SourceType.PDF,
                ordinal=ordinal,
                page=4,
                metadata_={"page": 4},
            )
        )
    db_session.flush()
    return tuple(ids)


def directive_ids(extra: tuple[str, ...]) -> tuple[str, ...]:
    return extra[:DIRECTIVE_COUNT]


def excluded_ids(extra: tuple[str, ...]) -> tuple[str, ...]:
    return extra[DIRECTIVE_COUNT:]


def loaded_scope(db_session: Session, seeded: Seeded, **overrides: object) -> Any:
    """The scope a generation would build, without generating anything."""
    built = service(FakeProvider(valid_suite_payload(seeded)), **overrides)
    return built._load_scope(db_session, project_id=seeded.project_id)


def versions_for(db_session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        db_session.execute(
            sa.select(SuiteVersionRow).where(SuiteVersionRow.project_id == project_id)
        ).scalars()
    )


# --- the classification every other test rests on ----------------------------


def test_the_classifier_separates_directives_from_document_furniture(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """The policy is only as good as the roles, so the roles are asserted first.

    Six admitted, three not — and the three are not arbitrary: a running
    header, an acceptance criterion and an instruction about how to read the
    document. Each is *about* the exercise rather than about the tests, which
    is exactly the line `TEST_RELEVANT` draws.
    """
    segments = db_session.execute(
        sa.select(SourceSegment)
        .join(Document, Document.id == SourceSegment.document_id)
        .where(Document.project_id == seeded.project_id)
        .order_by(SourceSegment.ordinal)
    ).scalars()
    report = audit_source_coverage(list(segments), seeded.flow)
    roles = {c.segment_id: c.role for c in report.segments}

    for segment_id, expected in zip(
        directive_ids(extra_segment_ids), DIRECTIVE_TEXTS.values(), strict=True
    ):
        assert roles[segment_id] is expected, segment_id
    for segment_id, expected in zip(
        excluded_ids(extra_segment_ids), EXCLUDED_TEXTS.values(), strict=True
    ):
        assert roles[segment_id] is expected, segment_id

    # And the audit reports them as the gap the policy answers.
    assert {c.segment_id for c in report.test_relevant_uncited} == set(
        directive_ids(extra_segment_ids)
    )


def test_the_decision_is_pure_and_explains_every_segment() -> None:
    """`decide_source_scope` alone, with no database and no service.

    Asserted directly because it is the one place the catalogue is decided, and
    because the reason strings are the deliverable: an operator asking "why is
    this segment not in the prompt?" must get an answer that names the role and
    the policy, not just a boolean.
    """
    cited_text = "The login screen has an email field and a Sign in button."
    segments = [
        {"segment_id": "seg_aaaaaa_0001", "ordinal": 1, "text": cited_text},
        {"segment_id": "seg_aaaaaa_0002", "ordinal": 2, "text": next(iter(DIRECTIVE_TEXTS))},
        {"segment_id": "seg_aaaaaa_0003", "ordinal": 3, "text": next(iter(EXCLUDED_TEXTS))},
    ]
    flow = {
        "screens": [
            {
                "screen_id": "login",
                "name": "Login",
                "source_refs": [{"segment_id": "seg_aaaaaa_0001", "confidence": "explicit"}],
            }
        ]
    }

    off = decide_source_scope(segments, flow, enabled=False)
    assert [s["segment_id"] for s in off.cited] == ["seg_aaaaaa_0001"]
    assert off.directives == ()
    assert off.allowed_segment_ids == {"seg_aaaaaa_0001"}
    assert "the directive policy is disabled" in off.reasons["seg_aaaaaa_0002"]

    on = decide_source_scope(segments, flow, enabled=True)
    assert [s["segment_id"] for s in on.directives] == ["seg_aaaaaa_0002"]
    assert on.allowed_segment_ids == {"seg_aaaaaa_0001", "seg_aaaaaa_0002"}
    assert "TEST-GENERATION DIRECTIVE" in on.reasons["seg_aaaaaa_0002"]
    assert "authorizes no application behaviour" in on.reasons["seg_aaaaaa_0002"]
    assert "cited by the approved flow" in on.reasons["seg_aaaaaa_0001"]
    # The excluded one says which role it was and that the role is the reason.
    assert "metadata" in on.reasons["seg_aaaaaa_0003"]
    assert "excluded" in on.reasons["seg_aaaaaa_0003"]
    # Every segment the project holds is accounted for, exactly once.
    assert set(on.reasons) == {s["segment_id"] for s in segments}


def test_the_admitted_role_set_is_not_restated_in_two_places() -> None:
    """The taxonomy lives in `app.flow.source_coverage` and nowhere else.

    Narrowing the injectable role set must actually narrow what is admitted —
    which is the property that would break if this module kept its own copy of
    `TEST_RELEVANT` and the two drifted.
    """
    segments = [{"segment_id": "seg_bbbbbb_0001", "ordinal": 1, "text": t} for t in DIRECTIVE_TEXTS]
    for index, segment in enumerate(segments, start=1):
        segment["segment_id"] = f"seg_bbbbbb_{index:04d}"
        segment["ordinal"] = index

    everything = decide_source_scope(segments, {"screens": []}, enabled=True)
    assert len(everything.directives) == DIRECTIVE_COUNT

    constraints_only = decide_source_scope(
        segments,
        {"screens": []},
        enabled=True,
        directive_roles=[SegmentRole.TEST_CONSTRAINT],
    )
    expected = sum(1 for role in DIRECTIVE_TEXTS.values() if role is SegmentRole.TEST_CONSTRAINT)
    assert len(constraints_only.directives) == expected


# --- the switch --------------------------------------------------------------


def test_the_catalogue_is_flow_cited_only_when_the_policy_is_disabled(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """The default. Nine uncited segments exist and none of them is sent."""
    scope = loaded_scope(db_session, seeded)

    assert scope.directives == []
    assert scope.allowed_segment_ids == set(seeded.segment_ids)
    for segment_id in extra_segment_ids:
        assert segment_id not in scope.allowed_segment_ids
    assert scope.source_scope["policy"] == "flow_cited_only"
    assert scope.source_scope["directive_segment_count"] == 0
    # Every segment the project holds is accounted for, admitted or not.
    assert scope.source_scope["excluded_segment_count"] == len(extra_segment_ids)


def test_the_six_test_relevant_segments_are_admitted_when_enabled(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """Enabled, the directives arrive — and nothing else does."""
    scope = loaded_scope(db_session, seeded, **POLICY_ON)

    assert [s.segment_id for s in scope.directives] == list(directive_ids(extra_segment_ids))
    # The evidence set is untouched: the policy adds, it never re-selects.
    assert [s.segment_id for s in scope.segments] == list(seeded.segment_ids)
    assert scope.source_scope["policy"] == "cited_plus_test_relevant"
    assert scope.source_scope["directive_segment_count"] == DIRECTIVE_COUNT


def test_metadata_and_document_only_material_stay_out_when_enabled(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """The policy is a named subset, not "send everything".

    This is the cost guard as much as the correctness one: the catalogue that
    reaches a paid call must not grow by the whole document.
    """
    scope = loaded_scope(db_session, seeded, **POLICY_ON)

    for segment_id in excluded_ids(extra_segment_ids):
        assert segment_id not in scope.allowed_segment_ids
    assert scope.source_scope["excluded_segment_count"] == len(excluded_ids(extra_segment_ids))
    # And a reason is recorded for each admitted segment, so "why is this in
    # the prompt?" never needs re-deriving.
    assert set(scope.source_scope["admitted"]) == scope.allowed_segment_ids
    assert all(reason for reason in scope.source_scope["admitted"].values())


def test_a_segment_the_flow_already_cites_is_not_duplicated(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """Evidence stays evidence.

    The real document had a negative-scope segment the flow *did* cite
    (`seg_c9376b_0010`). It must appear once, as evidence, not twice.
    """
    scope = loaded_scope(db_session, seeded, **POLICY_ON)
    ids = [s.segment_id for s in (*scope.segments, *scope.directives)]

    assert len(ids) == len(set(ids))
    assert not set(seeded.segment_ids) & {s.segment_id for s in scope.directives}


# --- the prompt: a different heading, and a different contract ---------------


def test_the_prompt_is_unchanged_when_no_directives_are_sent(seeded: Seeded) -> None:
    """Byte-identical, which is why `PROMPT_VERSION` does not move."""
    args = (
        PromptContext(
            project_name="p", project_description=None, website_name=None, website_base_url=None
        ),
        seeded.flow,
        _payloads(seeded),
    )
    assert build_test_suite_prompt(*args).user == build_test_suite_prompt(*args, directives=()).user
    assert DIRECTIVES_HEADING not in build_test_suite_prompt(*args).user


def test_the_directive_section_refuses_to_authorize_behaviour(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """The framing is the safety property, so the framing is asserted.

    A directive naming a feature in order to exclude it must be unreadable as
    evidence that the feature exists, and must not widen the screen set.
    """
    scope = loaded_scope(db_session, seeded, **POLICY_ON)
    built = service(FakeProvider(valid_suite_payload(seeded)), **POLICY_ON)
    prompt = build_test_suite_prompt(
        built._context(scope),
        scope.flow,
        scope.segment_payloads,
        directives=scope.directive_payloads,
    )

    assert DIRECTIVES_HEADING in prompt.user
    section = prompt.user.split(DIRECTIVES_HEADING, 1)[1]
    assert "no application behaviour whatsoever" in section
    assert "never evidence that X exists" in section
    assert "add **no screens**" in section
    # Every directive's text actually reaches the model, under that heading.
    for text in DIRECTIVE_TEXTS:
        assert text in section
    # And the excluded three are nowhere in the prompt at all.
    for text in EXCLUDED_TEXTS:
        assert text not in prompt.user


def test_the_prompt_records_which_segments_were_directives(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """Two runs at the same `prompt_version` must be distinguishable."""
    scope = loaded_scope(db_session, seeded, **POLICY_ON)
    built = service(FakeProvider(valid_suite_payload(seeded)), **POLICY_ON)
    prompt = build_test_suite_prompt(
        built._context(scope),
        scope.flow,
        scope.segment_payloads,
        directives=scope.directive_payloads,
    )

    assert prompt.directive_ids == directive_ids(extra_segment_ids)
    assert prompt.segment_count == len(seeded.segment_ids) + DIRECTIVE_COUNT
    # The catalogue a case may cite is the union, evidence first.
    assert prompt.segment_ids == (*seeded.segment_ids, *directive_ids(extra_segment_ids))


def test_the_segment_cap_counts_directives_too(seeded: Seeded) -> None:
    """A cap that ignored half the catalogue would bound nothing."""
    payloads = _payloads(seeded)
    with pytest.raises(Exception) as exc_info:
        build_test_suite_prompt(
            PromptContext(
                project_name="p", project_description=None, website_name=None, website_base_url=None
            ),
            seeded.flow,
            payloads,
            directives=payloads,
            max_segments=len(payloads) + 1,
        )
    details = getattr(exc_info.value, "details", {})
    assert details.get("segment_count") == len(payloads) * 2
    assert details.get("directive_segment_count") == len(payloads)


# --- what a directive may and may not license --------------------------------


def test_a_case_may_cite_a_directive_it_was_written_for(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """The QA and developer targets are usable without inventing behaviour.

    The suite here is the ordinary valid one — every case still rests on the
    flow's own evidence — with the developer case additionally citing the
    segment that asked for unit coverage. That is honest traceability: the case
    exists partly *because* the document asked for it.
    """
    targets = directive_ids(extra_segment_ids)[3]  # the developer/unit targets
    payload = valid_suite_payload(seeded)
    payload["developer"][0]["source_refs"].append(explicit(targets))

    provider = FakeProvider(payload)
    response = service(provider, **POLICY_ON).generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.version_no == 1
    stored = TestSuite.model_validate(versions_for(db_session, seeded.project_id)[0].artifact)
    assert targets in stored.referenced_segment_ids()
    assert response.source_scope["policy"] == "cited_plus_test_relevant"
    assert targets in response.source_scope["directive_segment_ids"]


def test_the_same_citation_is_refused_when_the_policy_is_off(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """The catalogue is a property of the request, not of the project.

    The identical suite that is valid above is out-of-catalogue here, which is
    what makes the policy a real boundary rather than a relabelling.
    """
    targets = directive_ids(extra_segment_ids)[3]
    payload = valid_suite_payload(seeded)
    payload["developer"][0]["source_refs"].append(explicit(targets))

    provider = FakeProvider(payload, payload)
    with pytest.raises(LLMError) as exc_info:
        service(provider, **REPAIR_ENABLED).generate(db_session, project_id=seeded.project_id)

    assert any(
        "source_refs" in problem["path"] for problem in exc_info.value.details["output_problems"]
    )
    assert versions_for(db_session, seeded.project_id) == []


def test_a_visible_negative_scope_segment_cannot_invent_its_behaviour(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """**The risk the policy carries, pinned.**

    A directive says "no requirement exists for faculty review". With it
    visible, a suite that writes a `faculty_review` case — citing that very
    directive as its evidence — must still be refused, because the approved
    flow declares no such screen. The directive is readable; it authorizes
    nothing.
    """
    negative = directive_ids(extra_segment_ids)[5]
    payload = valid_suite_payload(seeded)
    payload["qa"].append(
        {
            **payload["qa"][0],
            "test_id": "QA-FACR-001",
            "title": "faculty review approves a request",
            "screen_id": "faculty_review",
            "source_refs": [explicit(negative)],
        }
    )

    provider = FakeProvider(payload, payload)
    with pytest.raises(TestSuiteValidationError) as exc_info:
        service(provider, **POLICY_ON, **REPAIR_ENABLED).generate(
            db_session, project_id=seeded.project_id
        )

    assert exc_info.value.details["unknown_screen_ids"] == ["faculty_review"]
    assert versions_for(db_session, seeded.project_id) == []


def test_a_case_grounded_only_in_a_directive_is_refused(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """**The quiet version of the same risk, and the harder one to see.**

    `faculty_review` above was caught by the screen set. This case names a
    screen the flow *does* declare, so that gate is silent — and its only
    citation is the QA-targets directive, which means the quality gate's
    grounded-outcome rule is handed no text and does not fire either. Without a
    dedicated check it would be stored: a case asserting behaviour whose sole
    proof is "cover the happy path".
    """
    targets = directive_ids(extra_segment_ids)[2]
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [explicit(targets)]

    provider = FakeProvider(payload, payload)
    with pytest.raises(TestSuiteValidationError) as exc_info:
        service(provider, **POLICY_ON, **REPAIR_ENABLED).generate(
            db_session, project_id=seeded.project_id
        )

    details = exc_info.value.details
    assert details["ungrounded_test_ids"] == [payload["qa"][0]["test_id"]]
    assert targets in details["directive_segment_ids"]
    assert versions_for(db_session, seeded.project_id) == []


def test_a_directive_citation_alongside_evidence_is_accepted(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """The grounding check bars a directive-only case, not a directive.

    The distinction is the point: keeping the directive reference is how a case
    records *why* it exists, and that must stay possible.
    """
    targets = directive_ids(extra_segment_ids)[2]
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [
        explicit(seeded.seg(1)),
        explicit(targets),
    ]

    response = service(FakeProvider(payload), **POLICY_ON).generate(
        db_session, project_id=seeded.project_id
    )
    assert response.test_suite_version.version_no == 1


def test_the_grounding_check_is_inert_without_directives(
    db_session: Session, seeded: Seeded
) -> None:
    """A flow-cited-only run is judged by exactly the gates it was before.

    The same suite shape that the check rejects above is accepted here, because
    with no directives sent there is nothing for it to be about — which is what
    makes the new gate additive rather than a tightening of existing behaviour.
    """
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [explicit(seeded.seg(1))]

    response = service(FakeProvider(payload)).generate(db_session, project_id=seeded.project_id)
    assert response.test_suite_version.version_no == 1
    assert response.source_scope["policy"] == "flow_cited_only"


# --- the guards that must be unchanged ---------------------------------------


def test_canonical_id_validation_still_applies_with_the_policy_on(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """A wider catalogue is not a weaker one."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [explicit(MALFORMED_SEGMENT_ID)]

    provider = FakeProvider(payload, payload)
    with pytest.raises(LLMError):
        service(provider, **POLICY_ON, **REPAIR_ENABLED).generate(
            db_session, project_id=seeded.project_id
        )
    assert versions_for(db_session, seeded.project_id) == []


def test_catalogue_membership_still_applies_with_the_policy_on(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """A foreign ID is still outside the catalogue, wider or not."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [explicit(FOREIGN_SEGMENT_ID)]

    provider = FakeProvider(payload, payload)
    with pytest.raises(LLMError):
        service(provider, **POLICY_ON, **REPAIR_ENABLED).generate(
            db_session, project_id=seeded.project_id
        )
    assert versions_for(db_session, seeded.project_id) == []


def test_the_post_generation_validator_still_has_the_last_word(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """With the provider-side enum off, traceability still refuses the suite."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [explicit(FOREIGN_SEGMENT_ID)]

    provider = FakeProvider(payload, payload)
    with pytest.raises(TraceabilityError) as exc_info:
        service(
            provider,
            **POLICY_ON,
            **REPAIR_ENABLED,
            testgen_source_ref_enum_max=0,
        ).generate(db_session, project_id=seeded.project_id)

    assert exc_info.value.details["problem_kinds"] == {"unknown_segment": 1}
    assert versions_for(db_session, seeded.project_id) == []


def test_the_directives_are_inside_the_provider_enum(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """Catalogue membership reaches the decoder, directives included.

    An ID outside the union is then unemittable rather than merely refused, for
    the directives on exactly the same terms as for the evidence.
    """
    built = service(FakeProvider(valid_suite_payload(seeded)), **POLICY_ON)
    scope = built._load_scope(db_session, project_id=seeded.project_id)
    model = built._suite_schema(scope)

    assert model_is_catalogue_constrained(model)
    enums = {
        tuple(prop["enum"])
        for definition in model.model_json_schema()["$defs"].values()
        if isinstance(prop := (definition.get("properties") or {}).get("segment_id"), dict)
        and prop.get("enum")
    }
    assert enums
    for permitted in enums:
        assert set(permitted) == set(seeded.segment_ids) | set(directive_ids(extra_segment_ids))


def test_inference_labelling_is_unchanged(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """An inferred citation to a directive still owes an `inference_reason`."""
    targets = directive_ids(extra_segment_ids)[2]
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [{"segment_id": targets, "confidence": "inferred"}]

    provider = FakeProvider(payload, payload)
    with pytest.raises((LLMError, TraceabilityError)):
        service(provider, **POLICY_ON, **REPAIR_ENABLED).generate(
            db_session, project_id=seeded.project_id
        )
    assert versions_for(db_session, seeded.project_id) == []


# --- screen subsets ----------------------------------------------------------


def test_a_subset_request_still_refuses_an_unselected_screen(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """**Directives are document-global; the screen set is not.**

    Generating for `login` alone with the directives visible, a case for
    `dashboard` is still refused. The extra source material cannot be used to
    justify reaching outside the requested subset.
    """
    payload = valid_suite_payload(seeded, screens=("login",))
    payload["qa"].append(
        {
            **payload["qa"][0],
            "test_id": "QA-DASH-900",
            "title": "dashboard is reachable",
            "screen_id": "dashboard",
            "source_refs": [explicit(directive_ids(extra_segment_ids)[2])],
        }
    )

    provider = FakeProvider(payload, payload)
    with pytest.raises(TestSuiteValidationError) as exc_info:
        service(provider, **POLICY_ON, **REPAIR_ENABLED).generate(
            db_session, project_id=seeded.project_id, screen_ids=["login"]
        )

    assert exc_info.value.details["unknown_screen_ids"] == ["dashboard"]
    assert versions_for(db_session, seeded.project_id) == []


def test_a_subset_request_records_its_scope_and_its_policy_together(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """`generation_scope` is unchanged by the policy, and both are reported."""
    payload = valid_suite_payload(seeded, screens=("login",))
    response = service(FakeProvider(payload), **POLICY_ON).generate(
        db_session, project_id=seeded.project_id, screen_ids=["login"]
    )

    assert response.coverage_scope.kind == "screen_subset"
    assert response.coverage_scope.covered_screen_ids == ["login"]
    assert response.coverage_scope.uncovered_screen_ids == ["dashboard"]
    assert response.source_scope["directive_segment_count"] == DIRECTIVE_COUNT
    row = versions_for(db_session, seeded.project_id)[0]
    assert row.generation_scope is not None


# --- preflight ---------------------------------------------------------------


def test_preflight_reports_the_policy_and_grows_with_it(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """**An estimate taken before the switch is stale, not approximate.**

    Both preflights are free and call no provider. The enabled one must carry a
    larger plan, because the directive text is in the prompt it priced.
    """
    off = service(FakeProvider(valid_suite_payload(seeded))).preflight(
        db_session, project_id=seeded.project_id
    )
    on = service(FakeProvider(valid_suite_payload(seeded)), **POLICY_ON).preflight(
        db_session, project_id=seeded.project_id
    )

    assert off.directive_segment_count == 0
    assert on.directive_segment_count == DIRECTIVE_COUNT
    assert off.source_scope["policy"] == "flow_cited_only"
    assert on.source_scope["policy"] == "cited_plus_test_relevant"
    # The evidence catalogue is the same; what changed is the directives.
    assert on.cited_segment_count == off.cited_segment_count
    # The plan itself is dearer: more input tokens at the same ceilings.
    assert on.estimated_cost > off.estimated_cost
    assert on.planned_calls == off.planned_calls
    # Still satisfiable: the policy does not change the case arithmetic.
    assert on.satisfiable == off.satisfiable


# --- historical compatibility ------------------------------------------------


def test_the_approved_flow_and_its_history_are_untouched(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """The policy is test-generation context only.

    It never edits, re-approves or re-versions the flow — the gap it answers is
    not a flow defect, and the flow a human approved stays exactly as approved.
    """
    before = (
        db_session.execute(
            sa.select(FlowVersion).where(FlowVersion.project_id == seeded.project_id)
        )
        .scalars()
        .all()
    )
    snapshot = [(row.id, row.version_no, row.is_current, row.artifact) for row in before]

    service(FakeProvider(valid_suite_payload(seeded)), **POLICY_ON).generate(
        db_session, project_id=seeded.project_id
    )

    after = (
        db_session.execute(
            sa.select(FlowVersion).where(FlowVersion.project_id == seeded.project_id)
        )
        .scalars()
        .all()
    )
    assert [(r.id, r.version_no, r.is_current, r.artifact) for r in after] == snapshot


def test_a_run_without_the_policy_reads_back_identically(
    db_session: Session, seeded: Seeded, extra_segment_ids: tuple[str, ...]
) -> None:
    """A stored suite is readable whether or not the policy produced it.

    `source_scope` is reported on the response, never written into the
    artifact, so a historical version stays exactly the shape it was written
    in and the stored contract is unmoved.
    """
    service(FakeProvider(valid_suite_payload(seeded)), **POLICY_ON).generate(
        db_session, project_id=seeded.project_id
    )
    row = versions_for(db_session, seeded.project_id)[0]

    suite = TestSuite.model_validate(row.artifact)
    assert suite.qa and suite.developer
    assert "source_scope" not in row.artifact


def _payloads(seeded: Seeded) -> list[Any]:
    """The seeded segments as the pure prompt layer sees them."""
    from app.schemas.source import SourceSegment as SourceSegmentSchema

    return [
        SourceSegmentSchema(
            segment_id=segment_id,
            text=f"text for {segment_id}",
            source_type="pdf",
            ordinal=index + 1,
        )
        for index, segment_id in enumerate(seeded.segment_ids)
    ]
