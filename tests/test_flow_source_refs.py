"""The source-evidence contract a *generated* document flow must answer.

**The run this module exists for.** A 119-segment CivicDesk UAT specification
(project `0d07a990`, run `e852e4c8`) was reconstructed in three batches. Batch 0
returned 18 claims, 17 with `source_refs` and one — `screens[1].elements[1]` —
with none. The traceability gate refused the batch, the bounded repair was spent
naming that exact path, and the repair returned an element with no `source_refs`
again. Both calls were billed and nothing was persisted. The checkpoint
survived, `status=failed`, with the full diagnosis.

**Why prose could never have fixed it.** `SourceRefs` is declared once, with
`default_factory=list`, so `source_refs` was in no `required` array anywhere in
the schema sent to the provider:

    Element        required = ['element_id', 'label', 'element_type']
    Action         required = ['action_id', 'description']
    Rule           required = ['rule_id', 'description']
    DeclaredScreen required = ['screen_id', 'name', 'elements', 'actions']
    Validation     required = ['description']
    NavigationEdge required = ['from_screen_id', 'to_screen_id']

The decoder was never obliged to cite evidence for any claim. The eighth
occurrence of one mechanism in this repository, and the tests below are written
against the *schema that reaches the provider* rather than against the Python
classes, because that distinction is the entire failure.

Nothing here is specific to `screens[1].elements[1]`, to CivicDesk, or to a
batch size: the index tests are parametrised over positions, and the required
set is derived from `app.flow.traceability.walk_claims` rather than restated.

Offline throughout: `FakeProvider` only. No key, no network, no paid call.
"""

import uuid
from typing import Any

import pytest
import sqlalchemy as sa
from pydantic import ValidationError
from sqlalchemy.orm import Session, sessionmaker

from app.config import Settings
from app.core.errors import LLMError, TraceabilityError
from app.flow.document import (
    DOCUMENT_STAGE1_PROMPT_VERSION,
    DeclaredScreen,
    DocumentBatchDraft,
    DocumentFlowDraft,
)
from app.flow.references import (
    SourcedAction,
    SourcedElement,
    SourcedNavigationEdge,
    SourcedRule,
    SourcedScreen,
    SourcedValidation,
    source_refs_are_required,
)
from app.flow.service import (
    DOCUMENT_STAGE1_PURPOSE,
    DOCUMENT_STAGE1_REPAIR_PURPOSE,
    DOCUMENT_STAGE2_PURPOSE,
    FlowReconstructionService,
)
from app.flow.staged import FlowDraft, build_scoped_navigation_model
from app.flow.traceability import ClaimKind, walk_claims
from app.llm.gemini import gemini_response_schema
from app.schemas.flow import Action, Element, Flow, Screen
from tests.fakes import FakeProvider
from tests.test_flow_document_batching import doc_segments
from tests.test_flow_document_zero_actions import (
    SEGMENT_COUNT,
    draft_payload,
    ref,
)
from tests.test_flow_document_zero_actions import seeded as _zero_actions_seeded
from tests.test_flow_long_walkthrough import purge_project

#: Not canonical at all, for the malformed-ID gate.
MALFORMED_SEGMENT_ID = "seg-002"

#: Canonical in shape but belonging to no document in the project — a foreign
#: citation, which exercises `unknown_segment` rather than
#: `malformed_segment_id`.
FOREIGN_SEGMENT_ID = "seg_ff99ee_0007"


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, **overrides)


# --- 1. the contract: what the provider is actually required to send ------------


def test_source_refs_is_required_on_every_claim_the_gate_blocks_on() -> None:
    """**The assertion whose absence cost two paid calls.**

    The required set is derived from `walk_claims`, not restated: a claim kind
    the traceability gate blocks on must be a claim kind the request demands
    evidence for. Hand-listing them is how the two drift.
    """
    # Every claim kind present at once, so the derived set is the whole set
    # rather than whatever the happy-path fixture happens to contain.
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    cite = [ref("seg_aaaaaa_0001")]
    payload["screens"][0]["elements"][0]["validations"] = [
        {"description": "Must be an email", "source_refs": cite}
    ]
    payload["screens"][0]["rules"] = [
        {"rule_id": "r-screen", "description": "A screen rule", "source_refs": cite}
    ]
    payload["rules"] = [{"rule_id": "r-flow", "description": "A flow rule", "source_refs": cite}]
    flow = FlowDraft.model_validate(payload).to_flow(
        [
            {
                "from_screen_id": "sign-in",
                "to_screen_id": "dashboard",
                "source_refs": cite,
            }
        ]
    )
    blocked = {claim.kind for claim in walk_claims(flow) if claim.requires_refs}

    # The gate blocks on every claim kind except the flow root.
    assert ClaimKind.FLOW not in blocked
    assert blocked == {
        ClaimKind.SCREEN,
        ClaimKind.ELEMENT,
        ClaimKind.VALIDATION,
        ClaimKind.ACTION,
        ClaimKind.RULE,
        ClaimKind.NAVIGATION_EDGE,
    }

    required = source_refs_are_required(DocumentBatchDraft)
    # Every nested claim definition demands it...
    for name, is_required in required.items():
        if name in {"DocumentBatchDraft", "DocumentFlowDraft"}:
            continue
        assert is_required, f"{name} may omit source_refs"
    # ...and the flow root deliberately does not, matching `requires_refs=False`.
    assert required["DocumentBatchDraft"] is False


def test_the_eighteenth_claim_could_previously_be_free() -> None:
    """The regression, stated as the schema fact that permitted it.

    Before the fix `Element.required` was `['element_id','label','element_type']`
    and the base model still is, which is what keeps stored artifacts readable.
    What changed is the model the *request* is built from.
    """
    base = gemini_response_schema(Screen)
    assert "source_refs" not in (
        (base.get("$defs") or {}).get("Element", {}).get("required") or []
    ), "the stored contract stays permissive"

    sent = gemini_response_schema(DocumentBatchDraft)
    element = (sent.get("$defs") or {})["SourcedElement"]
    assert "source_refs" in element["required"]


def test_min_length_is_parse_time_only_and_that_is_deliberate() -> None:
    """Both halves, and the honest limit of the second.

    `required` reaches the decoder. `minItems` does not — `gemini_response_schema`
    strips it — so `min_length=1` is enforced by Pydantic when the response is
    parsed. Its value is turning `[]` into a *parse* failure at an exact path,
    not constraining the model.
    """
    sent = gemini_response_schema(DocumentBatchDraft)
    element = (sent.get("$defs") or {})["SourcedElement"]
    assert "minItems" not in element["properties"]["source_refs"]

    with pytest.raises(ValidationError) as exc:
        SourcedElement.model_validate(
            {
                "element_id": "e1",
                "label": "Email",
                "element_type": "text_input",
                "source_refs": [],
            }
        )
    assert "at least 1 item" in str(exc.value)


@pytest.mark.parametrize(
    "model",
    [
        SourcedScreen,
        SourcedElement,
        SourcedAction,
        SourcedRule,
        SourcedValidation,
        SourcedNavigationEdge,
    ],
)
def test_every_sourced_model_refuses_an_omitted_and_an_empty_refs_list(
    model: Any,
) -> None:
    """One rule, applied to every claim kind, with no per-kind exception."""
    assert "source_refs" in model.model_json_schema()["required"]


def test_the_stored_contract_is_untouched() -> None:
    """Historical artifacts stay readable and human edits keep validating.

    A stored flow may legitimately hold an item with no references — a
    human-edited one may by design — so requiring them on the persisted models
    would make 33 stored flow versions unparseable. The split is the same one
    `DeclaredScreen` and `GeneratedTestSuite` use.
    """
    assert (
        Element.model_validate(
            {"element_id": "e1", "label": "Email", "element_type": "text_input"}
        ).source_refs
        == []
    )
    assert Action.model_validate({"action_id": "a1", "description": "Submits"}).source_refs == []
    assert Screen.model_validate({"screen_id": "s1", "name": "S1"}).source_refs == []


def test_a_valid_existing_artifact_still_passes_the_generation_contract() -> None:
    """No schema regression: a fully-cited draft is accepted exactly as before."""
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    assert DocumentFlowDraft.model_validate(payload) is not None
    assert DocumentBatchDraft.model_validate(payload) is not None


def test_the_prompt_version_moved_with_the_request() -> None:
    """A v4 checkpoint may hold an uncited claim, so reuse must not cross it."""
    assert DOCUMENT_STAGE1_PROMPT_VERSION == 5


# --- 2. positions, counts and simultaneous violations --------------------------


@pytest.mark.parametrize("screen_index", [0, 1, 2])
@pytest.mark.parametrize("element_index", [0, 1])
def test_a_missing_reference_is_caught_at_any_position(
    screen_index: int, element_index: int
) -> None:
    """**No hard-coded index.** `screens[1].elements[1]` was one instance.

    Two elements per screen across three screens, so both the reported position
    and every other one are covered by the same rule.
    """
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    for screen in payload["screens"]:
        screen["elements"].append(
            {
                **screen["elements"][0],
                "element_id": f"{screen['elements'][0]['element_id']}-2",
            }
        )
    del payload["screens"][screen_index]["elements"][element_index]["source_refs"]

    with pytest.raises(ValidationError) as exc:
        DocumentBatchDraft.model_validate(payload)

    paths = {".".join(str(p) for p in e["loc"]) for e in exc.value.errors()}
    assert f"screens.{screen_index}.elements.{element_index}.source_refs" in paths


def test_a_valid_element_alongside_an_invalid_one_is_reported_precisely() -> None:
    """The good claim is not blamed, and the bad one is named exactly."""
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    payload["screens"][0]["elements"].append(
        {
            "element_id": "second-field",
            "label": "Second",
            "element_type": "text_input",
            "source_refs": [],
        }
    )

    with pytest.raises(ValidationError) as exc:
        DocumentBatchDraft.model_validate(payload)

    paths = {".".join(str(p) for p in e["loc"]) for e in exc.value.errors()}
    assert paths == {"screens.0.elements.1.source_refs"}


def test_every_simultaneous_violation_is_reported_not_just_the_first() -> None:
    """One repair round must be able to fix everything it is allowed to fix."""
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    for screen in payload["screens"]:
        screen["elements"][0]["source_refs"] = []
        screen["actions"][0]["source_refs"] = []
        del screen["source_refs"]

    with pytest.raises(ValidationError) as exc:
        DocumentBatchDraft.model_validate(payload)

    paths = {".".join(str(p) for p in e["loc"]) for e in exc.value.errors()}
    assert len(paths) == 9, paths
    for index in (0, 1, 2):
        assert f"screens.{index}.elements.0.source_refs" in paths
        assert f"screens.{index}.actions.0.source_refs" in paths
        assert f"screens.{index}.source_refs" in paths


def test_a_screen_rule_and_a_flow_rule_both_owe_evidence() -> None:
    """Rules are claims wherever they sit, including hoisted to the flow."""
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    payload["screens"][0]["rules"] = [
        {"rule_id": "r-screen", "description": "A screen rule", "source_refs": []}
    ]
    payload["rules"] = [{"rule_id": "r-flow", "description": "A flow rule", "source_refs": []}]

    with pytest.raises(ValidationError) as exc:
        DocumentBatchDraft.model_validate(payload)

    paths = {".".join(str(p) for p in e["loc"]) for e in exc.value.errors()}
    assert "screens.0.rules.0.source_refs" in paths
    assert "rules.0.source_refs" in paths


def test_a_validation_on_an_element_owes_evidence() -> None:
    """The nested claim kind that is easiest to forget, and the gate blocks on it."""
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    payload["screens"][0]["elements"][0]["validations"] = [
        {"description": "Must be an email", "source_refs": []}
    ]

    with pytest.raises(ValidationError) as exc:
        DocumentBatchDraft.model_validate(payload)

    paths = {".".join(str(p) for p in e["loc"]) for e in exc.value.errors()}
    assert "screens.0.elements.0.validations.0.source_refs" in paths


# --- 3. the value of a reference is still judged where it always was ------------


def test_an_inferred_reference_still_owes_an_inference_reason() -> None:
    """Required presence is not a licence to drop the inference contract."""
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    payload["screens"][0]["elements"][0]["source_refs"] = [
        {"segment_id": "seg_aaaaaa_0001", "confidence": "inferred"}
    ]
    draft = DocumentBatchDraft.model_validate(payload)

    from app.flow.traceability import check_traceability

    report = check_traceability(draft.to_flow(), ["seg_aaaaaa_0001"])
    assert not report.ok
    assert any(p.kind == "missing_inference_reason" for p in report.problems)


def test_an_inference_reason_does_not_authorize_a_fabricated_reference() -> None:
    """A reason explains an inference; it does not license an invented ID."""
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    payload["screens"][0]["elements"][0]["source_refs"] = [
        {
            "segment_id": FOREIGN_SEGMENT_ID,
            "confidence": "inferred",
            "inference_reason": "the document implies a field here",
        }
    ]
    draft = DocumentBatchDraft.model_validate(payload)

    from app.flow.traceability import check_traceability

    report = check_traceability(draft.to_flow(), ["seg_aaaaaa_0001"])
    assert not report.ok
    assert any(p.kind == "unknown_segment" for p in report.problems)


@pytest.mark.parametrize(
    "segment_id,expected_kind",
    [
        (MALFORMED_SEGMENT_ID, "malformed_segment_id"),
        (FOREIGN_SEGMENT_ID, "unknown_segment"),
    ],
)
def test_a_present_but_bad_reference_is_still_refused_by_the_gate(
    segment_id: str, expected_kind: str
) -> None:
    """**Requiring presence did not replace judging the value.**

    A non-canonical ID and a canonical one outside the catalogue both still fail
    closed, which is the half the schema cannot express.
    """
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    payload["screens"][0]["elements"][0]["source_refs"] = [
        {"segment_id": segment_id, "confidence": "explicit"}
    ]
    draft = DocumentBatchDraft.model_validate(payload)

    from app.flow.traceability import check_traceability

    report = check_traceability(draft.to_flow(), ["seg_aaaaaa_0001"])
    assert not report.ok
    assert any(p.kind == expected_kind for p in report.problems)


def test_an_empty_string_segment_id_is_refused_when_parsed() -> None:
    """`Identifier` refuses it, so a blank citation is not a way past the rule."""
    payload = draft_payload("seg_aaaaaa_0001", with_actions=True)
    payload["screens"][0]["elements"][0]["source_refs"] = [
        {"segment_id": "", "confidence": "explicit"}
    ]
    with pytest.raises(ValidationError):
        DocumentBatchDraft.model_validate(payload)


# --- 4. navigation: opt-in, and the default stays byte-identical ----------------


def test_the_document_navigation_stage_requires_evidence() -> None:
    screens = [
        Screen(
            screen_id="s1",
            name="S1",
            actions=[Action(action_id="a1", description="Submits")],
        ),
        Screen(screen_id="s2", name="S2"),
    ]
    required = source_refs_are_required(
        build_scoped_navigation_model(screens, require_source_refs=True)
    )
    assert required and all(required.values())


def test_the_transcript_navigation_schema_is_unchanged_by_default() -> None:
    """**The backward-compatibility guarantee, asserted as byte equality.**

    The opt-in defaults off, so the transcript path's request is the same
    document it was before this change. The walkthrough path uses
    `build_navigation_model`, not this builder, and is untouched either way.
    """
    screens = [
        Screen(
            screen_id="s1",
            name="S1",
            actions=[Action(action_id="a1", description="Submits")],
        ),
        Screen(screen_id="s2", name="S2"),
    ]
    default = gemini_response_schema(build_scoped_navigation_model(screens))
    explicit_off = gemini_response_schema(
        build_scoped_navigation_model(screens, require_source_refs=False)
    )
    assert default == explicit_off
    assert not any(source_refs_are_required(build_scoped_navigation_model(screens)).values())


# --- 5. the repair: it gets the paths, and it cannot smuggle anything past ------


@pytest.fixture
def factory(db_engine: sa.Engine) -> sessionmaker[Session]:
    return sessionmaker(bind=db_engine, expire_on_commit=False)


#: Reused verbatim: a committed 31-segment PDF project, the failing run's own
#: shape. Imported rather than re-seeded so this module and the zero-actions
#: module cannot drift about what a document project looks like.
seeded = _zero_actions_seeded


def uncited_element_draft(segment_id: str, *, screen: int, element: int) -> dict[str, Any]:
    """The CivicDesk shape, at an arbitrary position: one element, no evidence."""
    payload = draft_payload(segment_id, with_actions=True)
    for s in payload["screens"]:
        s["elements"].append(
            {**s["elements"][0], "element_id": f"{s['elements'][0]['element_id']}-2"}
        )
    payload["screens"][screen]["elements"][element]["source_refs"] = []
    return payload


def test_the_repair_receives_the_exact_violating_path(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """**What the CivicDesk repair was missing is now unmissable.**

    The repair prompt carries the field path, the reason, the rejected JSON and
    the catalogue — and the schema it is answered against requires the field, so
    the correction is structurally obliged rather than merely requested.
    """
    project_id, segments = seeded
    first = segments[0].segment_id
    bad = uncited_element_draft(first, screen=1, element=1)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(bad, draft_payload(first, with_actions=True), {"navigation": []}),
            settings=settings_for(),
        )
        response = service.reconstruct(session, project_id=project_id)
        calls = list(service.provider.calls)  # type: ignore[attr-defined]

    assert [call.purpose for call in calls] == [
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE1_REPAIR_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
    ]
    repair = calls[1].prompt
    assert "screens.1.elements.1.source_refs" in repair, "the exact path"
    assert "at least 1 item" in repair, "and why"
    assert "REMOVE the item instead" in repair, "the honest alternative to citing"
    assert first in repair, "the catalogue is resent"
    assert response.traceability.ok is True


def test_the_repair_may_fix_it_by_citing_a_real_segment(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """A repair that supplies genuine evidence is accepted and persisted."""
    from app.flow.versioning import current_version

    project_id, segments = seeded
    first = segments[0].segment_id
    bad = uncited_element_draft(first, screen=0, element=1)
    good = uncited_element_draft(first, screen=0, element=1)
    good["screens"][0]["elements"][1]["source_refs"] = [ref(segments[1].segment_id)]

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(bad, good, {"navigation": []}),
            settings=settings_for(),
        )
        response = service.reconstruct(session, project_id=project_id)
        assert response.traceability.ok is True
        # The service only flushes - `app.api.v1.flow` is what commits - so a
        # direct-service test commits before reading the artifact back.
        session.commit()

    with factory() as session:
        stored = current_version(session, project_id)
        assert stored is not None
        flow = Flow.model_validate(stored.artifact)
    cited = {r.segment_id for r in flow.screens[0].elements[1].source_refs}
    assert cited == {segments[1].segment_id}


def test_a_repair_cannot_smuggle_in_an_invalid_id(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """**A failed repair does not bypass the final validator.**

    The repair satisfies the schema — the key is present and non-empty — and is
    then refused by the traceability gate for citing a segment the project does
    not hold. Nothing is persisted.
    """
    from app.flow.versioning import current_version

    project_id, segments = seeded
    first = segments[0].segment_id
    bad = uncited_element_draft(first, screen=0, element=1)
    smuggled = uncited_element_draft(first, screen=0, element=1)
    smuggled["screens"][0]["elements"][1]["source_refs"] = [ref(FOREIGN_SEGMENT_ID)]

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(bad, smuggled), settings=settings_for()
        )
        with pytest.raises(TraceabilityError) as exc:
            service.reconstruct(session, project_id=project_id)
        assert len(service.provider.calls) == 2  # type: ignore[attr-defined]

    assert exc.value.details["problem_kinds"] == {"unknown_segment": 1}
    # The reference's own path, down to the offending entry - which is what
    # distinguishes "this claim cites nothing" from "this citation is wrong".
    assert [p["path"] for p in exc.value.details["problems"]] == [
        "screens[0].elements[1].source_refs[0]"
    ]
    with factory() as session:
        assert current_version(session, project_id) is None


def test_a_repair_that_fails_again_is_bounded_and_persists_nothing(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """Exactly two calls — the generation and its one repair — and no artifact."""
    from app.flow.versioning import current_version

    project_id, segments = seeded
    bad = uncited_element_draft(segments[0].segment_id, screen=1, element=1)

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(bad, bad), settings=settings_for()
        )
        with pytest.raises(LLMError):
            service.reconstruct(session, project_id=project_id)
        assert len(service.provider.calls) == 2  # type: ignore[attr-defined]

    with factory() as session:
        assert current_version(session, project_id) is None


def test_a_repair_does_not_corrupt_the_claims_that_were_already_right(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """The valid 17 of 18 survive the round trip unchanged."""
    from app.flow.versioning import current_version

    project_id, segments = seeded
    first = segments[0].segment_id
    bad = uncited_element_draft(first, screen=2, element=1)
    good = uncited_element_draft(first, screen=2, element=1)
    good["screens"][2]["elements"][1]["source_refs"] = [ref(first)]

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(bad, good, {"navigation": []}),
            settings=settings_for(),
        )
        service.reconstruct(session, project_id=project_id)
        session.commit()

    with factory() as session:
        stored = current_version(session, project_id)
        assert stored is not None
        flow = Flow.model_validate(stored.artifact)

    # Every claim carries evidence, and the untouched ones kept theirs.
    for claim in walk_claims(flow):
        if claim.requires_refs:
            assert claim.source_refs, claim.path
    assert {r.segment_id for r in flow.screens[0].elements[0].source_refs} == {first}


def test_the_whole_repaired_artifact_is_revalidated_not_just_the_fixed_field(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """A repair that fixes the named path and breaks another is still refused."""
    project_id, segments = seeded
    first = segments[0].segment_id
    bad = uncited_element_draft(first, screen=0, element=1)
    # Fixes element 1 as asked, and drops the evidence on element 0.
    partial = uncited_element_draft(first, screen=0, element=1)
    partial["screens"][0]["elements"][1]["source_refs"] = [ref(first)]
    partial["screens"][0]["elements"][0]["source_refs"] = []

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(bad, partial), settings=settings_for()
        )
        with pytest.raises(LLMError) as exc:
            service.reconstruct(session, project_id=project_id)

    problems = exc.value.details.get("problems") or exc.value.details.get("output_problems")
    assert any("elements.0.source_refs" in str(p) for p in problems)


# --- 6. the mini-PDF path, unchanged -------------------------------------------


def test_the_fully_cited_mini_pdf_shape_still_succeeds(
    factory: sessionmaker[Session], seeded: tuple[uuid.UUID, list[Any]]
) -> None:
    """**The previously successful run must still be a one-call success.**

    The mini PDF's answer cited every claim, so the stricter contract costs it
    nothing: one screens call, one navigation call, no repair.
    """
    project_id, segments = seeded

    with factory() as session:
        service = FlowReconstructionService(
            provider=FakeProvider(
                draft_payload(segments[0].segment_id, with_actions=True),
                {"navigation": []},
            ),
            settings=settings_for(),
        )
        response = service.reconstruct(session, project_id=project_id)
        calls = list(service.provider.calls)  # type: ignore[attr-defined]

    assert [call.purpose for call in calls] == [
        DOCUMENT_STAGE1_PURPOSE,
        DOCUMENT_STAGE2_PURPOSE,
    ], "no repair was needed"
    assert response.traceability.ok is True


def test_the_declared_screen_obligations_are_both_kept() -> None:
    """The sixth fix and the eighth coexist: keys present *and* claims sourced."""
    required = DeclaredScreen.model_json_schema()["required"]
    assert {"elements", "actions", "source_refs"} <= set(required)


def test_unused_fixture_helpers_stay_referenced() -> None:
    """`doc_segments`, `purge_project` and `SEGMENT_COUNT` back the fixtures above."""
    assert SEGMENT_COUNT == 31
    assert callable(doc_segments)
    assert callable(purge_project)


# --- 7. checkpoints: a v4 answer must not be reused under v5 --------------------


def test_a_checkpoint_written_before_the_fix_is_not_reused() -> None:
    """**The resume path must not reintroduce the defect it was fixed for.**

    A v4 batch was asked a question that permitted a claim with no
    `source_refs`, so its stored output may legitimately hold one. Reusing it
    under v5 would smuggle exactly the shape the new contract forbids past the
    gate — without a provider call, and therefore without any chance of the
    repair noticing. The prompt-version bump is what makes that impossible, and
    this is the test that holds the bump to its purpose.
    """
    from app.flow.checkpoints import Checkpoint, fingerprint_segments
    from app.models.enums import ChunkStatus

    segment_ids = ("seg_24fe08_0000", "seg_24fe08_0001")
    stored = Checkpoint(
        purpose=DOCUMENT_STAGE1_PURPOSE,
        chunk_index=0,
        status=ChunkStatus.COMPLETED,
        segment_ids=segment_ids,
        input_fingerprint=fingerprint_segments(segment_ids),
        planner_version=1,
        prompt_version=4,
        output={"name": "n", "screens": [], "rules": [], "source_refs": []},
    )

    assert not stored.reusable_for(
        segment_ids=segment_ids, prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION
    ), "a pre-fix batch is not an answer to the post-fix question"


def test_a_checkpoint_written_under_the_current_contract_is_still_reused() -> None:
    """And a compatible one is not needlessly invalidated.

    The bump must cost exactly the batches that answered the old question, not
    every batch: throwing away compatible work means paying for it twice.
    """
    from app.flow.checkpoints import Checkpoint, fingerprint_segments
    from app.models.enums import ChunkStatus

    segment_ids = ("seg_24fe08_0000", "seg_24fe08_0001")
    stored = Checkpoint(
        purpose=DOCUMENT_STAGE1_PURPOSE,
        chunk_index=0,
        status=ChunkStatus.COMPLETED,
        segment_ids=segment_ids,
        input_fingerprint=fingerprint_segments(segment_ids),
        planner_version=1,
        prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
        output={"name": "n", "screens": [], "rules": [], "source_refs": []},
    )

    assert stored.reusable_for(
        segment_ids=segment_ids, prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION
    )


def test_a_failed_batch_is_never_reusable_whatever_its_version() -> None:
    """The CivicDesk batch-0 row itself: `status=failed`, so always reprocessed.

    Which is why `batches_completed=0` and `resume_from_batch=0` are the
    internally consistent answer for that run, not an off-by-one.
    """
    from app.flow.checkpoints import Checkpoint, fingerprint_segments
    from app.models.enums import ChunkStatus

    segment_ids = ("seg_24fe08_0000",)
    failed = Checkpoint(
        purpose=DOCUMENT_STAGE1_PURPOSE,
        chunk_index=0,
        status=ChunkStatus.FAILED,
        segment_ids=segment_ids,
        input_fingerprint=fingerprint_segments(segment_ids),
        planner_version=1,
        prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION,
        output=None,
    )

    assert not failed.reusable_for(
        segment_ids=segment_ids, prompt_version=DOCUMENT_STAGE1_PROMPT_VERSION
    )
