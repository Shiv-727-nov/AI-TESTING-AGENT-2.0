"""Observed screen identity: URL variants are one screen (M3 walkthrough).

The failure this module exists for. A site served at both `/` and
`/index.html` was recorded twice - the *same* page, the same controls - and the
reconstructed flow represented it once, which is correct. The completeness
guard then reported four impossible problems:

    the control 'Next' (button) on screen 'home' has no element of its own
    the control 'Previous' (button) on screen 'home' has no element of its own
    the control 'Next' (button) on screen 'index.html' has no element of its own
    the control 'Previous' (button) on screen 'index.html' has no element of its own

`ControlIdentity` is keyed by `screen_key`, so a page reachable under two keys
turns every control on it into two identities, and `check_control_coverage`
requires an element *of its own* for each. No flow could satisfy that without
declaring a screen the application does not have.

`canonical_screen_key` folds the one URL variant the recorder's own
normalisation did not: the default document. The tests here are written against
the *invariant* rather than against Previous and Next, because the invariant is
what makes the next site work:

    a page recorded under several URL variants is one observed screen, its
    evidence is the union of what those observations cited, and nothing is
    dropped.

No provider, no browser, no database. The capture is built as a dict and driven
through the real `WalkthroughAdapter`, so the metadata under test is the
metadata ingestion actually writes.
"""

import json
import uuid
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import CompletenessError
from app.flow.completeness import (
    CompletenessKind,
    SourceEvidence,
    canonical_screen_key,
    check_control_coverage,
    check_interaction_coverage,
)
from app.flow.service import STAGE1_PURPOSE, STAGE1_REPAIR_PURPOSE, FlowReconstructionService
from app.flow.staged import FlowDraft
from app.ingestion.base import RawInput
from app.ingestion.registry import default_registry
from app.ingestion.service import IngestionService
from app.ingestion.walkthrough import screen_key_for
from app.models.artifact import FlowVersion as FlowVersionRow
from app.schemas.flow import Flow
from app.schemas.source import SourceSegment
from tests.fakes import FakeProvider
from tests.test_flow_service import versions_of

#: Default documents a server conventionally serves for a directory. The point
#: of parameterising is that the rule is about the *class*, not about one site.
DEFAULT_DOCUMENTS = [
    "index.html",
    "index.htm",
    "index.php",
    "index.jsp",
    "index.asp",
    "index.aspx",
    "default.html",
    "default.aspx",
    "index",
]


def observation_segments(capture: dict[str, Any]) -> list[SourceSegment]:
    """A capture, through the real adapter, as persisted segments would read."""
    raw = RawInput(
        name="capture.walkthrough.json",
        content=json.dumps(capture).encode("utf-8"),
        declared_type=None,
    )
    document = default_registry().select(raw).normalize(raw)
    return [
        SourceSegment.model_validate(
            {
                "segment_id": f"seg_cap001_{index:04d}",
                "text": block.text,
                "source_type": "html",
                "ordinal": index,
                "metadata": block.metadata,
            }
        )
        for index, block in enumerate(document.blocks)
    ]


def screen(index: int, url: str, *, controls: list[tuple[str, str]], title: str = "Page") -> dict:
    return {
        "index": index,
        "kind": "screen",
        "url": url,
        "screen_key": screen_key_for(url),
        "title": title,
        "headings": [title],
        "controls": [{"role": role, "name": name} for role, name in controls],
    }


def action(index: int, url: str, *, role: str, name: str, verb: str = "click") -> dict:
    return {
        "index": index,
        "kind": "action",
        "url": url,
        "screen_key": screen_key_for(url),
        "action": verb,
        "target": {"role": role, "name": name, "selector": "button"},
    }


def capture_of(*observations: dict) -> dict[str, Any]:
    return {
        "capture_version": 1,
        "start_url": observations[0]["url"],
        "observations": list(observations),
    }


def ref(segment_id: str, confidence: str = "explicit", reason: str | None = None) -> dict:
    payload: dict[str, Any] = {"segment_id": segment_id, "confidence": confidence}
    if reason is not None:
        payload["inference_reason"] = reason
    return payload


def flow_of(screens: list[dict], *, refs: list[dict]) -> Flow:
    return Flow.model_validate(
        {"schema_version": 1, "name": "App", "source_refs": refs, "screens": screens}
    )


def element(element_id: str, label: str, *, refs: list[dict], kind: str = "button") -> dict:
    return {
        "element_id": element_id,
        "label": label,
        "element_type": kind,
        "source_refs": refs,
    }


# --- 1 & 2. the reported failure, and the same shape with other names ---------


@pytest.mark.parametrize("default_document", DEFAULT_DOCUMENTS)
@pytest.mark.parametrize(
    ("first_control", "second_control"),
    [
        ("Next", "Previous"),
        ("Forward", "Back"),
        ("Siguiente", "Anterior"),
        ("→", "←"),
        ("Page 2", "Page 1"),
    ],
)
def test_a_page_served_under_two_urls_is_one_observed_screen(
    default_document: str, first_control: str, second_control: str
) -> None:
    """The invariant, over every default document and any control names.

    Parameterised deliberately: the bug was reported as Previous/Next on an
    `index.html` site, and a fix that only worked for those words would be a
    fix for one screenshot.
    """
    controls = [("button", first_control), ("button", second_control)]
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/", controls=controls),
            screen(1, f"http://site.test/{default_document}", controls=controls),
        )
    )

    evidence = SourceEvidence.from_segments(segments)

    assert list(evidence.screens) == ["home"], "one page, one observed screen"
    assert {identity.name for identity in evidence.controls} == {
        first_control,
        second_control,
    }
    assert {identity.screen_key for identity in evidence.controls} == {"home"}


@pytest.mark.parametrize("default_document", DEFAULT_DOCUMENTS)
def test_the_reported_failure_no_longer_occurs(default_document: str) -> None:
    """End to end at the layer that failed: a one-screen flow is accepted."""
    controls = [("button", "Next"), ("button", "Previous")]
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/", controls=controls),
            action(1, "http://site.test/", role="button", name="Next"),
            screen(2, f"http://site.test/{default_document}", controls=controls),
        )
    )
    evidence = SourceEvidence.from_segments(segments)
    refs = [ref("seg_cap001_0000")]
    flow = flow_of(
        [
            {
                "screen_id": "catalogue",
                "name": "Catalogue",
                "source_refs": refs,
                "elements": [
                    element("next", "Next", refs=refs),
                    element("previous", "Previous", refs=refs),
                ],
                "actions": [
                    {
                        "action_id": "go-next",
                        "description": "Open the next page",
                        "element_id": "next",
                        "source_refs": [ref("seg_cap001_0001")],
                    }
                ],
            }
        ],
        refs=refs,
    )

    assert check_control_coverage(flow.screens, evidence) == []
    assert check_interaction_coverage(flow.screens, evidence) == []


# --- 3. several controls on one screen, each with its own citation -------------


def test_each_control_still_needs_its_own_element() -> None:
    """The guard is not weakened: two controls may not share one element."""
    segments = observation_segments(
        capture_of(
            screen(
                0,
                "http://site.test/",
                controls=[("button", "Next"), ("button", "Previous")],
            )
        )
    )
    evidence = SourceEvidence.from_segments(segments)
    refs = [ref("seg_cap001_0000")]
    flow = flow_of(
        [
            {
                "screen_id": "catalogue",
                "name": "Catalogue",
                "source_refs": refs,
                "elements": [element("only", "Next", refs=refs)],
            }
        ],
        refs=refs,
    )

    problems = check_control_coverage(flow.screens, evidence)

    assert len(problems) == 1
    assert problems[0].kind is CompletenessKind.UNREPRESENTED_CONTROL
    assert problems[0].segment_ids == ("seg_cap001_0000",), "the diagnostic cites evidence"


def test_separate_citations_satisfy_separate_controls() -> None:
    """Elements citing different observations are matched independently."""
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/", controls=[("button", "Next")]),
            screen(1, "http://site.test/page-2", controls=[("button", "Previous")]),
        )
    )
    evidence = SourceEvidence.from_segments(segments)
    first = [ref("seg_cap001_0000")]
    second = [ref("seg_cap001_0001")]
    flow = flow_of(
        [
            {
                "screen_id": "one",
                "name": "One",
                "source_refs": first,
                "elements": [element("next", "Next", refs=first)],
            },
            {
                "screen_id": "two",
                "name": "Two",
                "source_refs": second,
                "elements": [element("prev", "Previous", refs=second)],
            },
        ],
        refs=first,
    )

    assert check_control_coverage(flow.screens, evidence) == []


# --- 4. the same label on genuinely different screens -------------------------


def test_the_same_label_on_two_real_screens_stays_two_controls() -> None:
    """Folding must not merge screens that are actually different.

    `/` and `/settings` are different pages that both have a "Save" button.
    Each owes an element of its own, and a flow with one element for both is
    still reported - which is the false-negative this fix must not introduce.
    """
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/", controls=[("button", "Save")]),
            screen(1, "http://site.test/settings", controls=[("button", "Save")]),
        )
    )
    evidence = SourceEvidence.from_segments(segments)

    assert {identity.screen_key for identity in evidence.controls} == {"home", "settings"}
    assert len(evidence.controls) == 2

    shared = [ref("seg_cap001_0000"), ref("seg_cap001_0001")]
    flow = flow_of(
        [
            {
                "screen_id": "only",
                "name": "Only",
                "source_refs": shared,
                "elements": [element("save", "Save", refs=shared)],
            }
        ],
        refs=shared,
    )

    assert len(check_control_coverage(flow.screens, evidence)) == 1, (
        "one element cannot represent a control on each of two screens"
    )


@pytest.mark.parametrize(
    ("left", "right"),
    [
        ("http://site.test/docs", "http://site.test/docs/index.html"),
        ("http://site.test/docs/", "http://site.test/docs/index.htm"),
        ("http://site.test/a/b", "http://site.test/a/b/index.php"),
    ],
)
def test_a_nested_default_document_folds_onto_its_directory(left: str, right: str) -> None:
    segments = observation_segments(
        capture_of(
            screen(0, left, controls=[("link", "Guide")]),
            screen(1, right, controls=[("link", "Guide")]),
        )
    )

    evidence = SourceEvidence.from_segments(segments)

    assert len(evidence.screens) == 1, list(evidence.screens)
    assert len(evidence.controls) == 1


def test_a_path_that_merely_contains_index_is_untouched() -> None:
    """`/search-index` is a page, not a default document."""
    assert canonical_screen_key("search-index") == "search-index"
    assert canonical_screen_key("docs/indexing") == "docs/indexing"


# --- 5. duplicate observations, deduplicated safely ---------------------------


def test_repeat_visits_union_their_evidence_rather_than_multiplying_controls() -> None:
    """Three visits to one page are one screen with three citable segments."""
    controls = [("textbox", "Email"), ("button", "Log in")]
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/", controls=controls),
            screen(1, "http://site.test/index.html", controls=controls),
            screen(2, "http://site.test/", controls=controls),
        )
    )

    evidence = SourceEvidence.from_segments(segments)

    assert len(evidence.controls) == 2
    assert evidence.screens["home"] == frozenset(
        {"seg_cap001_0000", "seg_cap001_0001", "seg_cap001_0002"}
    )
    for identity, cited in evidence.controls.items():
        assert len(cited) == 3, f"{identity} lost evidence"


def test_any_one_of_a_controls_observations_may_be_cited() -> None:
    """Citing the second visit is as good as citing the first."""
    controls = [("button", "Next")]
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/", controls=controls),
            screen(1, "http://site.test/index.html", controls=controls),
        )
    )
    evidence = SourceEvidence.from_segments(segments)
    later = [ref("seg_cap001_0001")]
    flow = flow_of(
        [
            {
                "screen_id": "one",
                "name": "One",
                "source_refs": later,
                "elements": [element("next", "Next", refs=later)],
            }
        ],
        refs=later,
    )

    assert check_control_coverage(flow.screens, evidence) == []


# --- 6. citations that do not resolve ----------------------------------------


def test_an_element_citing_an_unrelated_segment_represents_nothing() -> None:
    """Coverage is established by citation, so a wrong citation fails."""
    segments = observation_segments(
        capture_of(screen(0, "http://site.test/", controls=[("button", "Next")]))
    )
    evidence = SourceEvidence.from_segments(segments)
    elsewhere = [ref("seg_other0_0099")]
    flow = flow_of(
        [
            {
                "screen_id": "one",
                "name": "One",
                "source_refs": elsewhere,
                "elements": [element("next", "Next", refs=elsewhere)],
            }
        ],
        refs=elsewhere,
    )

    problems = check_control_coverage(flow.screens, evidence)

    assert len(problems) == 1
    assert "no element of its own" in problems[0].detail


# --- 7 & 8. partial evidence, and observed versus inferred --------------------


def test_a_control_with_no_recorded_locator_still_owes_only_an_element() -> None:
    """The guard asks for representation, never for a selector.

    The recorder reports role and accessible name and deliberately never a CSS
    path, so demanding a locator would be demanding something the source never
    recorded.
    """
    capture = capture_of(screen(0, "http://site.test/", controls=[("button", "Next")]))
    # A target with no selector at all: the adapter keeps role and name.
    capture["observations"].append(
        {
            "index": 1,
            "kind": "action",
            "url": "http://site.test/",
            "screen_key": "home",
            "action": "click",
            "target": {"role": "button", "name": "Next"},
        }
    )
    segments = observation_segments(capture)
    evidence = SourceEvidence.from_segments(segments)
    refs = [ref("seg_cap001_0000")]
    flow = flow_of(
        [
            {
                "screen_id": "one",
                "name": "One",
                "source_refs": refs,
                "elements": [element("next", "Next", refs=refs)],
                "actions": [
                    {
                        "action_id": "next",
                        "description": "Go to the next page",
                        "element_id": "next",
                        "source_refs": [ref("seg_cap001_0001")],
                    }
                ],
            }
        ],
        refs=refs,
    )

    assert check_control_coverage(flow.screens, evidence) == []
    assert check_interaction_coverage(flow.screens, evidence) == []


def test_an_inferred_citation_still_represents_its_control() -> None:
    """The schema's own confidence marking is preserved, not second-guessed.

    Coverage asks which segments an element cites; whether the model marked a
    citation `inferred` is a traceability concern, and conflating the two would
    make an honestly-marked inference fail a completeness rule.
    """
    segments = observation_segments(
        capture_of(screen(0, "http://site.test/", controls=[("button", "Next")]))
    )
    evidence = SourceEvidence.from_segments(segments)
    inferred = [ref("seg_cap001_0000", "inferred", "the control list implies a pager")]
    flow = flow_of(
        [
            {
                "screen_id": "one",
                "name": "One",
                "source_refs": inferred,
                "elements": [element("next", "Next", refs=inferred)],
            }
        ],
        refs=inferred,
    )

    assert check_control_coverage(flow.screens, evidence) == []
    assert flow.screens[0].elements[0].source_refs[0].confidence.value == "inferred"


# --- 9. multi-screen navigation and state changes -----------------------------


def test_navigation_between_folded_and_real_screens_is_preserved() -> None:
    """Folding the key must not lose a recorded transition."""
    capture = capture_of(
        screen(0, "http://site.test/index.html", controls=[("button", "Next")]),
        action(1, "http://site.test/index.html", role="button", name="Next"),
    )
    capture["observations"].append(
        {
            "index": 2,
            "kind": "navigation",
            "from_url": "http://site.test/index.html",
            "to_url": "http://site.test/page-2",
            "from_screen_key": "index.html",
            "to_screen_key": "page-2",
            "trigger_index": 1,
        }
    )
    segments = observation_segments(capture)

    evidence = SourceEvidence.from_segments(segments)

    assert evidence.navigations, "the transition survived"
    assert list(evidence.navigations.values()) == ["seg_cap001_0001"], "trigger resolved"


def test_a_query_string_is_still_the_same_screen() -> None:
    """Already handled by the recorder's normalisation; pinned as an invariant."""
    segments = observation_segments(
        capture_of(
            screen(0, "http://site.test/list?page=1", controls=[("button", "Next")]),
            screen(1, "http://site.test/list?page=2", controls=[("button", "Next")]),
        )
    )

    evidence = SourceEvidence.from_segments(segments)

    assert list(evidence.screens) == ["list"]
    assert len(evidence.controls) == 1


# --- 11. malformed and partial observations ----------------------------------


@pytest.mark.parametrize(
    "broken",
    [
        {"index": 9, "kind": "screen", "url": "http://site.test/x"},
        {"index": 9, "kind": "screen", "url": "http://site.test/x", "screen_key": ""},
        {"index": 9, "kind": "unknown-kind", "url": "http://site.test/x", "screen_key": "x"},
    ],
)
def test_a_malformed_observation_makes_no_demand_and_does_not_raise(
    broken: dict[str, Any],
) -> None:
    """Evidence is an observation about the source, so what it cannot read it
    must simply not demand - never raise, and never invent a control."""
    good = screen(0, "http://site.test/", controls=[("button", "Next")])
    segments = [
        SourceSegment.model_validate(
            {
                "segment_id": f"seg_cap001_{index:04d}",
                "text": "observed",
                "source_type": "html",
                "ordinal": index,
                "metadata": metadata,
            }
        )
        for index, metadata in enumerate(
            [
                {
                    "input_format": "walkthrough",
                    "observation_kind": "screen",
                    "observation_index": 0,
                    "url": good["url"],
                    "screen_key": "home",
                    "controls": good["controls"],
                },
                {"input_format": "walkthrough", **broken},
            ]
        )
    ]

    evidence = SourceEvidence.from_segments(segments)

    assert len(evidence.controls) == 1
    assert list(evidence.screens) == ["home"]


def test_a_control_entry_missing_its_name_is_refused_at_parse() -> None:
    """Stronger than ignoring it: the capture contract requires both halves.

    A control with a role and no accessible name is not a control this pipeline
    can represent or cite, so `WalkthroughCapture` refuses the file rather than
    ingesting a partial observation that would later look like a missing
    element. The segment-level resilience case is covered above, where metadata
    reaches `SourceEvidence` without passing the capture schema.
    """
    from app.core.errors import AppError

    with pytest.raises((AppError, ValueError)) as exc:
        observation_segments(
            capture_of(
                {
                    "index": 0,
                    "kind": "screen",
                    "url": "http://site.test/",
                    "screen_key": "home",
                    "title": "Page",
                    "headings": ["Page"],
                    "controls": [{"role": "button"}],
                }
            )
        )

    assert "does not match the expected shape" in str(exc.value)


# --- the normaliser's own contract -------------------------------------------


@pytest.mark.parametrize(
    ("key", "expected"),
    [
        ("home", "home"),
        ("index.html", "home"),
        ("INDEX.HTML", "home"),
        ("docs/index.html", "docs"),
        ("a/b/index.htm", "a/b"),
        ("default.aspx", "home"),
        ("users/{id}/edit", "users/{id}/edit"),
        ("search-index", "search-index"),
        ("", "home"),
    ],
)
def test_canonical_screen_key_contract(key: str, expected: str) -> None:
    assert canonical_screen_key(key) == expected


def test_canonical_screen_key_is_idempotent() -> None:
    """Applied at two read points, so applying it twice must not drift."""
    for key in ["home", "index.html", "docs/index.html", "users/{id}/edit", "a/b/index.htm"]:
        once = canonical_screen_key(key)
        assert canonical_screen_key(once) == once, key


# --- integration: the whole processing path, with a fake provider --------------
#
# The unit tests above pin the layer the root cause was in. These drive the real
# path - ingestion, segmentation, persistence, staged reconstruction,
# completeness, traceability, persistence of the version - so a future change
# that reintroduces the fault anywhere along it fails here too.
#
# `FakeProvider` throughout: no provider call, no browser, no network.


def seed_capture(session: Session, project_id: uuid.UUID, capture: dict[str, Any]) -> list[str]:
    """Ingest a capture through the real service and return its segment IDs."""
    raw = RawInput(
        name="capture.walkthrough.json",
        content=json.dumps(capture).encode("utf-8"),
        declared_type=None,
    )
    result = IngestionService().ingest(session, project_id=project_id, raw=raw)
    return list(result.segment_ids)


def duplicate_url_capture() -> dict[str, Any]:
    """The reported shape: one page served at `/` and at `/index.html`."""
    controls = [("button", "Next"), ("button", "Previous")]
    return capture_of(
        screen(0, "http://site.test/", controls=controls, title="Catalogue"),
        action(1, "http://site.test/", role="button", name="Next"),
        screen(2, "http://site.test/index.html", controls=controls, title="Catalogue"),
    )


def staged_flow_responses(segment_ids: list[str]) -> list[Any]:
    """A stage-1 draft, its stage-1b actions and a stage-2 plan for the capture.

    Written against the folded evidence: one screen, two elements, one action.
    Cites the real persisted IDs, so traceability is satisfied by evidence
    rather than by a forgiving fixture.
    """
    screen_ref = [{"segment_id": segment_ids[0], "confidence": "explicit"}]
    action_ref = [{"segment_id": segment_ids[1], "confidence": "explicit"}]
    draft = {
        "schema_version": 1,
        "name": "Catalogue",
        "source_refs": screen_ref,
        "screens": [
            {
                "screen_id": "catalogue",
                "name": "Catalogue",
                "source_refs": screen_ref,
                "elements": [
                    {
                        "element_id": "next",
                        "label": "Next",
                        "element_type": "button",
                        "source_refs": screen_ref,
                    },
                    {
                        "element_id": "previous",
                        "label": "Previous",
                        "element_type": "button",
                        "source_refs": screen_ref,
                    },
                ],
                "actions": [],
            }
        ],
    }
    actions = {
        "actions": [
            {
                "action_id": "go-next",
                "description": "Open the next page of the catalogue",
                "element_id": "next",
                "source_refs": action_ref,
            }
        ]
    }
    return [FlowDraft.model_validate(draft), actions, {"navigation": []}]


def test_the_duplicate_url_capture_reconstructs_end_to_end(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The reported failure, through the real pipeline.

    Before the fold this run could not succeed at any provider quality: the
    `index.html` copies of both controls had no element of their own and no
    flow could have given them one.
    """
    segment_ids = seed_capture(db_session, project_id, duplicate_url_capture())
    provider = FakeProvider(*staged_flow_responses(segment_ids))
    service = FlowReconstructionService(
        provider=provider,
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.status.value == "succeeded"
    assert response.traceability.ok is True
    stored = db_session.get(FlowVersionRow, response.flow_version.id)
    assert stored is not None
    flow = Flow.model_validate(stored.artifact)
    assert [element.label for element in flow.screens[0].elements] == ["Next", "Previous"]


def test_both_url_observations_remain_citable_after_the_fold(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Nothing is discarded: the second observation is still evidence.

    The fold unions the two observations' segment IDs, so a flow may cite
    either one. This cites the *second* - the `index.html` visit - which under
    the old keying was the copy that could never be represented.
    """
    segment_ids = seed_capture(db_session, project_id, duplicate_url_capture())
    responses = staged_flow_responses(segment_ids)
    later = [{"segment_id": segment_ids[2], "confidence": "explicit"}]
    draft = responses[0].model_dump()
    draft["screens"][0]["source_refs"] = later
    for declared in draft["screens"][0]["elements"]:
        declared["source_refs"] = later
    responses[0] = FlowDraft.model_validate(draft)

    service = FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )
    response = service.reconstruct(db_session, project_id=project_id)

    assert response.status.value == "succeeded"
    assert response.traceability.ok is True


def test_an_omitted_control_is_still_rejected_end_to_end(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """The guard is not weakened by the fold.

    A draft that declares one element for two recorded controls is refused,
    with a diagnostic naming the screen and the evidence - which is what the
    guard is for.
    """
    segment_ids = seed_capture(db_session, project_id, duplicate_url_capture())
    responses = staged_flow_responses(segment_ids)
    draft = responses[0].model_dump()
    draft["screens"][0]["elements"] = draft["screens"][0]["elements"][:1]
    responses[0] = FlowDraft.model_validate(draft)

    service = FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )

    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    details = exc.value.to_dict()["details"]
    assert details["problem_kinds"].get("unrepresented_control") == 1
    assert versions_of(db_session, project_id) == [], "nothing is persisted"


def test_the_omission_diagnostic_names_the_screen_and_its_evidence(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Actionable: which screen, which control, which segments."""
    segment_ids = seed_capture(db_session, project_id, duplicate_url_capture())
    responses = staged_flow_responses(segment_ids)
    draft = responses[0].model_dump()
    draft["screens"][0]["elements"] = draft["screens"][0]["elements"][:1]
    responses[0] = FlowDraft.model_validate(draft)

    service = FlowReconstructionService(
        provider=FakeProvider(*responses),
        settings=Settings(_env_file=None, flow_repair_attempts=0),
    )
    with pytest.raises(CompletenessError) as exc:
        service.reconstruct(db_session, project_id=project_id)

    problem = exc.value.to_dict()["details"]["problems"][0]
    assert problem["screen_key"] == "home"
    assert problem["segment_ids"], "the diagnostic cites the evidence"
    assert set(problem["segment_ids"]) <= set(segment_ids)


def test_a_repair_recovers_an_omitted_control_within_the_bound(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Recovery uses the existing bounded repair, and stays bounded.

    One repair is allowed, the first draft omits a control, the second is
    complete, and the run persists one version from exactly two stage-1 calls.
    """
    segment_ids = seed_capture(db_session, project_id, duplicate_url_capture())
    complete = staged_flow_responses(segment_ids)
    short = complete[0].model_dump()
    short["screens"][0]["elements"] = short["screens"][0]["elements"][:1]

    provider = FakeProvider(FlowDraft.model_validate(short), *complete)
    service = FlowReconstructionService(
        provider=provider,
        settings=Settings(_env_file=None, flow_repair_attempts=1),
    )

    response = service.reconstruct(db_session, project_id=project_id)

    assert response.status.value == "succeeded"
    purposes = [call.purpose for call in provider.calls]
    assert purposes[0] == STAGE1_PURPOSE
    assert purposes[1] == STAGE1_REPAIR_PURPOSE
    assert len(versions_of(db_session, project_id)) == 1


def test_a_repair_that_keeps_omitting_terminates(
    db_session: Session, project_id: uuid.UUID
) -> None:
    """Bounded: the same invalid draft twice ends the run, it does not loop."""
    segment_ids = seed_capture(db_session, project_id, duplicate_url_capture())
    complete = staged_flow_responses(segment_ids)
    short = complete[0].model_dump()
    short["screens"][0]["elements"] = short["screens"][0]["elements"][:1]
    broken = FlowDraft.model_validate(short)

    provider = FakeProvider(broken, broken, broken, broken)
    service = FlowReconstructionService(
        provider=provider,
        settings=Settings(_env_file=None, flow_repair_attempts=1),
    )

    with pytest.raises(CompletenessError):
        service.reconstruct(db_session, project_id=project_id)

    assert provider.call_count == 2, "one attempt plus one repair, then stop"
    assert versions_of(db_session, project_id) == []
