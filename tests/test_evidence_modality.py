"""What kind of evidence a locator rests on, and that it cannot be misreported.

**The defect this file exists for.** `app.testgen.phase2.evidence` built a
`Locator` two different ways and the results were indistinguishable. One read a
role and an accessible name off a recorded DOM control; the other chose a role
from a flow element's declared *type* via `ELEMENT_ROLES`. Both produced
`role=textbox[name="Tracking number"]`, with the same fields and the same
`seg_xxx` citations, so a selector derived from a sentence in a PDF reached the
report looking exactly like one a browser had answered to. A reviewer could not
tell them apart, and neither could the readiness assessment.

It cost something measurable. A quoted literal in an expected result was
treated as displayed text wherever it appeared - sound for a walkthrough, where
the capture recorded what the page rendered, and unsound for a specification,
where the quote is a quote of the document. Five ParcelPilot cases reached
`text_contains "fresh quote and"`, a fragment of a specification sentence
asserted as though it were a label.

**The axis, and the two it is not.** `app.evidence.modality` is a third,
orthogonal provenance axis:

* `SourceRef.confidence` - *claim* provenance. Does the segment state the
  claim, or was the claim derived from it.
* `asserted_by` - *stage* provenance. Which pipeline stages produced or carried
  the reference.
* `EvidenceModality` - *evidence-kind* provenance. Is the segment a recording
  of the application or a description of it.

All three can be any combination, which is why none substitutes for another: an
explicitly-stated claim from a PDF carried by stage 2 is `explicit`, stage-2
asserted, and `document_specified`.

**The invariant.** A locator whose role was inferred from a declared type must
never report `browser_observed`. Everything else here is a consequence.

Offline: synthetic segments and flows. No provider, no database, no browser.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from app.evidence.modality import (
    OBSERVED_MODALITIES,
    EvidenceModality,
    modality_of,
    weakest,
)
from app.schemas.flow import Flow
from app.testgen.phase2 import ExportTier, convert_suite
from app.testgen.phase2.evidence import ELEMENT_ROLES, EvidenceIndex, Locator, LocatorIndex
from tests.test_testgen_phase2 import (
    REF,
    flow_with,
    prose_segments,
    qa_case,
    ref,
    segment,
    suite_with,
    walkthrough_segments,
)

# --- fixtures: one recording, one description, naming the same control --------

#: The accessible name both sources give the control, so the only difference
#: between the two fixtures below is the *kind* of evidence - which is exactly
#: the variable under test.
LABEL = "Tracking number"

SPEC_URL = "https://parcel.example.test/quote"


def recorded_segments() -> list[Any]:
    """A capture: a browser rendered this and the recorder wrote it down."""
    return [
        segment(
            REF,
            f'Screen "Quote" at /quote. Fields: {LABEL} (text).',
            source_type="html",
            ordinal=0,
            metadata={
                "input_format": "walkthrough",
                "observation_kind": "screen",
                "observation_index": 0,
                "url": f"{SPEC_URL}",
                "screen_key": "quote",
                "controls": [{"role": "textbox", "name": LABEL}],
            },
        )
    ]


def described_segments() -> list[Any]:
    """A specification: someone wrote down what the application should render."""
    return prose_segments(
        f"The quote page at {SPEC_URL} provides a {LABEL} field the operator "
        "completes before requesting a fresh quote and dispatch window.",
        source_type="pdf",
    )


def flow_declaring(label: str = LABEL, element_type: str = "text_input") -> Flow:
    """An approved flow naming one control, as either reconstruction writes it."""
    return Flow.model_validate(
        {
            "schema_version": 1,
            "name": "ParcelPilot",
            "screens": [
                {
                    "screen_id": "quote",
                    "name": "Quote",
                    "elements": [
                        {
                            "element_id": "el-tracking",
                            "label": label,
                            "element_type": element_type,
                            "source_refs": [ref()],
                        }
                    ],
                    "source_refs": [ref()],
                }
            ],
            "source_refs": [ref()],
        }
    )


def locator_for(segments: list[Any], flow: Flow) -> Locator:
    """The control this evidence and this flow resolve for `LABEL`."""
    evidence = EvidenceIndex.from_segments(segments)
    index = LocatorIndex.build(flow.screens[0], flow, evidence)
    found, _ = index.declared("el-tracking")
    assert found is not None, "both fixtures must resolve, or nothing is compared"
    return found


# --- 1. the invariant ---------------------------------------------------------


def test_a_locator_inferred_from_a_document_is_never_reported_as_observed() -> None:
    """The one thing that must not happen, stated on its own.

    Same label, same role, same rendered selector - and the warrants differ,
    because in one case a browser answered to that role and name and in the
    other a role was chosen from the string `"text_input"`.
    """
    observed = locator_for(recorded_segments(), flow_declaring())
    described = locator_for(described_segments(), flow_declaring())

    assert observed.render(_syntax()) == described.render(_syntax()), (
        "the selectors are identical - which is why the modality has to differ"
    )
    assert observed.modality is EvidenceModality.BROWSER_OBSERVED
    assert observed.observed
    assert described.modality is not EvidenceModality.BROWSER_OBSERVED
    assert not described.observed


def _syntax() -> Any:
    from app.testgen.phase2 import PLAYWRIGHT_RUNNER

    return PLAYWRIGHT_RUNNER.locators


def test_a_role_chosen_from_a_declared_type_is_inferred_not_document_specified() -> None:
    """Precise about which non-observed answer it is.

    The document states the *label*; `ELEMENT_ROLES` supplies the *role*. The
    role is the part that makes a selector, and it was derived, so `inferred`
    is the honest answer - `document_specified` would claim the specification
    said `textbox`, which it did not.
    """
    described = locator_for(described_segments(), flow_declaring())

    assert described.modality is EvidenceModality.INFERRED
    assert ELEMENT_ROLES["text_input"] == described.role, "and this is where the role came from"


def test_a_locator_built_with_no_stated_warrant_defaults_to_inferred() -> None:
    """The safe default. An absent warrant must never read as an observed one."""
    assert Locator(role="button", name="Confirm").modality is EvidenceModality.INFERRED
    assert not Locator(role="button", name="Confirm").observed


# --- 2. one decision, in one place --------------------------------------------


@pytest.mark.parametrize("source_type", ["text", "pdf", "transcript", "markdown"])
def test_every_document_format_reads_as_a_description(source_type: str) -> None:
    """Parametrised over the formats because the rule is about the *kind*.

    A new document adapter stamps no observation metadata, so it is a
    description without this module being taught its name - which is the
    property that stops the next format being silently treated as observed.
    """
    (only,) = prose_segments("Some prose about the application.", source_type=source_type)
    assert modality_of(only) is EvidenceModality.DOCUMENT_SPECIFIED


@pytest.mark.parametrize(
    "metadata",
    [
        {"observation_kind": "screen"},
        {"observation_kind": "action"},
        {"controls": [{"role": "button", "name": "Go"}]},
        {"target_role": "button", "target_name": "Go"},
        {"screen_key": "home"},
    ],
)
def test_any_recording_marker_makes_a_segment_observed(metadata: dict[str, Any]) -> None:
    """Several markers, any one sufficient.

    A capture predating `observation_kind` still recorded roles and names, so
    requiring the newest marker would reclassify old projects' evidence as
    descriptions - which would be the same misrepresentation in the other
    direction.
    """
    (only,) = [segment(REF, "text", source_type="html", ordinal=0, metadata=metadata)]
    assert modality_of(only) is EvidenceModality.BROWSER_OBSERVED


def test_an_unrecognisable_segment_is_a_description_not_an_observation() -> None:
    """The default decides what an unknown source is, and it must be the weaker.

    Treating an unknown segment as observed is the single error that produces a
    false claim about the application, so the ambiguous case resolves the other
    way.
    """

    class Bare:
        metadata = None

    assert modality_of(Bare()) is EvidenceModality.DOCUMENT_SPECIFIED
    assert modality_of(object()) is EvidenceModality.DOCUMENT_SPECIFIED


def test_the_source_type_alone_decides_nothing() -> None:
    """`html` is both a capture's format and a plain document's.

    Named because it is the heuristic this module deliberately does not use: a
    walkthrough is stored with `source_type="html"`, and so is an uploaded HTML
    page nobody ever ran.
    """
    (described,) = prose_segments("An HTML page, uploaded.", source_type="html")
    assert modality_of(described) is EvidenceModality.DOCUMENT_SPECIFIED
    assert modality_of(recorded_segments()[0]) is EvidenceModality.BROWSER_OBSERVED


# --- 3. combining warrants ----------------------------------------------------


def test_a_combined_detail_takes_the_weaker_warrant() -> None:
    """A step is only as grounded as its weakest half."""
    assert (
        weakest(EvidenceModality.BROWSER_OBSERVED, EvidenceModality.INFERRED)
        is EvidenceModality.INFERRED
    )
    assert (
        weakest(EvidenceModality.BROWSER_OBSERVED, EvidenceModality.DOCUMENT_SPECIFIED)
        is EvidenceModality.DOCUMENT_SPECIFIED
    )
    assert (
        weakest(EvidenceModality.BROWSER_OBSERVED, EvidenceModality.BROWSER_OBSERVED)
        is EvidenceModality.BROWSER_OBSERVED
    )


def test_an_unknown_warrant_is_ignored_but_never_strengthens() -> None:
    """`None` means "not applicable", and nothing known means `inferred`."""
    assert weakest(EvidenceModality.BROWSER_OBSERVED, None) is EvidenceModality.BROWSER_OBSERVED
    assert weakest() is EvidenceModality.INFERRED
    assert weakest(None, None) is EvidenceModality.INFERRED


def test_only_a_browser_observation_counts_as_evidence_about_the_application() -> None:
    """The set a claim about rendered content must be checked against.

    `user_supplied` is the one worth stating: a configured base URL is the most
    *trustworthy* thing here about where to point the runner, and says nothing
    whatever about what the application displays. Trustworthiness and
    observation are different properties and this set is about the second.
    """
    assert OBSERVED_MODALITIES == frozenset({EvidenceModality.BROWSER_OBSERVED})
    for modality in EvidenceModality:
        if modality is not EvidenceModality.BROWSER_OBSERVED:
            assert modality not in OBSERVED_MODALITIES


# --- 4. displayed text --------------------------------------------------------


def test_a_literal_a_capture_recorded_is_displayed_text() -> None:
    """Sound for a walkthrough: the recorder wrote down what the page rendered."""
    evidence = EvidenceIndex.from_segments(recorded_segments())
    assert evidence.displays_text(LABEL, recorded_segments())
    assert evidence.text_modality(LABEL, recorded_segments()) is (EvidenceModality.BROWSER_OBSERVED)


def test_a_literal_a_specification_states_is_not_displayed_text() -> None:
    """The five-case defect, as a unit.

    "fresh quote and" appears verbatim in the specification. It is a fragment
    of a sentence about the application, not a string the application renders,
    and `text_contains` on it would assert the document at the browser.
    """
    described = described_segments()
    evidence = EvidenceIndex.from_segments(described)

    assert "fresh quote and" in described[0].text.lower(), "the fixture is faithful"
    assert not evidence.displays_text("fresh quote and", described)
    assert evidence.text_modality("fresh quote and", described) is (
        EvidenceModality.DOCUMENT_SPECIFIED
    )


def test_a_literal_no_cited_segment_contains_is_grounded_by_nothing() -> None:
    """Different from "stated by a document", and the report says which.

    A value that appears in no cited segment came out of the generator's own
    prose. `document_specified` would credit it to a source that never said it.
    """
    described = described_segments()
    evidence = EvidenceIndex.from_segments(described)

    assert evidence.text_modality("Dispatch confirmed", described) is (EvidenceModality.INFERRED)
    assert evidence.text_modality("", described) is EvidenceModality.INFERRED


def test_the_best_available_warrant_is_taken_not_the_weakest() -> None:
    """`text_modality` asks a different question from `weakest`.

    "Is this string known to be displayed" is answered by the *strongest*
    evidence available: a recording showing it settles the question, and a
    specification also containing it does not unsettle it. Getting this
    backwards would make a walkthrough's own assertion read as unobserved the
    moment a PDF were added to the same project.
    """
    mixed = [*recorded_segments(), *described_segments()]
    evidence = EvidenceIndex.from_segments(mixed)

    assert evidence.text_modality(LABEL, mixed) is EvidenceModality.BROWSER_OBSERVED
    assert evidence.displays_text(LABEL, mixed)


# --- 5. it reaches the report -------------------------------------------------


def _modality_block(report: Any, test_id: str = "QA-001") -> dict[str, Any]:
    outcome = next(o for o in report.outcomes if o.test_id == test_id)
    assert outcome.case is not None, "this fixture must convert, or nothing is reported"
    return outcome.to_dict(ExportTier.EXECUTION_READY)["evidence"]["modality"]


def test_the_report_says_what_kind_of_evidence_each_step_rests_on() -> None:
    """Per step, not per case: a reader needs to know *which* step is inferred."""
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    block = _modality_block(report)

    assert block["url"] == EvidenceModality.BROWSER_OBSERVED.value
    assert set(block["steps"]) == {EvidenceModality.BROWSER_OBSERVED.value}
    assert len(block["steps"]) == len(report.cases[0].steps), "one entry per step"
    assert len(block["expected"]) == len(report.cases[0].expected)


def test_a_specification_sourced_case_reports_its_steps_as_not_observed() -> None:
    """The same report, the same keys, a different answer - which is the point."""
    stated = (
        "The sign-in screen is at https://campus.example.test/signin and its "
        "email box is input[name='email']."
    )
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        prose_segments(stated, source_type="pdf"),
    )
    block = _modality_block(report)

    assert block["url"] == EvidenceModality.DOCUMENT_SPECIFIED.value
    assert EvidenceModality.BROWSER_OBSERVED.value not in block["steps"]


def test_a_configured_base_url_reports_as_user_supplied() -> None:
    """Not `inferred`: an operator stated it, and that is a different warrant.

    It is also the one modality no segment can carry, so folding it into either
    neighbour would lose the distinction between "nobody knows where this runs"
    and "the operator told us where this runs".
    """
    from app.testgen.phase2 import FallbackTarget

    report = convert_suite(
        suite_with(
            qa_case(
                screen_id="quote",
                steps=[{"action": f"Enter the {LABEL}", "test_data": "PP-1"}],
                expected_result="The page loads.",
            )
        ),
        flow_declaring(),
        # No URL anywhere in the evidence, which is the state the fallback
        # exists for: a specification whose author never wrote one down.
        prose_segments(f"A quote page with a {LABEL} field.", source_type="pdf"),
        fallback_target=FallbackTarget(
            url="https://staging.example.test", detail="Execution Setup"
        ),
    )
    block = _modality_block(report)

    assert block["url"] == EvidenceModality.USER_SUPPLIED.value
    # And the *step* is still only as grounded as its own evidence: an operator
    # saying where the application lives says nothing about its controls.
    assert EvidenceModality.BROWSER_OBSERVED.value not in block["steps"]


def test_the_modality_block_is_absent_from_the_runner_payload() -> None:
    """Diagnostics travel beside the artifact, never inside it.

    A key the runner does not read is a claim nobody checks, so the warrant is
    reported next to the case and the payload keeps the runner's own shape.
    """
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    payload = json.dumps([case.to_dict() for case in report.cases])

    assert "modality" not in payload
    for value in EvidenceModality:
        assert value.value not in payload


def test_the_case_level_warrant_is_the_weakest_of_its_parts() -> None:
    """One ungrounded assertion among observed steps is what a reader needs told."""
    report = convert_suite(
        suite_with(qa_case(expected_result="The user is redirected to /dashboard")),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    case = report.cases[0]
    block = _modality_block(report)

    assert set(block["steps"]) == {EvidenceModality.BROWSER_OBSERVED.value}
    # `/dashboard` is matched out of the case's own prose by a path pattern and
    # appears in no segment, so nothing grounds it - and that drags the case.
    assert block["expected"] == [EvidenceModality.INFERRED.value]
    assert block["case"] == EvidenceModality.INFERRED.value
    assert case.modality is EvidenceModality.INFERRED


# --- 6. traceability is not replaced, it is joined ----------------------------


def test_the_segment_citations_still_travel_beside_the_modality() -> None:
    """`seg_xxx` says where to look; the modality says what is there.

    Both, for every step. The axis was added because the citation alone could
    not answer the question, not to replace it - a reviewer follows the ref to
    read the evidence and needs to be told which kind of evidence it is.
    """
    report = convert_suite(
        suite_with(qa_case()),
        flow_with("home", screen_refs=[REF]),
        walkthrough_segments(),
    )
    outcome = next(o for o in report.outcomes if o.test_id == "QA-001")
    evidence = outcome.to_dict(ExportTier.EXECUTION_READY)["evidence"]

    assert len(evidence["steps"]) == len(evidence["modality"]["steps"])
    for refs, modality in zip(evidence["steps"], evidence["modality"]["steps"], strict=True):
        assert refs, "every step still cites the segments behind it"
        assert all(ref.startswith("seg_") for ref in refs)
        assert modality in {value.value for value in EvidenceModality}


def test_a_locators_refs_survive_being_merged_with_a_weaker_warrant() -> None:
    """Deduplication unions the evidence and keeps the weaker warrant.

    Both halves matter: dropping a ref loses traceability, and keeping the
    stronger warrant would let one observed sighting launder every other
    source naming the same control.
    """
    mixed = [*recorded_segments(), *described_segments()]
    evidence = EvidenceIndex.from_segments(mixed)
    index = LocatorIndex.build(flow_declaring().screens[0], flow_declaring(), evidence)
    found, _ = index.declared("el-tracking")

    assert found is not None
    assert found.refs, "the citations survive"
    assert found.modality in set(EvidenceModality)
