"""Which uncited segments become environment evidence, and which must not.

Offline and synthetic. The CampusOne sentences appear verbatim because they are
the recorded cause, but every rule is also driven with invented text in other
wordings — the point is a rule that generalises, not one tuned to a 137-segment
PDF.

Lifecycle covered here: source segmentation → evidence catalogues → prompt
construction. The stages either side are owned by
`tests/test_testgen_executability.py` (validation, repair) and
`tests/test_testgen_capture.py` (diagnostics).
"""

import json
from types import SimpleNamespace
from typing import Any

import pytest

from app.flow.source_coverage import FLOW_OWED, SegmentRole
from app.testgen.environment import extract_environment_contract
from app.testgen.environment_scope import (
    ADMISSIBLE_KINDS,
    ADMITTED,
    decide_environment_scope,
    environment_evidence_kinds,
)

# --- the three recorded CampusOne segments ----------------------------------------

ENVIRONMENT_SEG = "seg_1b36be_0021"
CONVENTION_SEG = "seg_1b36be_0023"
ENTRY_SEG = "seg_1b36be_0120"
LOCKOUT_SEG = "seg_1b36be_0030"

CAMPUSONE: dict[str, str] = {
    ENVIRONMENT_SEG: (
        "2.1 Environment assumptions • Desktop and mobile browsers are "
        "supported; layouts may differ but required actions remain available. "
        "• UAT environment has pre-seeded fictional users, terms, course "
        "offerings, assignments, grade data, and fee balances."
    ),
    CONVENTION_SEG: (
        "2.2 Test data conventions Use student IDs such as STU-20481 and course "
        "codes such as CSE210, MAT205, and HUM110. These are fabricated "
        "identifiers."
    ),
    ENTRY_SEG: (
        "14.2 Entry criteria • UAT environment is available and test accounts "
        "are seeded. • The term, course capacity, registration dates, "
        "assignment deadlines, result publication states, and fee outcomes are "
        "configured."
    ),
    LOCKOUT_SEG: (
        "Security BR-03 After five consecutive failed sign-in attempts, the "
        "account is locked for 15 minutes."
    ),
}


def seg(segment_id: str, text: str) -> SimpleNamespace:
    return SimpleNamespace(segment_id=segment_id, text=text)


def campusone_segments() -> list[SimpleNamespace]:
    return [seg(sid, text) for sid, text in CAMPUSONE.items()]


# --- 1. the three CampusOne segments ----------------------------------------------


@pytest.mark.parametrize(
    ("segment_id", "expected_kind"),
    [
        (ENVIRONMENT_SEG, "provisioned"),
        (ENTRY_SEG, "provisioned"),
        (CONVENTION_SEG, "convention"),
    ],
)
def test_each_recorded_campusone_segment_qualifies(segment_id: str, expected_kind: str) -> None:
    """Decided from the text, not from a list of known IDs."""
    kinds = environment_evidence_kinds(seg(segment_id, CAMPUSONE[segment_id]))

    assert expected_kind in kinds


def test_the_three_are_admitted_when_the_flow_cites_none_of_them() -> None:
    """The gap itself: all three are uncited, and all three now reach the catalogue."""
    decision = decide_environment_scope(campusone_segments(), cited_ids=())

    assert set(decision.segment_ids) == {ENVIRONMENT_SEG, ENTRY_SEG, CONVENTION_SEG}
    assert LOCKOUT_SEG not in decision.segment_ids, "a behaviour rule is not setup"
    for segment_id in (ENVIRONMENT_SEG, ENTRY_SEG, CONVENTION_SEG):
        assert decision.reasons[segment_id].startswith(ADMITTED)


def test_a_behaviour_rule_is_never_admitted_as_environment_evidence() -> None:
    """BR-03 is a lockout rule *and* a way to produce a locked state.

    Admitting it on the second reading would put a behaviour claim the approved
    flow never cited in front of the model and make it citable — "artificially
    increasing claim coverage" wearing a different hat. A threshold the flow
    *does* cite still reaches the prompt through the evidence catalogue.
    """
    assert "threshold" not in ADMISSIBLE_KINDS

    kinds = environment_evidence_kinds(seg(LOCKOUT_SEG, CAMPUSONE[LOCKOUT_SEG]))

    assert kinds == ()


# --- 2 & 3. independent of flow claims, and kept separate -------------------------


def test_admission_does_not_depend_on_the_flow_citing_anything() -> None:
    """Requirement 2: environment evidence is admitted on its own merits."""
    segments = campusone_segments()

    none_cited = decide_environment_scope(segments, cited_ids=())
    some_cited = decide_environment_scope(segments, cited_ids=[LOCKOUT_SEG])

    assert set(none_cited.segment_ids) == set(some_cited.segment_ids)


def test_a_flow_cited_segment_is_never_a_candidate() -> None:
    """It is already evidence; `SourceScopeDecision` accounts for it."""
    decision = decide_environment_scope(campusone_segments(), cited_ids=[ENVIRONMENT_SEG])

    assert ENVIRONMENT_SEG not in decision.segment_ids
    assert ENVIRONMENT_SEG not in decision.reasons, "not this module's to explain"


def test_a_flow_owed_role_is_refused_with_its_reason() -> None:
    """A requirement the flow should have cited is a coverage gap, not setup."""
    rows = [
        seg(
            "seg_bb22cc_0001",
            "The UAT environment has pre-seeded users and a Sign in button.",
        )
    ]

    decision = decide_environment_scope(
        rows, cited_ids=(), roles={"seg_bb22cc_0001": SegmentRole.REQUIREMENT}
    )

    assert decision.segment_ids == ()
    assert decision.reasons["seg_bb22cc_0001"] == "flow_owed_behaviour"
    assert SegmentRole.REQUIREMENT in FLOW_OWED


def test_the_catalogues_stay_distinct_in_the_scope_decision() -> None:
    """Requirement 3, at the partition that produces them."""
    from app.schemas.flow import Flow
    from app.testgen.source_scope import decide_source_scope
    from tests.factories import explicit

    flow = Flow.model_validate(
        {
            "name": "Narrow",
            "screens": [
                {
                    "screen_id": "sign-in",
                    "name": "Sign in",
                    "source_refs": [explicit(LOCKOUT_SEG)],
                }
            ],
            "source_refs": [explicit(LOCKOUT_SEG)],
        }
    )
    rows = [
        SimpleNamespace(segment_id=sid, text=text, ordinal=index + 1)
        for index, (sid, text) in enumerate(CAMPUSONE.items())
    ]

    decision = decide_source_scope(rows, flow, enabled=True)

    cited_ids = {s.segment_id for s in decision.cited}
    environment_ids = {s.segment_id for s in decision.environment}
    directive_ids = {s.segment_id for s in decision.directives}

    assert LOCKOUT_SEG in cited_ids
    assert environment_ids == {ENVIRONMENT_SEG, ENTRY_SEG, CONVENTION_SEG}
    assert not (cited_ids & environment_ids), "a segment is in exactly one catalogue"
    assert not (directive_ids & environment_ids)


# --- 4. provenance ----------------------------------------------------------------


def test_the_original_segment_ids_and_text_survive() -> None:
    """Nothing is renamed, rewritten or renumbered on the way in."""
    decision = decide_environment_scope(campusone_segments(), cited_ids=())

    for admitted in decision.admitted:
        assert admitted.segment_id in CAMPUSONE
        assert admitted.text == CAMPUSONE[admitted.segment_id]


def test_every_fact_from_an_admitted_segment_cites_that_segment() -> None:
    decision = decide_environment_scope(campusone_segments(), cited_ids=())
    contract = extract_environment_contract(list(decision.admitted))

    admitted_ids = set(decision.segment_ids)
    assert contract.facts
    for fact in contract.facts:
        assert fact.segment_id in admitted_ids


def test_the_reason_names_the_kinds_that_admitted_it() -> None:
    """ "Why is this in the prompt?" answerable without re-deriving anything."""
    decision = decide_environment_scope(campusone_segments(), cited_ids=())

    assert decision.reasons[CONVENTION_SEG] == f"{ADMITTED}:convention"
    assert decision.reasons[ENVIRONMENT_SEG] == f"{ADMITTED}:provisioned"


def test_the_decision_is_json_safe_for_a_run_record() -> None:
    decision = decide_environment_scope(campusone_segments(), cited_ids=())

    payload = json.loads(json.dumps(decision.to_dict()))

    assert payload["admitted_count"] == 3
    assert ENVIRONMENT_SEG in payload["admitted"]
    assert payload["enabled"] is True


# --- 5, 6 & 7. credentials, identifiers, missing mechanisms -----------------------


def test_seeded_accounts_never_become_a_credential() -> None:
    """ "test accounts are seeded" is not a password, and must not read as one."""
    contract = extract_environment_contract([seg(ENTRY_SEG, CAMPUSONE[ENTRY_SEG])])

    quotes = " ".join(fact.quote for fact in contract.facts).casefold()
    assert "seeded" in quotes
    assert "password" not in quotes
    assert contract.identifiers == (), "no identifier is invented from this sentence"


def test_the_documented_identifiers_are_carried_exactly() -> None:
    contract = extract_environment_contract([seg(CONVENTION_SEG, CAMPUSONE[CONVENTION_SEG])])

    assert set(contract.identifiers) == {"STU-20481", "CSE210", "MAT205", "HUM110"}


def test_no_simulation_mechanism_is_found_where_none_is_documented() -> None:
    """The upload-failure and cancelled-session gaps, at the extractor."""
    contract = extract_environment_contract(campusone_segments())

    assert contract.simulations == ()
    text = " ".join(fact.quote for fact in contract.facts).casefold()
    assert "network" not in text
    assert "cancelled session" not in text


# --- 8. business rules and cross-workflow requirements ----------------------------


@pytest.mark.parametrize(
    "text",
    [
        "The description must contain 10-2,000 characters after trimming whitespace.",
        (
            "Page 6 4.1 Cross-workflow continuity After a successful registration, "
            "the dashboard and timetable must show the selected courses."
        ),
        (
            "BR-08 Attendance percentage is attended sessions divided by sessions "
            "held, excluding sessions marked cancelled."
        ),
    ],
)
def test_a_business_rule_is_not_a_producible_state(text: str) -> None:
    """The misclassification a page number caused.

    Each of these has a digit and a consequence-sounding word somewhere; none
    is a state a case drives to by repeating an action.
    """
    contract = extract_environment_contract([seg("seg_cc33dd_0001", text)])

    assert contract.thresholds == ()
    assert contract.business_rules, "recorded rather than dropped"
    assert environment_evidence_kinds(seg("seg_cc33dd_0001", text)) == ()


@pytest.mark.parametrize(
    "text",
    [
        "After five consecutive failed sign-in attempts the account is locked.",
        "Three repeated invalid submissions disable the form.",
        "Recovery tokens expire after 20 minutes and cannot be reused.",
    ],
)
def test_a_genuine_producible_state_is_still_found(text: str) -> None:
    """The positive control, so the tightening did not silence the real rule."""
    contract = extract_environment_contract([seg("seg_dd44ee_0001", text)])

    assert contract.thresholds, text


# --- 9. ambiguity and non-English -------------------------------------------------


def test_a_non_latin_sentence_gets_no_confident_label() -> None:
    """This pipeline expects Hinglish, Tamil and Devanagari source material.

    A sentence the English classifiers cannot read gets no label at all, rather
    than a guessed one.
    """
    rows = [seg("seg_ee55ff_0001", "சூழல் அமைப்பு")]

    contract = extract_environment_contract(rows)

    assert contract.facts == ()
    assert environment_evidence_kinds(rows[0]) == ()


def test_a_passing_mention_of_test_data_is_not_an_environment_fact() -> None:
    """Shared words are not a qualification. This names no mechanism or value."""
    rows = [
        seg(
            "seg_ff66aa_0001",
            "Generated test data uses synthetic IDs and does not contain real "
            "personal or financial information.",
        )
    ]

    assert environment_evidence_kinds(rows[0]) == ()


# --- 10. documents with no environment section ------------------------------------


def test_a_document_with_no_environment_section_is_unchanged() -> None:
    """Requirement 10: the previous behaviour exactly, and an empty catalogue."""
    rows = [
        seg("seg_aa77bb_0001", "The login screen has an email field and a Sign in button."),
        seg("seg_aa77bb_0002", "A malformed email shows the message 'Enter a valid email'."),
        seg("seg_aa77bb_0003", "After a successful sign-in the user lands on the dashboard."),
    ]

    decision = decide_environment_scope(rows, cited_ids=())
    contract = extract_environment_contract(rows)

    assert decision.admitted == ()
    assert not contract.licenses_anything
    assert all(reason == "no_environment_fact" for reason in decision.reasons.values())


def test_an_empty_project_yields_an_empty_catalogue() -> None:
    decision = decide_environment_scope([], cited_ids=())

    assert decision.admitted == ()
    assert decision.reasons == {}


def test_the_policy_can_be_turned_off_observably() -> None:
    """Off is recorded per candidate rather than looking like "nothing found"."""
    decision = decide_environment_scope(campusone_segments(), cited_ids=(), enabled=False)

    assert decision.admitted == ()
    assert decision.reasons[ENVIRONMENT_SEG] == "policy_disabled"
    assert decision.enabled is False


# --- generalisation to other documents and wordings -------------------------------


@pytest.mark.parametrize(
    ("label", "text", "kind"),
    [
        (
            "different-wording provisioning",
            "The staging environment is pre-populated with demo tenants and invoices.",
            "provisioned",
        ),
        (
            "fault injection",
            (
                "The QA environment provides a mocked payments gateway that can "
                "be forced to decline."
            ),
            "simulation",
        ),
        (
            "other conventions",
            (
                "Test data conventions: use order numbers such as ORD-4417 and "
                "SKU codes such as SKU-9910."
            ),
            "convention",
        ),
    ],
)
def test_other_documents_and_vocabularies_qualify(label: str, text: str, kind: str) -> None:
    """No CampusOne wording is required: the signals are generic.

    "UAT"/"staging"/"QA", "pre-seeded"/"pre-populated", a mocked gateway rather
    than a simulated payment — each is recognised by document structure rather
    than by this first document's phrasing.
    """
    kinds = environment_evidence_kinds(seg("seg_bb88cc_0001", text))

    assert kind in kinds, label


def test_eligibility_is_not_keyed_on_segment_ids() -> None:
    """No CampusOne ID appears in the implementation.

    The whole point of requirement 5: a reusable extension point rather than a
    one-off for three known segments.
    """
    from pathlib import Path

    root = Path(__file__).resolve().parent.parent
    for module in ("environment.py", "environment_scope.py", "step_inputs.py"):
        source = (root / "app" / "testgen" / module).read_text(encoding="utf-8")
        code = "\n".join(line for line in source.splitlines() if not line.strip().startswith("#"))
        assert "seg_1b36be" not in code, f"{module} is keyed on a CampusOne id"


def test_order_is_stable_so_the_prompt_is_reproducible() -> None:
    segments = campusone_segments()

    first = decide_environment_scope(segments, cited_ids=()).segment_ids
    second = decide_environment_scope(segments, cited_ids=()).segment_ids

    assert first == second
    assert list(first) == [s.segment_id for s in segments if s.segment_id in set(first)]


# --- 15. no provider calls --------------------------------------------------------


def test_nothing_here_calls_a_provider(monkeypatch: pytest.MonkeyPatch) -> None:
    """The catalogue is a pure text decision and must stay one."""
    from app.llm import factory

    def forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("the environment catalogue must not call a provider")

    monkeypatch.setattr(factory, "get_provider", forbidden)

    decision = decide_environment_scope(campusone_segments(), cited_ids=())

    assert len(decision.admitted) == 3


def test_the_run_record_separates_the_three_catalogues() -> None:
    """Requirement 4: a reviewer can tell setup refs from behaviour refs.

    The citation itself stays an ordinary `source_ref` — the generated-suite
    contract is untouched — and the distinction lives in the catalogue record,
    which is the backward-compatible way to represent it.
    """
    from app.schemas.flow import Flow
    from app.testgen.source_scope import decide_source_scope
    from tests.factories import explicit

    flow = Flow.model_validate(
        {
            "name": "Narrow",
            "screens": [
                {
                    "screen_id": "sign-in",
                    "name": "Sign in",
                    "source_refs": [explicit(LOCKOUT_SEG)],
                }
            ],
            "source_refs": [explicit(LOCKOUT_SEG)],
        }
    )
    rows = [
        SimpleNamespace(segment_id=sid, text=text, ordinal=index + 1)
        for index, (sid, text) in enumerate(CAMPUSONE.items())
    ]

    record = decide_source_scope(rows, flow, enabled=True).to_dict()

    assert record["environment_segment_count"] == 3
    assert set(record["environment_segment_ids"]) == {
        ENVIRONMENT_SEG,
        ENTRY_SEG,
        CONVENTION_SEG,
    }
    assert LOCKOUT_SEG not in record["environment_segment_ids"], "a flow citation"
    assert record["environment_evidence_is_not_behaviour_evidence"] is True
    json.dumps(record), "the run record must serialize"


def test_environment_evidence_is_citable_and_counted_in_the_catalogue() -> None:
    """Admitted means usable: in the prompt, and allowed by traceability.

    A segment the prompt shows and the validator refuses would be a trap — the
    model is told to cite what it used, so the two sets have to agree.
    """
    from app.schemas.flow import Flow
    from app.testgen.source_scope import decide_source_scope
    from tests.factories import explicit

    flow = Flow.model_validate(
        {
            "name": "Narrow",
            "screens": [
                {
                    "screen_id": "sign-in",
                    "name": "Sign in",
                    "source_refs": [explicit(LOCKOUT_SEG)],
                }
            ],
            "source_refs": [explicit(LOCKOUT_SEG)],
        }
    )
    rows = [
        SimpleNamespace(segment_id=sid, text=text, ordinal=index + 1)
        for index, (sid, text) in enumerate(CAMPUSONE.items())
    ]

    decision = decide_source_scope(rows, flow, enabled=True)

    assert ENVIRONMENT_SEG in decision.allowed_segment_ids
    assert len(decision.segments) == len(decision.cited) + len(decision.directives) + len(
        decision.environment
    )
