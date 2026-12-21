"""A generation the *provider seam* refuses, and what survives it (F4).

**The run this is written from.** A 26-page specification was reconstructed to
a 22-screen flow, and the test generation against it failed twice with the one
sentence `provider output did not match the requested schema`. The evidence it
left behind, in `flow-debug-final/testgen/`, said this much and no more:

    "problem_count": 0, "problems": [], "draft_suite": null
    diagnostic.evidence: {"error_type": "ValidationError",
                          "response_schema": "CitedTestSuite",
                          "response_schema_fingerprint": "0e674dbe5ea4",
                          "stop_reason": "STOP"}

So: a complete, un-truncated answer (32,462 output tokens of a 40,000 ceiling)
that Pydantic refused — and **not one word about which field**. The repair
attempt that followed spent another 20,500 tokens and failed identically.

Three defects explain both halves of that, and all three are in this project
rather than in the model's answer:

1. `TestGenerationService._problem_lines` read `problems` and
   `quality_problems` and not `output_problems` — the list
   `app.llm.gemini._validation_problems` fills with one entry per offending
   field. So the repair prompt was handed the generic sentence and nothing
   else, and a prompt that says "every problem names a path: fix the case that
   path points at" had no paths. The second call was a blind regeneration of a
   hundred-odd cases, which is why it failed the same way.
2. The repair's `previous_json` was `None`, because no suite had parsed. The
   provider had kept the text (`LLMError.raw_output`) and nobody read it, so
   "change nothing else" referred to nothing. `FlowService._previous_flow_json`
   has done this correctly since M3.
3. `_capture_rejected_suite` read the same two keys, and `RejectedSuite` had
   no field for the rejected text — so the forensic capture of the one failure
   that most needed explaining held only counts.

These tests pin all three, and the adjacent shapes a response can be refused
for, against the **real** per-request suite contract that
`app.testgen.references` builds.

**No provider, no network, no credentials.** `FakeProvider` mirrors the real
seam's contract on a schema failure — `output_problems`, `raw_output` and the
repairable marker — so the path exercised here is the path that ran.
"""

import json
import uuid
from pathlib import Path
from typing import Any

import pytest
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError, LLMError, TraceabilityError
from app.llm.base import REPAIRABLE_OUTPUT
from app.llm.gemini import gemini_response_schema, schema_fingerprint

# Aliased for the reason `tests/test_testgen_versioning.py` states: pytest
# tries to collect any module-level name beginning with `Test`.
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.testgen.capture import RejectedSuite, write_rejected_suite
from app.testgen.references import build_generated_suite_model
from app.testgen.service import PURPOSE, REPAIR_PURPOSE, TestGenerationService
from tests.fakes import FakeProvider
from tests.testgen_fixtures import (
    Seeded,
    developer_cases,
    seed_approved,
    suite_with_an_unsourced_case,
    valid_suite_payload,
)

#: Must never appear in a capture file or an error body, under any key.
SECRET = "AIzaSyTHIS-IS-NOT-A-REAL-KEY-0123456789"


# --- helpers -------------------------------------------------------------------


def settings_for(**overrides: Any) -> Settings:
    return Settings(_env_file=None, testgen_max_gap_fill_passes=0, **overrides)


def service_for(*responses: Any, **overrides: Any) -> TestGenerationService:
    return TestGenerationService(
        provider=FakeProvider(*responses), settings=settings_for(**overrides)
    )


def suite_schema(seeded: Seeded, db_session: Session) -> Any:
    """The contract this project's generation is actually held to."""
    service = TestGenerationService(provider=FakeProvider(), settings=settings_for())
    scope = service._load_scope(db_session, project_id=seeded.project_id)
    return service._suite_schema(scope)


def reject(schema: Any, payload: Any) -> LLMError:
    """Push `payload` through the seam's contract and return the refusal."""
    provider = FakeProvider(payload)
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=schema, prompt="p", purpose=PURPOSE)
    return exc.value


def calls_of(service: TestGenerationService) -> list[Any]:
    return service.provider.calls  # type: ignore[attr-defined]


def repair_prompt_of(service: TestGenerationService) -> str:
    repairs = [c for c in calls_of(service) if getattr(c, "purpose", "") == REPAIR_PURPOSE]
    assert repairs, "no repair call was made"
    return repairs[0].prompt


def one_bad_case(seeded: Seeded) -> dict[str, Any]:
    """A valid suite with exactly one field wrong, deep in one case.

    The shape the production failure had: ninety-nine cases a reader would
    accept and one the contract will not, which the whole-suite parse throws
    away together.
    """
    payload = valid_suite_payload(seeded)
    payload["qa"][3]["assertions"] = [{"verification_method": "screen text"}]
    return payload


# --- 1. the repair is told what was wrong --------------------------------------


def test_a_schema_rejection_names_the_case_and_the_field(
    db_session: Session,
) -> None:
    """The diagnosis exists at the seam; the question is whether it is read."""
    seeded = seed_approved(db_session)
    error = reject(suite_schema(seeded, db_session), one_bad_case(seeded))

    assert error.details[REPAIRABLE_OUTPUT] is True
    paths = [p["path"] for p in error.details["output_problems"]]
    assert any(path.startswith("qa.3.assertions.0") for path in paths), paths

    lines = TestGenerationService._problem_lines(error)
    assert lines != [error.message], "the generic sentence is no longer the answer"
    assert any("qa.3.assertions.0" in line for line in lines)
    assert all(line.strip() for line in lines)


def test_the_repair_round_is_handed_those_paths(db_session: Session) -> None:
    seeded = seed_approved(db_session)
    service = service_for(one_bad_case(seeded), valid_suite_payload(seeded))

    service.generate(db_session, project_id=seeded.project_id)

    prompt = repair_prompt_of(service)
    assert "qa.3.assertions.0" in prompt, "the repair knows which case to fix"
    assert "PREVIOUS ATTEMPT WAS REJECTED" in prompt


def test_the_repair_round_is_handed_the_text_that_was_refused(
    db_session: Session,
) -> None:
    """Nothing parsed, so the provider's own text is the only previous attempt."""
    seeded = seed_approved(db_session)
    service = service_for(one_bad_case(seeded), valid_suite_payload(seeded))

    service.generate(db_session, project_id=seeded.project_id)

    prompt = repair_prompt_of(service)
    assert "This is the test suite you returned last time" in prompt
    # A case the rejected text carried, so the model is correcting its own
    # answer rather than writing a new one.
    assert one_bad_case(seeded)["qa"][0]["test_id"] in prompt


def test_a_gate_failure_still_sends_the_parsed_suite(db_session: Session) -> None:
    """Unchanged behaviour: a suite that parsed is shown as the artifact it is."""
    seeded = seed_approved(db_session)
    service = service_for(suite_with_an_unsourced_case(seeded), valid_suite_payload(seeded))

    service.generate(db_session, project_id=seeded.project_id)

    prompt = repair_prompt_of(service)
    assert "This is the test suite you returned last time" in prompt
    assert '"test_id"' in prompt


def test_the_previous_json_falls_back_only_when_nothing_parsed() -> None:
    """The helper's two branches, stated as a contract rather than inferred."""
    parsed_only = LLMError("x", details={})
    assert TestGenerationService._previous_suite_json(None, parsed_only) is None

    with_text = LLMError("x", details={}, raw_output='{"qa": [1]}')
    assert TestGenerationService._previous_suite_json(None, with_text) == json.dumps(
        {"qa": [1]}, indent=2
    )

    malformed = LLMError("x", details={}, raw_output='{"qa": [')
    assert TestGenerationService._previous_suite_json(None, malformed) == '{"qa": ['


# --- 2. one bounded repair, and no more ----------------------------------------


def test_a_schema_rejection_is_recovered_by_one_bounded_repair(
    db_session: Session,
) -> None:
    seeded = seed_approved(db_session)
    service = service_for(one_bad_case(seeded), valid_suite_payload(seeded))

    response = service.generate(db_session, project_id=seeded.project_id)

    assert response.test_suite_version.version_no == 1
    assert len(calls_of(service)) == 2, "the first attempt and one repair"
    stored = db_session.query(SuiteVersionRow).filter_by(project_id=seeded.project_id).all()
    assert len(stored) == 1


def test_repeated_schema_rejections_stop_at_the_bound(db_session: Session) -> None:
    """Never an open loop: the same bad answer twice ends the run, not a third call."""
    seeded = seed_approved(db_session)
    service = service_for(one_bad_case(seeded), one_bad_case(seeded))

    with pytest.raises(LLMError):
        service.generate(db_session, project_id=seeded.project_id)

    assert len(calls_of(service)) == 2
    db_session.rollback()
    assert db_session.query(SuiteVersionRow).filter_by(project_id=seeded.project_id).count() == 0, (
        "nothing is persisted and nothing is approved"
    )


def test_a_failed_repair_preserves_the_original_diagnosis(
    db_session: Session,
) -> None:
    seeded = seed_approved(db_session)
    service = service_for(one_bad_case(seeded), one_bad_case(seeded))

    with pytest.raises(LLMError) as exc:
        service.generate(db_session, project_id=seeded.project_id)

    paths = [p["path"] for p in exc.value.details["output_problems"]]
    assert any(path.startswith("qa.3.assertions.0") for path in paths)
    assert exc.value.details["run_id"], "the reference to the durable artifacts"
    uuid.UUID(exc.value.details["run_id"])


# --- 3. the capture that could not explain it ----------------------------------


def test_a_schema_rejection_is_captured_with_its_failing_paths(
    db_session: Session, tmp_path: Path
) -> None:
    """The reported capture held `problem_count: 0`. This is why it no longer does."""
    seeded = seed_approved(db_session)
    service = service_for(
        one_bad_case(seeded),
        one_bad_case(seeded),
        flow_debug_capture_dir=str(tmp_path),
    )

    with pytest.raises(LLMError):
        service.generate(db_session, project_id=seeded.project_id)

    files = sorted((tmp_path / "testgen").glob("*.json"))
    assert files, "a capture was written"
    document = json.loads(files[0].read_text(encoding="utf-8"))
    assert document["error"]["problem_count"] > 0
    assert any(
        "qa.3.assertions.0" in (row.get("path") or "") for row in document["error"]["problems"]
    )
    assert document["error"]["diagnostic"]["failure_reason"] == "validation_failed"


def test_the_capture_keeps_the_text_when_no_draft_parsed(
    db_session: Session, tmp_path: Path
) -> None:
    seeded = seed_approved(db_session)
    service = service_for(
        one_bad_case(seeded),
        one_bad_case(seeded),
        flow_debug_capture_dir=str(tmp_path),
    )

    with pytest.raises(LLMError):
        service.generate(db_session, project_id=seeded.project_id)

    document = json.loads(min((tmp_path / "testgen").glob("*.json")).read_text(encoding="utf-8"))
    assert document["draft_suite"] is None, "nothing parsed, so there is no draft"
    assert document["raw_output"], "but the refused text is kept"
    assert '"qa"' in document["raw_output"]


def test_a_gate_rejection_still_captures_the_parsed_draft(
    db_session: Session, tmp_path: Path
) -> None:
    """Unchanged: where a draft exists it is still the artifact that is kept."""
    seeded = seed_approved(db_session)
    service = service_for(
        suite_with_an_unsourced_case(seeded),
        suite_with_an_unsourced_case(seeded),
        flow_debug_capture_dir=str(tmp_path),
    )

    with pytest.raises(TraceabilityError):
        service.generate(db_session, project_id=seeded.project_id)

    document = json.loads(min((tmp_path / "testgen").glob("*.json")).read_text(encoding="utf-8"))
    assert document["draft_suite"] is not None
    assert document["raw_output"] is None, "a parsed suite needs no raw copy"


def test_no_credential_reaches_a_schema_rejection_capture(tmp_path: Path) -> None:
    """The allowlist holds for the new field as it does for every other."""
    write_rejected_suite(
        tmp_path,
        RejectedSuite(
            project_id="p",
            run_id="r",
            attempt=0,
            stage=PURPOSE,
            phase="initial_validation",
            error_type="LLMError",
            error_code="llm_error",
            error_message="provider output did not match the requested schema",
            problems=[{"path": "qa.3", "type": "missing", "message": "Field required"}],
            raw_output='{"qa": []}',
        ),
    )

    blob = min(tmp_path.glob("testgen/*.json")).read_text(encoding="utf-8")
    assert SECRET not in blob
    assert "api_key" not in blob and "Authorization" not in blob


# --- 4. the neighbouring ways a response is refused ----------------------------
#
# Every one is run against the real per-request contract, so a change that
# quietly stopped refusing one of them fails here. Each asserts the path is
# named, because a refusal that names no path is the defect this module exists
# for.


def mutate(seeded: Seeded, change: Any) -> dict[str, Any]:
    payload = valid_suite_payload(seeded)
    change(payload)
    return payload


@pytest.mark.parametrize(
    ("label", "change", "expected_type", "expected_path"),
    [
        pytest.param(
            "missing required field",
            lambda p: p["qa"][0].pop("objective"),
            "missing",
            "qa.0.objective",
            id="a required property is absent",
        ),
        pytest.param(
            "wrong type",
            lambda p: p["qa"][0].__setitem__("steps", "open the page"),
            "list_type",
            "qa.0.steps",
            id="valid JSON, wrong field type",
        ),
        pytest.param(
            "bad enum",
            lambda p: p["qa"][0].__setitem__("priority", "urgent"),
            "enum",
            "qa.0.priority",
            id="an unexpected enum value",
        ),
        pytest.param(
            "bad identifier",
            lambda p: p["qa"][0].__setitem__("test_id", "QA 1 (sign in)"),
            "string_pattern_mismatch",
            "qa.0.test_id",
            id="an identifier the contract forbids",
        ),
        pytest.param(
            "empty required string",
            lambda p: p["qa"][0].__setitem__("objective", ""),
            "string_too_short",
            "qa.0.objective",
            id="an empty string where the contract wants prose",
        ),
        pytest.param(
            "empty steps",
            lambda p: p["qa"][0].__setitem__("steps", []),
            "too_short",
            "qa.0.steps",
            id="a list the contract requires to be non-empty",
        ),
        pytest.param(
            "empty test data",
            lambda p: p["qa"][0]["steps"][0].__setitem__("test_data", ""),
            "string_too_short",
            "qa.0.steps.0.test_data",
            id="a step input that is the empty string",
        ),
        pytest.param(
            "undefined key",
            lambda p: p["qa"][0].__setitem__("severity", "high"),
            "extra_forbidden",
            "qa.0.severity",
            id="a key the contract does not define",
        ),
    ],
)
def test_a_neighbouring_defect_is_refused_and_its_path_named(
    db_session: Session,
    label: str,
    change: Any,
    expected_type: str,
    expected_path: str,
) -> None:
    seeded = seed_approved(db_session)
    error = reject(suite_schema(seeded, db_session), mutate(seeded, change))

    problems = error.details["output_problems"]
    assert any(p["path"] == expected_path and p["type"] == expected_type for p in problems), (
        f"{label}: {problems}"
    )
    assert TestGenerationService._problem_lines(error) != [error.message]


def test_a_suite_level_rule_is_refused_and_reported_as_the_suite(
    db_session: Session,
) -> None:
    """A duplicate `test_id` has no field path; it must still reach the repair."""
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][1]["test_id"] = payload["qa"][0]["test_id"]

    error = reject(suite_schema(seeded, db_session), payload)

    lines = TestGenerationService._problem_lines(error)
    assert any("duplicate test_id" in line for line in lines), lines
    assert any(line.startswith("(suite)") for line in lines), lines


def test_a_reason_beside_an_explicit_citation_is_refused(
    db_session: Session,
) -> None:
    """Inferred behaviour must stay distinguishable from documented behaviour.

    A reference that calls itself `explicit` and then explains an inference is
    claiming both, and the contract refuses it at parse time. The reverse —
    `inferred` with no reason — parses and is caught by the traceability gate,
    which is the division `tests/test_testgen_traceability.py` pins.
    """
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["source_refs"] = [
        {
            "segment_id": seeded.seg(1),
            "confidence": "explicit",
            "inference_reason": "it follows from the lockout rule",
        }
    ]

    error = reject(suite_schema(seeded, db_session), payload)

    assert any(p["path"].startswith("qa.0.source_refs.0") for p in error.details["output_problems"])


def test_malformed_output_is_refused_as_a_syntax_problem(
    db_session: Session,
) -> None:
    """Truncated or broken text: a different kind, still named as one."""
    from tests.test_llm_gemini import FakeResponse, provider_for

    seeded = seed_approved(db_session)
    schema = suite_schema(seeded, db_session)
    text = json.dumps(valid_suite_payload(seeded))[:-50]

    provider = provider_for(FakeResponse(text))
    with pytest.raises(LLMError) as exc:
        provider.generate_structured(schema=schema, prompt="p", purpose=PURPOSE)

    assert exc.value.details["output_problems"][0]["type"] == "json_invalid"
    assert exc.value.raw_output, "the broken text is what a repair has to correct"


def test_a_response_with_no_parts_is_refused_before_parsing(
    db_session: Session,
) -> None:
    from tests.test_llm_gemini import FakeResponse, provider_for

    seeded = seed_approved(db_session)
    provider = provider_for(FakeResponse(None))

    with pytest.raises(LLMError, match="no structured output") as exc:
        provider.generate_structured(
            schema=suite_schema(seeded, db_session), prompt="p", purpose=PURPOSE
        )

    assert "output_problems" not in exc.value.details


# --- 5. nothing that already worked is relaxed ---------------------------------


def test_a_valid_response_still_produces_a_suite(db_session: Session) -> None:
    """The control case. Without it every refusal above proves nothing."""
    seeded = seed_approved(db_session)
    service = service_for(valid_suite_payload(seeded))

    response = service.generate(db_session, project_id=seeded.project_id)

    assert len(calls_of(service)) == 1, "no repair was needed"
    assert response.test_suite_version.qa_count > 0
    assert response.traceability.ok is True


def test_the_catalogue_enum_still_makes_a_foreign_id_unemittable(
    db_session: Session,
) -> None:
    """The reference contract is untouched by any of this."""
    seeded = seed_approved(db_session)
    schema = suite_schema(seeded, db_session)
    sent = gemini_response_schema(schema)

    enums = [
        definition["properties"]["segment_id"]["enum"]
        for definition in (sent.get("$defs") or {}).values()
        if "segment_id" in (definition.get("properties") or {})
        and "enum" in definition["properties"]["segment_id"]
    ]
    assert enums, "the catalogue still reaches the decoder as an enum"
    assert set(enums[0]) == set(seeded.segment_ids)
    assert len(schema_fingerprint(sent)) == 12


def test_a_structurally_valid_suite_still_meets_the_gates(
    db_session: Session,
) -> None:
    """Parsing is not acceptance: traceability still refuses an uncited case."""
    seeded = seed_approved(db_session)
    service = service_for(
        suite_with_an_unsourced_case(seeded), suite_with_an_unsourced_case(seeded)
    )

    with pytest.raises(TraceabilityError):
        service.generate(db_session, project_id=seeded.project_id)

    db_session.rollback()
    assert db_session.query(SuiteVersionRow).filter_by(project_id=seeded.project_id).count() == 0


def test_a_gate_failures_problem_lines_are_unchanged() -> None:
    """`output_problems` is read **after** the two lists that already worked."""
    error = AppError(
        "generated test suite violates the source traceability contract",
        details={
            "problems": [
                {"path": "qa[0].source_refs[0]", "kind": "foreign_segment", "detail": "x"}
            ],
            "output_problems": [{"path": "qa.9", "type": "missing", "message": "never read"}],
        },
    )

    lines = TestGenerationService._problem_lines(error)

    assert lines == ["qa[0].source_refs[0]: x"]
    assert not any("never read" in line for line in lines)


# --- 6. what a failed call now records -----------------------------------------


def test_the_failed_call_records_which_contract_it_asked_for(
    db_session: Session, tmp_path: Path
) -> None:
    """A run that cannot say which schema shape it was held to cannot be compared."""
    from app.flow.telemetry import read_run_telemetry

    seeded = seed_approved(db_session)
    service = service_for(
        one_bad_case(seeded),
        one_bad_case(seeded),
        flow_telemetry_dir=str(tmp_path),
    )

    with pytest.raises(LLMError) as exc:
        service.generate(db_session, project_id=seeded.project_id)

    records = read_run_telemetry(tmp_path, exc.value.details["run_id"])
    assert len(records) == 2, "both paid calls are on record"
    assert all(row["status"] == "failed" for row in records)
    assert all(row["purpose"] for row in records)
    # `FakeProvider` reports the contract under its own key; the real seam
    # sets both. Either way the record must not be silently empty of it.
    assert all("response_schema" in row for row in records)


def test_the_suite_schema_is_rebuildable_from_its_fingerprint(
    db_session: Session,
) -> None:
    """What made the production diagnosis possible at all.

    The capture recorded a fingerprint of the schema that was sent, and that
    is what let the failed request be reconstructed offline — the catalogue
    size, the enum, the whole contract — without asking the provider again.
    """
    seeded = seed_approved(db_session)
    service = TestGenerationService(provider=FakeProvider(), settings=settings_for())
    scope = service._load_scope(db_session, project_id=seeded.project_id)
    allowed = tuple(sorted(scope.allowed_segment_ids))

    rebuilt = build_generated_suite_model(
        allowed, enum_max=settings_for().testgen_source_ref_enum_max
    )

    assert schema_fingerprint(gemini_response_schema(rebuilt)) == schema_fingerprint(
        gemini_response_schema(service._suite_schema(scope))
    )


def test_a_developer_case_is_held_to_the_same_contract(
    db_session: Session,
) -> None:
    """Both case lists, so a defect on the quieter side is named too."""
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["developer"] = developer_cases(seeded, count=2)
    payload["developer"][1]["assertions"] = []

    error = reject(suite_schema(seeded, db_session), payload)

    assert any(p["path"] == "developer.1.assertions" for p in error.details["output_problems"])


# --- 7. the second ParcelPilot failure: a value the contract could not hold ----
#
# The fix above made the first failure diagnosable, and the next run proved
# what it was: `qa.5.steps.0.test_data` — "Value error, test_data must not be
# blank" — on this step, in both the first call and the repair:
#
#     "Enter only spaces in Sender name and try to save."   test_data: "   "
#
# The model was right. A whitespace-only input is what a blank-field
# validation test enters, and the repair kept it after being shown the exact
# path and its own rejected response, because every other answer destroyed the
# case. See `app.schemas.testing.QATestStep.test_data`.


def whitespace_input_case(seeded: Seeded) -> dict[str, Any]:
    """A suite whose first case tests a whitespace-only input, truthfully."""
    payload = valid_suite_payload(seeded)
    payload["qa"][0] = {
        **payload["qa"][0],
        "title": "Sender name rejects a whitespace-only value",
        "steps": [
            {
                "action": "Enter only spaces in Sender name and try to save.",
                "target": "sender-name",
                "test_data": "   ",
            }
        ],
    }
    return payload


def test_a_whitespace_only_input_reaches_a_persisted_suite(
    db_session: Session,
) -> None:
    """End to end on the real contract: it parses, passes the gates, is stored."""
    seeded = seed_approved(db_session)
    service = service_for(whitespace_input_case(seeded))

    response = service.generate(db_session, project_id=seeded.project_id)

    assert len(calls_of(service)) == 1, "no repair was needed; it was always valid"
    stored = db_session.query(SuiteVersionRow).filter_by(project_id=seeded.project_id).one()
    step = stored.artifact["qa"][0]["steps"][0]
    assert step["test_data"] == "   ", "stored exactly, padding and all"
    assert response.traceability.ok is True


def test_the_empty_string_is_still_refused_at_the_seam(db_session: Session) -> None:
    """The guard the real `""` failure tripped is untouched."""
    seeded = seed_approved(db_session)
    payload = valid_suite_payload(seeded)
    payload["qa"][0]["steps"][0]["test_data"] = ""

    error = reject(suite_schema(seeded, db_session), payload)

    assert any(
        p["path"] == "qa.0.steps.0.test_data" and p["type"] == "string_too_short"
        for p in error.details["output_problems"]
    )


def test_a_step_that_enters_nothing_still_uses_null(db_session: Session) -> None:
    """Three values, three meanings, and the gate still polices the third."""
    from app.schemas.testing import TestSuite
    from app.testgen.quality import check_quality

    seeded = seed_approved(db_session)
    payload = whitespace_input_case(seeded)
    payload["qa"][0]["steps"][0]["test_data"] = None

    suite = TestSuite.model_validate(payload)
    kinds = [p.kind for p in check_quality(suite)]

    assert "missing_test_data" in kinds, (
        "null for an action that consumes an input is still refused, which is "
        "why the whitespace value had to become expressible"
    )


# --- 8. the prompt and the contract say the same thing ------------------------
#
# Rule 20 of the generation prompt states what `test_data` may be. The
# contract it has to agree with moved when the whitespace refusal was removed,
# so this pins the agreement rather than trusting that two files were edited
# together. No prompt change was needed: rule 20's wording — "either null or a
# non-empty string; `""` is never valid" — is exactly the contract, and the
# model it was written for already supplied the truthful whitespace value.


def test_the_prompt_states_the_contract_the_schema_enforces() -> None:
    """What rule 20 promises is what `QATestStep` actually accepts."""
    from pydantic import ValidationError

    from app.schemas.testing import QATestStep
    from app.testgen.prompt import PROMPT_VERSION, SYSTEM_PROMPT

    assert PROMPT_VERSION == 22, "unchanged: no evidence justified a new version"
    rule = " ".join(SYSTEM_PROMPT.split())
    assert "`test_data` is either null or a non-empty string" in rule
    assert '`""` is never valid' in rule

    # And the contract agrees, value for value.
    assert QATestStep.model_validate({"action": "a"}).test_data is None
    assert QATestStep.model_validate({"action": "a", "test_data": "x"}).test_data == "x"
    assert QATestStep.model_validate({"action": "a", "test_data": " x "}).test_data == " x "
    assert QATestStep.model_validate({"action": "a", "test_data": "  "}).test_data == "  "
    with pytest.raises(ValidationError):
        QATestStep.model_validate({"action": "a", "test_data": ""})


def test_the_prompt_still_demands_an_input_where_one_is_consumed() -> None:
    """The half of rule 20 that the quality gate enforces is unchanged."""
    from app.testgen.prompt import SYSTEM_PROMPT

    rule = " ".join(SYSTEM_PROMPT.split())
    assert "A step that consumes an input must have one, somewhere." in rule
