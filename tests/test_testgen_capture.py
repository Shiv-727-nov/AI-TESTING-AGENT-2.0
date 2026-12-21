"""A rejected test suite must survive its own rollback.

Offline. Files are written to `tmp_path` and read back off disk, because the
question is whether the draft survives serialization — the step that lost it.

The gap: a rejected suite is rolled back whole (the run row, the `llm_calls`
rows and the draft), so when a 69-case CampusOne generation was refused over ten
executability problems on 2026-10-24 nothing survived.
`tests/test_testgen_executability.py` has to reconstruct those cases from a bug
report, which is the cost of not having this.
"""

import json
from pathlib import Path
from typing import Any

import pytest

from app.core.errors import TestSuiteQualityError
from app.testgen.capture import (
    CAPTURE_VERSION,
    MAX_PROBLEMS,
    PHASES,
    SUBDIRECTORY,
    RejectedSuite,
    capture_filename,
    sanitized_diagnostic,
    write_rejected_suite,
)

#: Must never appear in a capture file, under any key.
SECRET = "AIzaSyTHIS-IS-NOT-A-REAL-KEY-0123456789"


def problems() -> list[dict[str, Any]]:
    return [
        {
            "path": "qa[1].preconditions",
            "test_id": "QA-002",
            "kind": "unreproducible_precondition",
            "detail": "the case depends on a 'Locked account' state",
            "severity": "error",
        },
        {
            "path": "qa[2].steps[0]",
            "test_id": "QA-003",
            "kind": "missing_test_data",
            "detail": "the action 'Enter incorrect password four times' consumes an input",
            "severity": "error",
        },
    ]


def rejection() -> TestSuiteQualityError:
    """The error the gate raises, with the context a real call carries."""
    return TestSuiteQualityError(
        "generated test suite is not executable as written",
        details={
            "provider": "gemini",
            "model": "gemini-3-flash-preview",
            "problem_count": 10,
            "quality_problems": problems(),
            # Context a real call carries that must NOT be captured.
            "api_key": SECRET,
            "prompt": "the full prompt including the whole specification",
        },
        problems=["qa[1].preconditions (QA-002): ..."],
    )


def attempt(**overrides: Any) -> RejectedSuite:
    base: dict[str, Any] = {
        "project_id": "d68c4c83-e703-46ae-9726-4c16e8f56b5c",
        "run_id": "b8b496ef-6b72-4429-ae1e-52d1d4bee62f",
        "attempt": 0,
        "stage": "test_generation",
        "phase": "initial_validation",
        "error_type": "TestSuiteQualityError",
        "error_code": "test_suite_quality_error",
        "error_message": "generated test suite is not executable as written",
        "problems": problems(),
        "prompt_version": 22,
        "provider": "gemini",
        "model": "gemini-3-flash-preview",
        "segment_count": 137,
        "directive_count": 6,
        "environment": {
            "provisioned": 2,
            "simulations": 0,
            "thresholds": 1,
            "conventions": 1,
            "identifiers": ["STU-20481"],
            "cited_segments": ["seg_1b36be_0021", "seg_1b36be_0030"],
        },
        "diagnostic": sanitized_diagnostic(rejection()),
        "draft_suite": {"qa": [{"test_id": "QA-002", "title": "Locked account"}]},
    }
    base.update(overrides)
    return RejectedSuite(**base)


def written(tmp_path: Path, **overrides: Any) -> dict[str, Any]:
    path = write_rejected_suite(tmp_path, attempt(**overrides))
    return json.loads(path.read_text(encoding="utf-8"))


# --- the draft survives ------------------------------------------------------------


def test_the_rejected_draft_is_preserved(tmp_path: Path) -> None:
    """The artifact nothing else keeps."""
    document = written(tmp_path)

    assert document["draft_suite"]["qa"][0]["test_id"] == "QA-002"


def test_the_problems_are_preserved_with_paths_and_kinds(tmp_path: Path) -> None:
    document = written(tmp_path)

    rows = document["error"]["problems"]
    assert [row["path"] for row in rows] == ["qa[1].preconditions", "qa[2].steps[0]"]
    assert {row["kind"] for row in rows} == {
        "unreproducible_precondition",
        "missing_test_data",
    }
    assert document["error"]["problem_count"] == 2
    assert document["error"]["problems_truncated"] is False


def test_the_run_and_stage_are_identified(tmp_path: Path) -> None:
    document = written(tmp_path)

    assert document["run_id"] == "b8b496ef-6b72-4429-ae1e-52d1d4bee62f"
    assert document["project_id"] == "d68c4c83-e703-46ae-9726-4c16e8f56b5c"
    assert document["stage"] == "test_generation"
    assert document["attempt"] == 0


@pytest.mark.parametrize("phase", PHASES)
def test_every_phase_is_recordable(tmp_path: Path, phase: str) -> None:
    """Which of deterministic repair, model repair or final validation failed."""
    document = written(tmp_path, phase=phase)

    assert document["phase"] == phase


def test_the_prompt_and_model_versions_are_recorded(tmp_path: Path) -> None:
    document = written(tmp_path)

    assert document["prompt_version"] == 22
    assert document["provider"] == "gemini"
    assert document["model"] == "gemini-3-flash-preview"
    assert document["segment_count"] == 137
    assert document["directive_count"] == 6


def test_the_environment_contract_metadata_is_recorded(tmp_path: Path) -> None:
    """The first question a state problem raises: was the model even told?"""
    document = written(tmp_path)

    env = document["environment"]
    assert env["provisioned"] == 2
    assert env["simulations"] == 0
    assert "seg_1b36be_0030" in env["cited_segments"]


def test_the_sanitized_diagnostic_is_recorded(tmp_path: Path) -> None:
    document = written(tmp_path)

    diagnostic = document["error"]["diagnostic"]
    assert diagnostic["kind"] == "schema_validation"
    assert diagnostic["failure_reason"] == "validation_failed"
    # Repairable, which is what `TestSuiteQualityError` is: one bounded re-ask.
    # `TestSuiteSizeError` is the sibling that is not, and the capture records
    # whichever it was rather than deciding.
    assert diagnostic["repairable"] is True
    assert diagnostic["retryable"] is False, "nothing upstream failed"


# --- nothing leaks ------------------------------------------------------------------


def test_no_credential_reaches_the_capture(tmp_path: Path) -> None:
    """`api_key` is withheld because it is not allowlisted, not because it was
    matched and stripped."""
    path = write_rejected_suite(tmp_path, attempt())
    blob = path.read_text(encoding="utf-8")

    assert SECRET not in blob
    assert "AIzaSy" not in blob
    assert "api_key" not in blob


def test_no_prompt_text_reaches_the_capture(tmp_path: Path) -> None:
    """The prompt contains the whole specification and is not a diagnostic."""
    path = write_rejected_suite(tmp_path, attempt())
    blob = path.read_text(encoding="utf-8")

    assert "the full prompt including" not in blob
    assert "prompt" not in json.loads(blob)["error"]["diagnostic"]["evidence"]


def test_the_document_has_exactly_the_named_keys(tmp_path: Path) -> None:
    """An allowlist, not a filter: every key is named in `to_document`."""
    document = written(tmp_path)

    assert set(document) == {
        "capture_version",
        "captured_at",
        "project_id",
        "run_id",
        "attempt",
        "stage",
        "phase",
        "prompt_version",
        "provider",
        "model",
        "segment_count",
        "directive_count",
        "environment",
        "error",
        "repairs_applied",
        "draft_suite",
        # The provider's refused text, for the failure where no draft exists.
        # A schema rejection never produces a suite object, and without this
        # the capture of that failure held only counts.
        "raw_output",
    }
    assert set(document["error"]) == {
        "type",
        "code",
        "message",
        "problem_count",
        "problems_truncated",
        "problems",
        "diagnostic",
    }
    assert document["capture_version"] == CAPTURE_VERSION == 1


def test_no_exception_repr_reaches_the_capture(tmp_path: Path) -> None:
    document = written(tmp_path)

    blob = json.dumps(document)
    assert "Traceback" not in blob
    assert "TestSuiteQualityError(" not in blob, "the type name, never the repr"
    assert document["error"]["type"] == "TestSuiteQualityError"


def test_the_problem_list_is_bounded(tmp_path: Path) -> None:
    """A suite can fail every case; a diagnostic must not fill a disk."""
    many = [dict(problems()[0], test_id=f"QA-{i:03d}") for i in range(MAX_PROBLEMS + 50)]

    document = written(tmp_path, problems=many)

    assert len(document["error"]["problems"]) == MAX_PROBLEMS
    assert document["error"]["problem_count"] == MAX_PROBLEMS + 50
    assert document["error"]["problems_truncated"] is True


# --- files and isolation ------------------------------------------------------------


def test_captures_land_in_their_own_subdirectory(tmp_path: Path) -> None:
    """A rejected suite and a rejected flow never share a listing."""
    path = write_rejected_suite(tmp_path, attempt())

    assert path.parent == tmp_path / SUBDIRECTORY
    assert path.suffix == ".json"


def test_the_filename_identifies_the_run_attempt_and_phase(tmp_path: Path) -> None:
    name = capture_filename(attempt(attempt=1, phase="after_model_repair"))

    assert "b8b496ef" in name
    assert "attempt1" in name
    assert "after_model_repair" in name
    assert name.endswith(".json")


def test_two_captures_in_the_same_run_do_not_collide(tmp_path: Path) -> None:
    first = write_rejected_suite(tmp_path, attempt())
    second = write_rejected_suite(tmp_path, attempt())

    assert first != second
    assert len(list((tmp_path / SUBDIRECTORY).iterdir())) == 2


def test_a_stray_id_cannot_escape_the_directory(tmp_path: Path) -> None:
    """`..` and separators are replaced, so a path cannot be traversed."""
    name = capture_filename(attempt(run_id="../../etc/passwd"))

    assert ".." not in name
    assert "/" not in name and "\\" not in name


def test_a_draft_may_be_absent(tmp_path: Path) -> None:
    """A provider that failed produced no suite; the problems still matter."""
    document = written(tmp_path, draft_suite=None)

    assert document["draft_suite"] is None
    assert document["error"]["problem_count"] == 2


def test_the_helper_returns_none_rather_than_raising() -> None:
    """A diagnostic must never replace the error it was explaining."""

    class Hostile(Exception):
        @property
        def details(self) -> dict:
            raise RuntimeError("details cannot be read")

    assert sanitized_diagnostic(Hostile()) is None


def test_the_refused_text_is_kept_when_no_draft_parsed(tmp_path: Path) -> None:
    """A suite Pydantic refused never became an object; the text is all there is.

    The ParcelPilot refusal had exactly this shape - `draft_suite: null` and a
    capture that could name no field - so the text the provider kept is now
    written beside the problems that describe it.
    """
    write_rejected_suite(
        tmp_path,
        RejectedSuite(
            project_id="p",
            run_id="r",
            attempt=0,
            stage="test_generation",
            phase="initial_validation",
            error_type="LLMError",
            error_code="llm_error",
            error_message="provider output did not match the requested schema",
            problems=[{"path": "qa.3.objective", "type": "missing"}],
            draft_suite=None,
            raw_output='{"qa": [{"test_id": "QA-001"}]}',
        ),
    )

    document = json.loads(min(tmp_path.glob("testgen/*.json")).read_text(encoding="utf-8"))
    assert document["draft_suite"] is None
    assert document["raw_output"] == '{"qa": [{"test_id": "QA-001"}]}'


def test_the_refused_text_is_absent_by_default(tmp_path: Path) -> None:
    """A gate failure has a parsed draft, so it writes no second copy."""
    assert written(tmp_path)["raw_output"] is None
