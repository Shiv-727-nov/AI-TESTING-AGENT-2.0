"""Test-suite review service (M6).

The DB-aware half of human review::

    TestSuiteEditRequest -> parent TestCaseVersion -> review validation
      -> TestCaseVersion (origin = human_edited)

The exact counterpart of `app.flow.review_service.FlowReviewService`, built on
the same shared pieces: `require_current_version` for the concurrency check
(which `app.testgen.versioning` has carried since M5.1 for precisely this
caller), `append_version` for lineage and promotion, and `app.flow.scope` for
the project and segment lookups — those two queries are artifact-agnostic and
are not worth a second copy.

**No model is involved.** A reviewer's edit is accepted or rejected by rules
alone (`app.testgen.review`), so this module imports no provider, no prompt and
no vendor SDK. That is what makes review deterministic: the same edit against
the same parent always produces the same verdict, and no API key, token budget
or network is involved. Nothing here can reach an LLM even by accident.

**What is checked, in order.** The project must exist; `base_version_no` must
name a version *of that project* (`NotFoundError` -> 404); that version must
still be current (`VersionConflictError` -> 409); the suite must be pinned to a
flow version (`NotFoundError` -> 404) and every `screen_id` must name one of
that flow's screens (`TestSuiteValidationError` -> 422); and the candidate must
pass traceability plus the dropped-ref rule against the parent
(`TraceabilityError` -> 422). Only then is anything written, so an invalid edit
can never be persisted.

**The pin is inherited, never re-derived.** `app.testgen.flow_pin` resolves the
flow version the *lineage* was generated against, so editing a suite does not
silently retarget it at whatever flow happens to be approved now. An edit is a
correction of a suite written for one flow, not a new suite for a different
one.

**Versioning is not reimplemented.** `append_version` — the same function
`TestGenerationService` uses — assigns `version_no`, chains
`parent_version_id` and performs the clear-then-promote dance the
non-deferrable unique index requires. The parent row is never rewritten:
`test_case_versions` is append-only and only its `is_current` flag moves, which
is what the database trigger permits.

**Transactions.** Like every service here it flushes and never commits: the
caller owns the transaction, so a rejected edit leaves nothing behind.
"""

import uuid

from sqlalchemy.orm import Session

from app.flow.scope import require_project
from app.models.enums import ArtifactOrigin
from app.schemas.testing import TestSuite
from app.testgen.flow_pin import pinned_flow, suite_citable_ids
from app.testgen.review import validate_edit, validate_screen_ids
from app.testgen.schemas import TestSuiteEditRequest, TestSuiteVersionDetail
from app.testgen.versioning import append_version, require_current_version, version_summary

#: Recorded in `test_case_versions.created_by` when a request names no actor.
#: The column is NOT NULL and authentication does not exist yet, so the edit is
#: attributed to an unidentified human rather than to the AI — the same default
#: `app.flow.review_service` uses, and the counterpart of M5's `ai:{model}`.
DEFAULT_ACTOR = "human"


class TestSuiteReviewService:
    """Turns a reviewer's edit into the next `TestCaseVersion`.

    Stateless and provider-free, so it is constructed with no arguments and
    needs no API key, no settings and no network.
    """

    # Not a pytest test class, despite the name.
    __test__ = False

    def submit_edit(
        self,
        session: Session,
        *,
        project_id: uuid.UUID,
        request: TestSuiteEditRequest,
    ) -> TestSuiteVersionDetail:
        """Validate a human edit and persist it as a new test-suite version.

        Flushes but never commits. Raises `NotFoundError` (unknown project,
        unknown base version, or a lineage not linked to any flow version),
        `VersionConflictError` (the base version is no longer current),
        `TestSuiteValidationError` (a `screen_id` the pinned flow does not
        declare) or `TraceabilityError` (a broken citation, or one the parent
        carried and the edit dropped). No version is written in any of those
        cases.
        """
        project = require_project(session, project_id)
        parent_row = require_current_version(
            session, project_id, request.base_version_no, field="base_version_no"
        )
        parent_suite = TestSuite.model_validate(parent_row.artifact)

        # The flow this lineage was generated against — not the one currently
        # approved. See `app.testgen.flow_pin`.
        pin = pinned_flow(session, project_id=project_id, version=parent_row)

        # Deterministic and pure: the rules, never a model. Both raise before
        # anything is written.
        validate_screen_ids(request.test_suite, flow=pin.flow)
        validate_edit(
            request.test_suite,
            suite_citable_ids(session, project_id=project_id, version=parent_row),
            parent=parent_suite,
        )

        version = append_version(
            session,
            project_id=project.id,
            suite=request.test_suite,
            origin=ArtifactOrigin.HUMAN_EDITED,
            created_by=request.created_by or DEFAULT_ACTOR,
            base_version_no=request.base_version_no,
            # R-18: an edit covers what its parent covered. Dropping this stored
            # NULL, which reads as "the whole flow", so an edited subset suite
            # suddenly claimed screens it never had cases for.
            generation_scope=parent_row.generation_scope,
        )
        session.flush()
        session.refresh(version)

        suite = TestSuite.model_validate(version.artifact)
        return TestSuiteVersionDetail(
            **version_summary(version, suite).model_dump(), test_suite=suite
        )
