"""Shared setup for the M5 test-generation service tests.

Builds a real project with a real approved flow: a website, a project, a
document, segments whose IDs come from `app.core.ids.make_segment_id` (so they
are canonical *and* unique — `source_segments.segment_id` is globally unique,
so a fixed literal would collide between two projects in one test), a
`FlowVersion`, and an `approval_records` row written through the **real**
`FlowApprovalService`. The gate under test is therefore the one production
uses, not a hand-made row.

Everything a provider is scripted to return is built from a `Seeded`, so a
scripted suite always cites the segments that project actually owns.

No provider is constructed and no key is read: every service test injects
`FakeProvider`.
"""

import uuid
from dataclasses import dataclass
from typing import Any

from sqlalchemy.orm import Session

from app.core.ids import make_segment_id
from app.flow.approval_service import FlowApprovalService
from app.flow.schemas import ApprovalRequest, ReviewAction
from app.flow.versioning import append_version as append_flow_version
from app.models import Document, Project, SourceSegment, Website
from app.models.enums import ArtifactOrigin, SourceType
from app.schemas.flow import Flow

SEGMENT_TEXTS = [
    "The login screen has an email field, a password field and a Sign in button.",
    "A malformed email shows the message 'Enter a valid email'.",
    "A password must be at least 8 characters long.",
    "Five consecutive failed sign-ins lock the account for 15 minutes.",
    "After a successful sign-in the user lands on the dashboard.",
]

#: A canonical ID belonging to no document in any seeded project — a foreign
#: citation. Canonical in *shape*, so it exercises `unknown_segment` rather
#: than `malformed_segment_id`.
FOREIGN_SEGMENT_ID = "seg_ff99ee_0007"

#: Not canonical at all, for the malformed-ID gate.
MALFORMED_SEGMENT_ID = "seg-002"


def explicit(seg: str) -> dict[str, Any]:
    return {"segment_id": seg, "confidence": "explicit"}


def inferred(seg: str, reason: str) -> dict[str, Any]:
    return {"segment_id": seg, "confidence": "inferred", "inference_reason": reason}


@dataclass(frozen=True)
class Seeded:
    """A seeded project, and everything a test needs to talk about it."""

    project_id: uuid.UUID
    document_id: uuid.UUID
    #: Canonical IDs of the five seeded segments, in ordinal order.
    segment_ids: tuple[str, ...]
    #: The flow version that was approved. Not necessarily the current one.
    approved_version_id: uuid.UUID
    approved_version_no: int
    flow: Flow

    def seg(self, ordinal: int) -> str:
        """The 1-based `ordinal`-th seeded segment's canonical ID."""
        return self.segment_ids[ordinal - 1]


# --- the flow that gets approved ---------------------------------------------------


def approved_flow_data(seg: Any, *, name: str = "User login") -> dict[str, Any]:
    """A small flow whose screens are `login` and `dashboard`.

    `seg` is a callable mapping an ordinal to a canonical segment ID — normally
    `Seeded.seg`, or a plain lambda before a project exists.
    """
    return {
        "name": name,
        "description": "Sign in and land on the dashboard",
        "entry_screen_id": "login",
        "screens": [
            {
                "screen_id": "login",
                "name": "Login",
                "description": "Email and password sign-in form",
                "elements": [
                    {
                        "element_id": "email",
                        "label": "Email",
                        "element_type": "text_input",
                        "required": True,
                        "validations": [
                            {
                                "description": "Must be a valid email address",
                                "kind": "format",
                                "error_message": "Enter a valid email",
                                "source_refs": [explicit(seg(2))],
                            }
                        ],
                        "source_refs": [explicit(seg(1))],
                    },
                    {
                        "element_id": "password",
                        "label": "Password",
                        "element_type": "password_input",
                        "required": True,
                        "validations": [
                            {
                                "description": "At least 8 characters",
                                "kind": "length",
                                "source_refs": [explicit(seg(3))],
                            }
                        ],
                        "source_refs": [explicit(seg(1))],
                    },
                ],
                "actions": [
                    {
                        "action_id": "submit-login",
                        "description": "Click Sign in",
                        "element_id": None,
                        "outcome": "Credentials are verified",
                        "source_refs": [explicit(seg(1))],
                    }
                ],
                "rules": [
                    {
                        "rule_id": "lockout",
                        "description": "Account locks for 15 minutes after 5 failures",
                        "source_refs": [explicit(seg(4))],
                    }
                ],
                "source_refs": [explicit(seg(1))],
            },
            {
                "screen_id": "dashboard",
                "name": "Dashboard",
                "elements": [],
                "actions": [],
                "rules": [],
                "source_refs": [explicit(seg(5))],
            },
        ],
        "navigation": [
            {
                "from_screen_id": "login",
                "to_screen_id": "dashboard",
                "action_id": "submit-login",
                "condition": "Credentials are valid",
                "source_refs": [explicit(seg(5))],
            }
        ],
        "rules": [],
        "source_refs": [],
    }


def superseding_flow_data(seg: Any) -> dict[str, Any]:
    """A *later* flow with a different screen set, which is never approved.

    Its `login` screen is renamed to `signin`, so a suite generated against it
    would cite screens the approved flow does not declare — which is how a test
    can prove the service read the approved version and not the current one.
    """
    data = approved_flow_data(seg, name="User login, revised")
    data["entry_screen_id"] = "signin"
    data["screens"][0]["screen_id"] = "signin"
    data["screens"][0]["name"] = "Sign in"
    data["navigation"][0]["from_screen_id"] = "signin"
    return data


# --- the suites a provider is scripted to return -----------------------------------


#: The fixture flow's screens, in declaration order. `valid_suite_payload`
#: builds QA cases for each of them, because the service now requires every
#: screen in the approved flow to carry at least
#: `Settings.testgen_min_qa_cases_per_screen` cases.
FIXTURE_SCREEN_IDS = ("login", "dashboard")

#: Mirrors the production default. A fixture that silently fell below it would
#: make every happy-path test fail for a reason unrelated to what it tests.
QA_CASES_PER_SCREEN = 5


def qa_cases_for_screen(s: Seeded, screen_id: str, *, count: int) -> list[dict[str, Any]]:
    """`count` distinct, traceable, compact QA cases for one screen.

    Distinct in substance, not padded: each one names a different kind of check
    — happy path, validation, negative, boundary, state transition — which is
    the coverage the service's per-screen rule exists to require.
    """
    shapes = [
        ("positive", "signs in with valid credentials", "The next screen is shown", 1),
        ("validation", "rejects a malformed email", "'Enter a valid email' is shown", 2),
        ("negative", "rejects a wrong password", "Sign-in fails with an error", 2),
        ("edge", "rejects a seven-character password", "The length rule is enforced", 3),
        ("business_rule", "locks after five failures", "The account locks for 15 minutes", 4),
        ("edge", "preserves form state on refresh", "The entered email survives", 1),
        ("positive", "reaches the dashboard after sign-in", "The dashboard is displayed", 5),
        ("validation", "requires both fields", "Submission is blocked", 1),
    ]
    cases: list[dict[str, Any]] = []
    for index in range(count):
        category, what, outcome, ordinal = shapes[index % len(shapes)]
        cases.append(
            {
                "test_id": f"QA-{screen_id[:4].upper()}-{index + 1:03d}",
                "title": f"{screen_id} {what}",
                "category": category,
                "screen_id": screen_id,
                "preconditions": ["A registered, active user exists"] if index == 0 else [],
                "steps": [
                    {"action": "Enter email", "test_data": "user@example.com"},
                    {"action": "Submit"},
                ],
                "expected_result": outcome,
                # An assertion per case: under the semantic-completeness gate a
                # QA case with none has no verifiable outcome and is rejected,
                # so a fixture standing for *valid* generator output carries one.
                "assertions": [{"assertion": outcome, "verification_method": "screen text"}],
                "behavior_support": "derived",
                "priority": "critical" if index == 0 else "medium",
                # `risk` is owed wherever the case claims critical/high, and
                # the key is always present: the generation contract declares
                # it required-and-nullable so a model must decide rather than
                # leave it out.
                "risk": (
                    {
                        "impact": "sign-in is the entry point to every other screen",
                        "likelihood": "medium",
                        "rationale": "the source states the lockout and validation rules",
                    }
                    if index == 0
                    else None
                ),
                "objective": "verifies the behaviour the approved flow states for this screen",
                "application_area": "authentication",
                "test_level": "UI",
                "source_refs": [explicit(s.seg(ordinal))],
            }
        )
    return cases


def developer_cases(s: Seeded, *, count: int = 2) -> list[dict[str, Any]]:
    """`count` compact, traceable unit cases against backend behaviour."""
    shapes = [
        ("LoginForm", "validateEmail", "validateEmail('x') is False", 2),
        ("PasswordPolicy", "is_long_enough", "is_long_enough('1234567') is False", 3),
        ("LockoutPolicy", "is_locked", "is_locked(attempts=5) is True", 4),
        ("Session", "issue_token", "issue_token(user) returns a token", 5),
    ]
    cases: list[dict[str, Any]] = []
    for index in range(count):
        component, function, assertion, ordinal = shapes[index % len(shapes)]
        cases.append(
            {
                "test_id": f"UT-{index + 1:03d}",
                "title": f"{function} enforces its rule",
                "component": component,
                "function_under_test": function,
                "framework": "pytest",
                "setup": [],
                "assertions": [assertion],
                "mocks_needed": [],
                "screen_id": None,
                "source_refs": [explicit(s.seg(ordinal))],
            }
        )
    return cases


def valid_suite_payload(
    s: Seeded,
    *,
    screens: tuple[str, ...] = FIXTURE_SCREEN_IDS,
    per_screen: int = QA_CASES_PER_SCREEN,
    developer: int = 2,
) -> dict[str, Any]:
    """A suite that passes every gate.

    Traceable, both kinds non-empty, inside the size and shape caps, and — since
    the per-screen coverage rule landed — carrying `per_screen` QA cases for
    every screen the fixture flow declares. The defaults give 10 QA + 2
    developer cases for the two-screen fixture.
    """
    qa: list[dict[str, Any]] = []
    for screen_id in screens:
        qa.extend(qa_cases_for_screen(s, screen_id, count=per_screen))
    return {"qa": qa, "developer": developer_cases(s, count=developer)}


def suite_citing_a_foreign_segment(s: Seeded) -> dict[str, Any]:
    """Traceable in shape, but cites a segment the project does not own."""
    payload = valid_suite_payload(s)
    payload["qa"][0]["source_refs"] = [explicit(FOREIGN_SEGMENT_ID)]
    return payload


def suite_citing_a_malformed_segment(s: Seeded) -> dict[str, Any]:
    payload = valid_suite_payload(s)
    payload["qa"][0]["source_refs"] = [explicit(MALFORMED_SEGMENT_ID)]
    return payload


def suite_with_an_unsourced_case(s: Seeded) -> dict[str, Any]:
    payload = valid_suite_payload(s)
    payload["qa"][0]["source_refs"] = []
    return payload


def suite_with_an_inferred_ref_missing_its_reason(s: Seeded) -> dict[str, Any]:
    payload = valid_suite_payload(s)
    payload["qa"][0]["source_refs"] = [{"segment_id": s.seg(1), "confidence": "inferred"}]
    return payload


def suite_referencing_an_absent_screen(s: Seeded, screen_id: str = "checkout") -> dict[str, Any]:
    """Perfectly traceable, but tests a screen the approved flow never declares."""
    payload = valid_suite_payload(s)
    payload["qa"][1]["screen_id"] = screen_id
    return payload


def qa_only_suite(s: Seeded) -> dict[str, Any]:
    payload = valid_suite_payload(s)
    payload["developer"] = []
    return payload


def developer_only_suite(s: Seeded) -> dict[str, Any]:
    payload = valid_suite_payload(s)
    payload["qa"] = []
    return payload


# --- seeding ------------------------------------------------------------------------


def seed_project(
    db_session: Session,
    *,
    name: str = "Authentication Screens",
    source_type: SourceType = SourceType.PDF,
) -> tuple[uuid.UUID, uuid.UUID, tuple[str, ...]]:
    """A website, a project, a document and five canonically-identified segments.

    `source_type` is settable so a test can seed the *same* normalized segment
    text as a PDF, a transcript or an audio transcription. Every adapter
    converges on `SourceSegment` before generation, so the downstream contract
    must not vary with it — which is a thing to assert, not to assume.
    """
    website = Website(name=f"ShopSphere {uuid.uuid4().hex[:8]}", base_url="https://shopsphere.test")
    project = Project(website=website, name=name, description="Sign-in and recovery")
    db_session.add(project)
    db_session.flush()

    document = Document(
        project_id=project.id,
        filename=f"login-requirements.{source_type.value}",
        source_type=source_type,
        storage_path=f"storage/uploads/login-requirements.{source_type.value}",
        metadata_={"adapter": source_type.value, "origin": "testgen_fixtures"},
    )
    db_session.add(document)
    db_session.flush()

    segment_ids: list[str] = []
    for ordinal, text in enumerate(SEGMENT_TEXTS, start=1):
        seg = make_segment_id(document.id, ordinal)
        segment_ids.append(seg)
        db_session.add(
            SourceSegment(
                document_id=document.id,
                segment_id=seg,
                text=text,
                source_type=source_type,
                ordinal=ordinal,
                page=1,
                metadata_={"page": 1},
            )
        )
    db_session.flush()
    return project.id, document.id, tuple(segment_ids)


def approve_flow(
    db_session: Session,
    project_id: uuid.UUID,
    flow: Flow,
    *,
    actor: str = "human:reviewer",
    origin: ArtifactOrigin = ArtifactOrigin.AI_GENERATED,
) -> uuid.UUID:
    """Append `flow` as a version and approve it through the real service.

    Returns the approved version's id. Uses `FlowApprovalService` unmodified,
    so the `approval_records` row is exactly the one production writes — which
    is the gate the generation service reads.

    `origin` is settable for the one case that needs it: approving a flow whose
    claims cite nothing. `submit_approval` validates traceability, and an
    AI-generated artifact may not carry unsourced claims — a human-edited one
    may, which is how a test builds a project with an approved flow but no
    segments at all.
    """
    version = append_flow_version(
        db_session,
        project_id=project_id,
        flow=flow,
        origin=origin,
        created_by="ai:fake-model-1" if origin is ArtifactOrigin.AI_GENERATED else "human:reviewer",
    )
    FlowApprovalService().submit_approval(
        db_session,
        project_id=project_id,
        request=ApprovalRequest(
            version_no=version.version_no, action=ReviewAction.APPROVED, actor=actor
        ),
    )
    return version.id


def seed_approved(db_session: Session, *, source_type: SourceType = SourceType.PDF) -> Seeded:
    """A project whose flow has been approved — the happy-path starting point."""
    project_id, document_id, segment_ids = seed_project(db_session, source_type=source_type)

    def seg(ordinal: int) -> str:
        return segment_ids[ordinal - 1]

    flow = Flow.model_validate(approved_flow_data(seg))
    version_id = approve_flow(db_session, project_id, flow)
    return Seeded(
        project_id=project_id,
        document_id=document_id,
        segment_ids=segment_ids,
        approved_version_id=version_id,
        approved_version_no=1,
        flow=flow,
    )


def seed_unapproved(db_session: Session) -> Seeded:
    """A project with a current flow version that nobody has approved."""
    project_id, document_id, segment_ids = seed_project(db_session)

    def seg(ordinal: int) -> str:
        return segment_ids[ordinal - 1]

    flow = Flow.model_validate(approved_flow_data(seg))
    version = append_flow_version(
        db_session,
        project_id=project_id,
        flow=flow,
        origin=ArtifactOrigin.AI_GENERATED,
        created_by="ai:fake-model-1",
    )
    return Seeded(
        project_id=project_id,
        document_id=document_id,
        segment_ids=segment_ids,
        approved_version_id=version.id,
        approved_version_no=version.version_no,
        flow=flow,
    )


def generate_suite(
    db_session: Session,
    seeded: Seeded,
    payload: dict[str, Any] | None = None,
) -> Any:
    """Run one offline generation, so a review test has a real suite to edit.

    M6's review, approval and export paths all need a stored
    `TestCaseVersion` *and* the `ProcessingRun` that links it to the flow it
    was generated against — `app.testgen.flow_pin` reads that link, so a
    hand-inserted version would not be a faithful starting point.

    `FakeProvider` only: no API key, no network, no tokens. Returns the
    `GenerateTestsResponse`, whose `test_suite_version.version_no` is 1.
    """
    from app.config import Settings
    from app.testgen.service import TestGenerationService
    from tests.fakes import FakeProvider

    service = TestGenerationService(
        provider=FakeProvider(payload if payload is not None else valid_suite_payload(seeded)),
        settings=Settings(_env_file=None, testgen_max_gap_fill_passes=0),
    )
    return service.generate(db_session, project_id=seeded.project_id)
