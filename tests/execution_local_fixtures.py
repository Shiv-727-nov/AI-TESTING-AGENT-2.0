"""A Phase 1 project whose approved suite really runs against a local page.

`tests/execution_fixtures.py` seeds the real DemoBlaze walkthrough, which is the
right fixture for conversion and eligibility but points at a public website.
Executing it would drive a browser at demoblaze.com, which this suite must
never do.

So this module seeds the same *shape* - capture segments, a flow version, a
suite version, the generation run that pins them, and a human approval - for a
two-page application that exists only in `tests/fixtures/execution_html/`. Every
artifact is built through the actual Phase 1 schemas (`Flow`, `TestSuite`,
`SourceSegment`) rather than written as literal JSON, so a fixture that stopped
conforming to the contract would fail at construction rather than produce a
misleading pass.

**The placeholder origin.** The segments cite `http://fixture.local`, which does
not resolve. The test configures a `base_url_override` onto the live fixture
server's ephemeral port, and that rewrite is what makes the pages reachable -
which is deliberate two ways round: it exercises the real Execution Setup
setting, and if the override were ever dropped the cases would fail DNS and be
recorded `ENVIRONMENT_ERROR`. They could not silently pass against something
else.

**What the suite is built to produce**, once converted and run:

| case   | converts to                              | against the fixture |
|--------|------------------------------------------|---------------------|
| QA-001 | click Cart, `url_contains "cart"`        | `PASSED`            |
| QA-002 | click Cart, `text_contains "Your cart is empty"` | `PASSED`    |
| QA-003 | click Cart, `text_contains "Your cart is full"`  | `FAILED` - the assertion does not hold |
| QA-004 | nothing - an inspection naming neither an element nor a text | `BLOCKED` |
| QA-005 | click Cart, `title_contains "Fixture Cart"` | `PASSED`         |
| QA-006 | assert the Cart link is visible          | `PASSED` - exploratory tier |
| QA-007 | assert the Clearance link is visible     | `FAILED` - exploratory tier, the page hides it |
| UT-001 | nothing - a developer case               | `UNSUPPORTED`, never run |
| UT-002 | nothing - a developer case               | `UNSUPPORTED`, never run |

QA-003 is the point of the whole fixture: a failing case must fail *for the
right reason*, classified as the application disagreeing with the test rather
than as the automation being unable to drive it.

Offline: no provider, no network, no browser. Just rows.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.models.approval import ApprovalRecord
from app.models.artifact import FlowVersion, TestCaseVersion
from app.models.document import Document, SourceSegment
from app.models.enums import (
    ApprovalAction,
    ArtifactOrigin,
    ArtifactType,
    ProcessingRunStatus,
    ProjectStatus,
    SourceType,
)
from app.models.processing import ProcessingRun
from app.models.project import Project
from app.models.website import Website
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite

__all__ = [
    "FIXTURE_ORIGIN",
    "HTML_ROOT",
    "LocalExecutionSeed",
    "seed_local_fixture_project",
]

#: Where the fixture pages live. Served by the test, never by this module.
HTML_ROOT = Path(__file__).resolve().parent / "fixtures" / "execution_html"

#: The origin the approved artifacts cite. Unresolvable on purpose - see the
#: module docstring.
FIXTURE_ORIGIN = "http://fixture.local"

#: Expected-result phrasings that the Phase 2 intent reader really converts,
#: each verified against `convert_suite` rather than assumed. What converts is a
#: property of `app.testgen.phase2.intent`, so a fixture that guessed at the
#: wording would silently become a suite of exploratory cases that assert
#: nothing - and a run of those can only ever be `INCONCLUSIVE`, which would
#: make this whole fixture prove nothing.
#:
#:   `_NAVIGATES_TO_CART`  -> url_contains "cart"
#:   `_SHOWS_EMPTY_CART`   -> text_contains "Your cart is empty"
#:   `_SHOWS_FULL_CART`    -> text_contains "Your cart is full"
#:   `_CART_PAGE_TITLE`    -> title_contains "Fixture Cart"
_NAVIGATES_TO_CART = "The application navigates to the cart page (cart.html)"
_SHOWS_EMPTY_CART = 'The cart page shows the text "Your cart is empty"'
_SHOWS_FULL_CART = 'The cart page shows the text "Your cart is full"'
_CART_PAGE_TITLE = 'The page title contains "Fixture Cart"'


@dataclass(frozen=True)
class LocalExecutionSeed:
    """A seeded, approved project whose cases run against the local pages."""

    project_id: uuid.UUID
    suite_version_id: uuid.UUID
    suite_version_no: int
    flow_version_id: uuid.UUID
    flow_version_no: int
    flow: Flow
    suite: TestSuite
    segment_prefix: str

    @property
    def passing_ids(self) -> tuple[str, ...]:
        """Cases built to pass against the fixture."""
        return ("QA-001", "QA-002", "QA-005")

    @property
    def inspection_pass_id(self) -> str:
        """An inspection verified by the element it named, which is there."""
        return "QA-006"

    @property
    def inspection_fail_id(self) -> str:
        """The same shape, against an element the page hides."""
        return "QA-007"

    @property
    def blocked_id(self) -> str:
        """The case the conversion withholds, so no browser ever sees it."""
        return "QA-004"

    @property
    def failing_id(self) -> str:
        """The case built to fail its assertion against the fixture."""
        return "QA-003"

    @property
    def developer_ids(self) -> tuple[str, ...]:
        return tuple(case.test_id for case in self.suite.developer)


# --- the artifacts ------------------------------------------------------------


def _ref(segment_id: str) -> dict[str, Any]:
    return {"segment_id": segment_id, "confidence": "explicit", "inference_reason": None}


def _segments(prefix: str) -> list[dict[str, Any]]:
    """The capture a walkthrough of the two fixture pages would have recorded.

    Shaped exactly as `app.walkthrough` writes it - `observation_kind`,
    `screen_key`, `target_name` / `target_role`, `controls` - because the
    evidence index reads those keys and a fixture that invented its own would
    be testing nothing.
    """
    return [
        {
            "segment_id": f"{prefix}0000",
            "ordinal": 0,
            "source_type": "html",
            "text": (
                'Screen "Fixture Store" at /index.html. Links: Home (current), Cart, '
                "Contact. Visible text: Product Store Everything you need, in one "
                "fixture."
            ),
            "metadata": {
                "url": f"{FIXTURE_ORIGIN}/index.html",
                "screen_key": "home",
                "observation_kind": "screen",
                "observation_index": 0,
                "input_format": "walkthrough",
                "capture_version": 1,
                "controls": [
                    {"name": "Home (current)", "role": "link"},
                    {"name": "Cart", "role": "link"},
                    {"name": "Contact", "role": "link"},
                ],
                "control_count": 3,
            },
        },
        {
            "segment_id": f"{prefix}0001",
            "ordinal": 1,
            "source_type": "html",
            "text": 'On screen "home" the user clicks the "Home (current)" link.',
            "metadata": {
                "url": f"{FIXTURE_ORIGIN}/index.html",
                "screen_key": "home",
                "observation_kind": "action",
                "observation_index": 1,
                "input_format": "walkthrough",
                "capture_version": 1,
                "action": "click",
                "target_name": "Home (current)",
                "target_role": "link",
            },
        },
        {
            "segment_id": f"{prefix}0002",
            "ordinal": 2,
            "source_type": "html",
            "text": 'Screen "home" navigates to screen "index.html" at /index.html.',
            "metadata": {
                "url": f"{FIXTURE_ORIGIN}/index.html",
                "screen_key": "home",
                "observation_kind": "navigation",
                "observation_index": 2,
                "input_format": "walkthrough",
                "capture_version": 1,
                "from_screen_key": "home",
                "trigger_index": 1,
            },
        },
        {
            "segment_id": f"{prefix}0003",
            "ordinal": 3,
            "source_type": "html",
            "text": 'On screen "home" the user clicks the "Cart" link.',
            "metadata": {
                "url": f"{FIXTURE_ORIGIN}/index.html",
                "screen_key": "home",
                "observation_kind": "action",
                "observation_index": 3,
                "input_format": "walkthrough",
                "capture_version": 1,
                "action": "click",
                "target_name": "Cart",
                "target_role": "link",
            },
        },
        {
            "segment_id": f"{prefix}0004",
            "ordinal": 4,
            "source_type": "html",
            "text": 'Screen "home" navigates to screen "cart" at /cart.html.',
            "metadata": {
                "url": f"{FIXTURE_ORIGIN}/cart.html",
                "screen_key": "cart",
                "observation_kind": "navigation",
                "observation_index": 4,
                "input_format": "walkthrough",
                "capture_version": 1,
                "from_screen_key": "home",
                "trigger_index": 3,
            },
        },
        {
            "segment_id": f"{prefix}0005",
            "ordinal": 5,
            "source_type": "html",
            "text": (
                'Screen "Fixture Cart" at /cart.html. Links: Home (current), Cart. '
                "Visible text: Your Cart Your cart is empty"
            ),
            "metadata": {
                "url": f"{FIXTURE_ORIGIN}/cart.html",
                "screen_key": "cart",
                "observation_kind": "screen",
                "observation_index": 5,
                "input_format": "walkthrough",
                "capture_version": 1,
                "controls": [
                    {"name": "Home (current)", "role": "link"},
                    {"name": "Cart", "role": "link"},
                ],
                "control_count": 2,
            },
        },
        {
            "segment_id": f"{prefix}0006",
            "ordinal": 6,
            "source_type": "html",
            "text": (
                "The tester inspected the store page layout and noted that the "
                "tagline renders below the heading. No specific wording was "
                "recorded as required."
            ),
            "metadata": {
                "url": f"{FIXTURE_ORIGIN}/index.html",
                "screen_key": "home",
                "observation_kind": "note",
                "observation_index": 6,
                "input_format": "walkthrough",
                "capture_version": 1,
            },
        },
    ]


def _flow(prefix: str) -> dict[str, Any]:
    """The flow a reconstruction of that capture would have produced."""
    return {
        "schema_version": 1,
        "name": "Fixture Store Flow",
        "description": "Two pages of a local fixture application.",
        "entry_screen_id": "home",
        "screens": [
            {
                "screen_id": "home",
                "name": "Fixture Store",
                "description": "The store landing page.",
                "elements": [
                    {
                        "element_id": "home-link",
                        "label": "Home (current)",
                        "element_type": "link",
                        "required": None,
                        "validations": [],
                        "source_refs": [_ref(f"{prefix}0001")],
                    },
                    {
                        "element_id": "cart-link",
                        "label": "Cart",
                        "element_type": "link",
                        "required": None,
                        "validations": [],
                        "source_refs": [_ref(f"{prefix}0003")],
                    },
                    {
                        # Declared by the flow and hidden on the page, which is
                        # what lets an inspection of it fail as the application
                        # disagreeing with the test rather than as the
                        # automation being unable to find it.
                        "element_id": "clearance-link",
                        "label": "Clearance",
                        "element_type": "link",
                        "required": None,
                        "validations": [],
                        "source_refs": [_ref(f"{prefix}0000")],
                    },
                ],
                "actions": [
                    {
                        "action_id": "click-home-link",
                        "element_id": "home-link",
                        "description": 'On screen "home" the user clicks the "Home (current)" link.',
                        "outcome": None,
                        "source_refs": [_ref(f"{prefix}0001")],
                    },
                    {
                        "action_id": "click-cart-link",
                        "element_id": "cart-link",
                        "description": 'On screen "home" the user clicks the "Cart" link.',
                        "outcome": None,
                        "source_refs": [_ref(f"{prefix}0003")],
                    },
                ],
                "rules": [],
                "source_refs": [_ref(f"{prefix}0000")],
            },
            {
                "screen_id": "cart",
                "name": "Fixture Cart",
                "description": "The cart page.",
                "elements": [
                    {
                        "element_id": "cart-home-link",
                        "label": "Home (current)",
                        "element_type": "link",
                        "required": None,
                        "validations": [],
                        "source_refs": [_ref(f"{prefix}0005")],
                    },
                ],
                "actions": [],
                "rules": [],
                "source_refs": [_ref(f"{prefix}0005")],
            },
        ],
        "navigation": [
            {
                "from_screen_id": "home",
                "to_screen_id": "home",
                "action_id": "click-home-link",
                "condition": None,
                "source_refs": [_ref(f"{prefix}0002")],
            },
            {
                "from_screen_id": "home",
                "to_screen_id": "cart",
                "action_id": "click-cart-link",
                "condition": None,
                "source_refs": [_ref(f"{prefix}0004")],
            },
        ],
        "rules": [],
        "source_refs": [_ref(f"{prefix}0000")],
    }


def _qa_case(
    *,
    test_id: str,
    title: str,
    screen_id: str,
    action: str,
    target: str | None,
    expected: str,
    refs: list[str],
    priority: str = "medium",
    category: str = "positive",
) -> dict[str, Any]:
    return {
        "test_id": test_id,
        "title": title,
        "category": category,
        "test_type": [category],
        "priority": priority,
        "screen_id": screen_id,
        "preconditions": [],
        "steps": [
            {
                "step_number": 1,
                "action": action,
                "target": target,
                "test_data": None,
            }
        ],
        "expected_result": expected,
        "expected_results": [expected],
        "assertions": [],
        "cleanup": [],
        "tags": [],
        "notes": [],
        "status": "NOT_RUN",
        "actual_result": None,
        "objective": None,
        "application_area": None,
        "requirement_reference": None,
        "test_level": None,
        "test_data": None,
        "automation": None,
        "risk": None,
        "evidence_required": [],
        "failure_classification": None,
        "source_refs": [_ref(ref) for ref in refs],
    }


def _suite(prefix: str) -> dict[str, Any]:
    """The approved suite: three executable cases, one that is not, two unit tests."""
    return {
        "qa": [
            _qa_case(
                test_id="QA-001",
                title="Navigate to the cart from the store page",
                screen_id="home",
                action="Click the Cart link",
                target="cart-link",
                expected=_NAVIGATES_TO_CART,
                refs=[f"{prefix}0003", f"{prefix}0004"],
                priority="high",
            ),
            _qa_case(
                test_id="QA-002",
                title="An empty cart says so",
                screen_id="home",
                action="Click the Cart link",
                target="cart-link",
                expected=_SHOWS_EMPTY_CART,
                refs=[f"{prefix}0003", f"{prefix}0005"],
                priority="high",
            ),
            # The expectation here is wrong *about the application*, which is
            # the point: the steps are faithful and drivable, the assertion is
            # a real one, and the claim does not hold. That is a `FAILED` case
            # and nothing else - not an automation error, and certainly not a
            # pass.
            _qa_case(
                test_id="QA-003",
                title="Cart reports items when the cart is empty",
                screen_id="home",
                action="Click the Cart link",
                target="cart-link",
                expected=_SHOWS_FULL_CART,
                refs=[f"{prefix}0003", f"{prefix}0005"],
                priority="critical",
                category="negative",
            ),
            _qa_case(
                test_id="QA-005",
                title="Cart page is titled correctly",
                screen_id="home",
                action="Click the Cart link",
                target="cart-link",
                expected=_CART_PAGE_TITLE,
                refs=[f"{prefix}0003", f"{prefix}0005"],
            ),
            # An inspection with nothing quotable: the conversion produces no
            # runner case, so it is withheld and recorded `BLOCKED`.
            _qa_case(
                test_id="QA-004",
                title="Review the store page layout",
                screen_id="home",
                action="Observe the page layout",
                target=None,
                expected="The layout looks correct to the reviewer",
                refs=[f"{prefix}0006"],
            ),
            # An inspection that *does* name the element to look at. The
            # conversion expresses it as the runner's `assert` step with a
            # selector and no text, which resolves the element uniquely and
            # checks that it is visible. "Cart" is on the page, so this holds.
            _qa_case(
                test_id="QA-006",
                title="Confirm the Cart link is present",
                screen_id="home",
                action="Locate the Cart link",
                target="cart-link",
                expected="The Cart link is visible.",
                refs=[f"{prefix}0003"],
            ),
            # The same shape, against an element the flow declares and the page
            # hides: the check is real, so it fails - and as a product defect,
            # because the element resolved and the claim about it did not hold.
            _qa_case(
                test_id="QA-007",
                title="Confirm the Clearance link is present",
                screen_id="home",
                action="Locate the Clearance link",
                target="clearance-link",
                expected="The Clearance link is visible.",
                refs=[f"{prefix}0000"],
            ),
        ],
        "developer": [
            {
                "test_id": "UT-001",
                "title": "Cart total is zero for an empty cart",
                "component": "CartSummary",
                "function_under_test": "cartTotal",
                "framework": "jest",
                "grounding": "discovery_required",
                "file_path_hint": None,
                "setup": ["Construct an empty cart"],
                "assertions": ["expect(cartTotal([])).toBe(0)"],
                "mocks_needed": [],
                "screen_id": "cart",
                "status": "NOT_RUN",
                "source_refs": [_ref(f"{prefix}0005")],
            },
            {
                "test_id": "UT-002",
                "title": "Empty-cart message is rendered when there are no items",
                "component": None,
                "function_under_test": None,
                "framework": None,
                "grounding": "discovery_required",
                "file_path_hint": None,
                "setup": [],
                "assertions": ['The component renders the text "Your cart is empty"'],
                "mocks_needed": [],
                "screen_id": "cart",
                "status": "NOT_RUN",
                "source_refs": [_ref(f"{prefix}0005")],
            },
        ],
    }


# --- seeding ------------------------------------------------------------------


def seed_local_fixture_project(
    session: Session,
    *,
    name: str | None = None,
    records_url: bool = True,
    website_base_url: str | None = None,
) -> LocalExecutionSeed:
    """Seed the project, as the pipeline would have left it after approval.

    Rows only, in the shapes the real pipeline writes, so the execution path
    exercises the real loaders - `approved_suite` resolving the pin,
    `_pinned_flow`, `_segments` - rather than a stand-in. Flushes; the caller's
    transaction decides what happens next.

    `records_url=False` seeds the *document-sourced* shape instead: every
    other recorded fact is kept - the controls, the screen keys, the flow, the
    suite, the pin, the approval - and only the recorded URL is removed from
    each segment. That is the one variable, so a test using it is testing URL
    resolution and nothing else. It is the shape of a suite reconstructed from
    a specification: a PDF describes an application without saying where it is
    deployed, and every case of such a suite resolved no URL at all until the
    project's own target was consulted.

    `website_base_url` sets `websites.base_url`, which is the project-level
    target that shape then has to fall back on.
    """
    prefix = f"seg_{uuid.uuid4().hex[:6]}_"
    segments = _segments(prefix)
    if not records_url:
        segments = [
            {
                **segment,
                "metadata": {
                    key: value for key, value in segment["metadata"].items() if key != "url"
                },
            }
            for segment in segments
        ]
    flow = Flow.model_validate(_flow(prefix))
    suite = TestSuite.model_validate(_suite(prefix))

    website = Website(
        id=uuid.uuid4(),
        name=f"Fixture Store {uuid.uuid4().hex[:6]}",
        base_url=website_base_url if website_base_url is not None else f"{FIXTURE_ORIGIN}/",
    )
    project = Project(
        id=uuid.uuid4(),
        website_id=website.id,
        name=name or f"Fixture execution {uuid.uuid4().hex[:6]}",
        status=ProjectStatus.TESTS_APPROVED,
    )
    document = Document(
        id=uuid.uuid4(),
        project_id=project.id,
        filename="fixture-store.walkthrough.json",
        source_type=SourceType.HTML,
        storage_path="tests/fixtures/execution_html",
        metadata_={"input_format": "walkthrough"},
    )
    session.add_all([website, project, document])
    session.flush()

    for segment in segments:
        session.add(
            SourceSegment(
                id=uuid.uuid4(),
                document_id=document.id,
                segment_id=segment["segment_id"],
                ordinal=segment["ordinal"],
                text=segment["text"],
                source_type=SourceType.HTML,
                metadata_=segment["metadata"],
            )
        )

    flow_version = FlowVersion(
        id=uuid.uuid4(),
        project_id=project.id,
        version_no=1,
        origin=ArtifactOrigin.AI_GENERATED,
        is_current=True,
        artifact=flow.model_dump(mode="json"),
        created_by="fixture",
    )
    suite_version = TestCaseVersion(
        id=uuid.uuid4(),
        project_id=project.id,
        version_no=1,
        origin=ArtifactOrigin.AI_GENERATED,
        is_current=True,
        artifact=suite.model_dump(mode="json"),
        created_by="fixture",
    )
    session.add_all([flow_version, suite_version])
    session.flush()

    # The generation run is what pins the suite to the flow version it was
    # written against. `app.testgen.flow_pin.pinned_flow` reads
    # `input_summary["flow_version_id"]` off it, so omitting it - or naming the
    # version any other way - makes `approved_suite` refuse, which is the right
    # refusal and would make this fixture useless.
    session.add(
        ProcessingRun(
            id=uuid.uuid4(),
            project_id=project.id,
            status=ProcessingRunStatus.SUCCEEDED,
            test_case_version_id=suite_version.id,
            input_summary={
                "stage": "test_generation",
                "flow_version_id": str(flow_version.id),
            },
        )
    )
    session.add(
        ApprovalRecord(
            id=uuid.uuid4(),
            project_id=project.id,
            artifact_type=ArtifactType.FLOW,
            artifact_version_id=flow_version.id,
            action=ApprovalAction.APPROVED,
            actor="fixture-reviewer",
            comment="Flow approved before generation, as the pipeline requires.",
            created_at=sa.func.clock_timestamp(),
        )
    )
    session.add(
        ApprovalRecord(
            id=uuid.uuid4(),
            project_id=project.id,
            artifact_type=ArtifactType.TEST_CASES,
            artifact_version_id=suite_version.id,
            action=ApprovalAction.APPROVED,
            actor="fixture-reviewer",
            comment="Approved for the execution fixture.",
            created_at=sa.func.clock_timestamp(),
        )
    )
    session.flush()

    return LocalExecutionSeed(
        project_id=project.id,
        suite_version_id=suite_version.id,
        suite_version_no=1,
        flow_version_id=flow_version.id,
        flow_version_no=1,
        flow=flow,
        suite=suite,
        segment_prefix=prefix,
    )
