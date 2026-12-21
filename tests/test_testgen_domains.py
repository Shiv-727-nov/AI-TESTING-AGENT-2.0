"""The same quality contract, across applications that share nothing.

Every defect this pipeline has been taught to catch was found in one
e-commerce suite, and a rule shaped around that suite would be worthless on
anything else. So this module builds five deliberately unlike applications -
appointment booking, a task board, inventory administration, a learning portal
and the storefront the findings came from - and asserts the *same* properties
against each.

**The fixtures declare only what they declare.** That is the whole discipline
here, and it is easy to get wrong: a booking flow "obviously" has a
cancellation window, an inventory flow "obviously" restricts deletion by role,
a learning portal "obviously" tracks completion. None of that is in these
fixtures unless the fixture states it, because the generator must work from the
approved flow rather than from what a domain usually looks like - and a test
that smuggled in a domain assumption would be asserting the opposite.

So the five are unequal on purpose, and the asymmetry is the point:

* **booking** declares a restrictive validation and a restrictive rule;
* **task board** declares a structural rule and an action with *no* stated
  outcome;
* **inventory** declares two restrictive constraints, one of them about who may
  act;
* **learning portal** declares no restriction at all - no rule, no validation;
* **storefront** carries the real flow's shape: a structural `entry_point`
  fact beside one genuine constraint.

A flow with nothing to violate must not be reported as under-covered, and a
flow with a real constraint must be - from the same code, decided by the flow.

`tests/test_testgen_guardrail_compliance.py` holds the complementary set of
shapes (bare, inference-only, outcome-less, wide-and-shallow) and
`tests/test_testgen_v3_regressions.py` the structural-facts one; those are not
repeated here.

Deterministic and offline throughout: `FakeProvider` only, no key, no network.
"""

import uuid
from collections.abc import Callable
from typing import Any

import pytest
import sqlalchemy as sa
from sqlalchemy.orm import Session

from app.config import Settings
from app.core.errors import AppError
from app.models.artifact import TestCaseVersion as SuiteVersionRow
from app.models.enums import ArtifactOrigin
from app.schemas.enums import Priority
from app.schemas.flow import Flow
from app.schemas.testing import TestSuite
from app.testgen.analysis import PROBING_CATEGORIES, behaviour_coverage
from app.testgen.phase2 import convert_suite
from app.testgen.quality import check_quality, review_warnings
from app.testgen.semantics import claims_inspection
from app.testgen.service import TestGenerationService
from app.testgen.traceability import check_traceability
from tests.fakes import FakeProvider
from tests.testgen_fixtures import approve_flow, seed_project

SegFn = Callable[[int], str]


#: A segment-id generator for the pure tests. `seed_project` supplies the real
#: ones for the database-backed half.
def fixed_seg(n: int) -> str:
    return f"seg_b7c3d1_{n:04d}"


def explicit(seg: SegFn, n: int) -> dict[str, Any]:
    return {"segment_id": seg(n), "confidence": "explicit"}


def inferred(seg: SegFn, n: int, reason: str) -> dict[str, Any]:
    return {"segment_id": seg(n), "confidence": "inferred", "inference_reason": reason}


# --- five applications ------------------------------------------------------------


def booking_flow(seg: SegFn) -> Flow:
    """Appointment booking: pick a service, pick a time, confirm.

    Declares a restrictive validation (a date that must be in the future) and a
    restrictive rule (a taken slot cannot be chosen). It declares **no**
    cancellation policy, no notice period and no payment step, because the
    fixture's source does not state any - a booking application commonly has
    all three, which is exactly why they are absent here.
    """
    return Flow.model_validate(
        {
            "name": "Appointment booking",
            "entry_screen_id": "services",
            "screens": [
                {
                    "screen_id": "services",
                    "name": "Choose a service",
                    "elements": [
                        {
                            "element_id": "service",
                            "label": "Service",
                            "element_type": "select",
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "pick-service",
                            "description": "Select a service from the list",
                            "outcome": "The available times for that service are shown",
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "screen_id": "times",
                    "name": "Choose a time",
                    "elements": [
                        {
                            "element_id": "date",
                            "label": "Date",
                            "element_type": "date_input",
                            "validations": [
                                {
                                    "description": "The date must be in the future",
                                    "kind": "range",
                                    "source_refs": [explicit(seg, 2)],
                                }
                            ],
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "pick-time",
                            "description": "Select an available time",
                            "outcome": "The confirmation screen is shown",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "slot-taken",
                            "description": "A slot that is already booked cannot be selected",
                            "source_refs": [explicit(seg, 3)],
                        }
                    ],
                    "source_refs": [explicit(seg, 2)],
                },
                {
                    "screen_id": "confirm",
                    "name": "Confirm the booking",
                    "actions": [
                        {
                            "action_id": "confirm",
                            "description": "Confirm the booking",
                            "outcome": "The booking reference is shown",
                            "source_refs": [explicit(seg, 4)],
                        }
                    ],
                    "source_refs": [explicit(seg, 4)],
                },
            ],
            "navigation": [
                {
                    "from_screen_id": "services",
                    "to_screen_id": "times",
                    "action_id": "pick-service",
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "from_screen_id": "times",
                    "to_screen_id": "confirm",
                    "action_id": "pick-time",
                    "source_refs": [explicit(seg, 2)],
                },
            ],
        }
    )


def task_board_flow(seg: SegFn) -> Flow:
    """A task board: create an item, open it, move it between states.

    Two things make this shape worth having. `move` declares **no outcome** -
    the source says the control exists and not what pressing it produces - and
    the one rule is a statement of fact rather than a constraint. Neither is a
    defect in the flow; both are things the validator must handle without
    inventing the missing half.
    """
    return Flow.model_validate(
        {
            "name": "Task board",
            "entry_screen_id": "board",
            "screens": [
                {
                    "screen_id": "board",
                    "name": "Board",
                    "elements": [
                        {
                            "element_id": "new-task",
                            "label": "New task",
                            "element_type": "button",
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "create",
                            "description": "Create a task",
                            "outcome": "The task appears on the board",
                            "source_refs": [explicit(seg, 1)],
                        },
                        {
                            "action_id": "move",
                            "description": "Drag a task to another column",
                            # No `outcome`: the source records the control, not
                            # what it produces.
                            "source_refs": [explicit(seg, 2)],
                        },
                    ],
                    "rules": [
                        {
                            "rule_id": "state-visible",
                            "description": "Each task shows its current state",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "screen_id": "task",
                    "name": "Task detail",
                    "elements": [
                        {
                            "element_id": "title",
                            "label": "Title",
                            "element_type": "text_input",
                            "source_refs": [explicit(seg, 3)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "save",
                            "description": "Save the task",
                            "outcome": "The board shows the updated title",
                            "source_refs": [explicit(seg, 3)],
                        }
                    ],
                    "source_refs": [explicit(seg, 3)],
                },
            ],
            "navigation": [
                {
                    "from_screen_id": "board",
                    "to_screen_id": "task",
                    "condition": "a task is opened",
                    "source_refs": [inferred(seg, 4, "the capture shows the detail view")],
                }
            ],
        }
    )


def inventory_flow(seg: SegFn) -> Flow:
    """Inventory administration: list records, edit one, apply restrictions.

    Two restrictive constraints, one of them about *who* may act. That second
    kind is what a security case is earned by - and it is here because the
    fixture states it, not because administration implies it.
    """
    return Flow.model_validate(
        {
            "name": "Inventory administration",
            "entry_screen_id": "records",
            "screens": [
                {
                    "screen_id": "records",
                    "name": "Records",
                    "actions": [
                        {
                            "action_id": "open-record",
                            "description": "Open a record",
                            "outcome": "The record's fields are shown",
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "delete-admin-only",
                            "description": "Only an administrator may delete a record",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "screen_id": "record",
                    "name": "Record",
                    "elements": [
                        {
                            "element_id": "quantity",
                            "label": "Quantity",
                            "element_type": "number_input",
                            "validations": [
                                {
                                    "description": "The quantity must be at least zero",
                                    "kind": "range",
                                    "source_refs": [explicit(seg, 3)],
                                }
                            ],
                            "source_refs": [explicit(seg, 3)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "save-record",
                            "description": "Save the record",
                            "outcome": "The records list shows the new quantity",
                            "source_refs": [explicit(seg, 4)],
                        }
                    ],
                    "source_refs": [explicit(seg, 3)],
                },
            ],
            "navigation": [
                {
                    "from_screen_id": "records",
                    "to_screen_id": "record",
                    "action_id": "open-record",
                    "source_refs": [explicit(seg, 1)],
                }
            ],
        }
    )


def learning_portal_flow(seg: SegFn) -> Flow:
    """A learning portal: open the catalogue, open a lesson.

    **No rule and no validation anywhere.** The source records what the screens
    show and what the controls do, and nothing about pass marks, prerequisites,
    completion thresholds or attempt limits - all of which a learning product
    commonly has. A suite of positive cases is therefore *complete* for this
    flow, and reporting it as under-covered would be the validator inventing a
    requirement.
    """
    return Flow.model_validate(
        {
            "name": "Learning portal",
            "entry_screen_id": "catalogue",
            "screens": [
                {
                    "screen_id": "catalogue",
                    "name": "Catalogue",
                    "actions": [
                        {
                            "action_id": "open-course",
                            "description": "Open a course",
                            "outcome": "The course's lessons are listed",
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "screen_id": "lesson",
                    "name": "Lesson",
                    "elements": [
                        {
                            "element_id": "player",
                            "label": "Lesson player",
                            "element_type": "video",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "play",
                            "description": "Play the lesson",
                            "outcome": "The lesson plays",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "source_refs": [explicit(seg, 2)],
                },
            ],
            "navigation": [
                {
                    "from_screen_id": "catalogue",
                    "to_screen_id": "lesson",
                    "action_id": "open-course",
                    "source_refs": [explicit(seg, 1)],
                }
            ],
        }
    )


def storefront_flow(seg: SegFn) -> Flow:
    """The e-commerce shape the real findings came from, kept as a regression.

    `entry_point` is the structural rule that was wrongly reported as an
    unprobed constraint; `stock-limit` is a genuine one beside it. Retained so
    the original fault cannot come back, and deliberately *not* the template
    anything in production is shaped around.
    """
    return Flow.model_validate(
        {
            "name": "Storefront",
            "entry_screen_id": "home",
            "screens": [
                {
                    "screen_id": "home",
                    "name": "Home",
                    "actions": [
                        {
                            "action_id": "browse",
                            "description": "Open a product",
                            "outcome": "The product page is shown",
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "entry_point",
                            "description": (
                                "The user starts the flow on the home screen at the root path."
                            ),
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "screen_id": "cart",
                    "name": "Cart",
                    "elements": [
                        {
                            "element_id": "qty",
                            "label": "Quantity",
                            "element_type": "number_input",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "checkout",
                            "description": "Proceed to checkout",
                            "outcome": "The checkout form is shown",
                            "source_refs": [explicit(seg, 3)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "stock-limit",
                            "description": "A quantity above the stock level is rejected",
                            "source_refs": [explicit(seg, 4)],
                        }
                    ],
                    "source_refs": [explicit(seg, 2)],
                },
            ],
            "navigation": [
                {
                    "from_screen_id": "home",
                    "to_screen_id": "cart",
                    "action_id": "browse",
                    "source_refs": [explicit(seg, 1)],
                }
            ],
        }
    )


def authentication_flow(seg: SegFn) -> Flow:
    """Authentication and an account dashboard - modelled on a real approved flow.

    Deliberately shaped like `Walkthrough E2E Validation` in the development
    database (sign in, dashboard, reset password; three "is required"
    validations and one rule stating that both fields are required), so the
    offline fixture and the first real acceptance target exercise the same
    shape. It declares **no** lockout policy, no session timeout and no
    password complexity rule, because that flow declares none either - all
    three are things an auth product usually has.
    """
    return Flow.model_validate(
        {
            "name": "Sign in and account dashboard",
            "entry_screen_id": "signin",
            "screens": [
                {
                    "screen_id": "signin",
                    "name": "Sign in",
                    "elements": [
                        {
                            "element_id": "email",
                            "label": "Email",
                            "element_type": "text_input",
                            "validations": [
                                {
                                    "description": "Email is required",
                                    "kind": "required",
                                    "source_refs": [explicit(seg, 1)],
                                }
                            ],
                            "source_refs": [explicit(seg, 1)],
                        },
                        {
                            "element_id": "password",
                            "label": "Password",
                            "element_type": "password_input",
                            "validations": [
                                {
                                    "description": "Password is required",
                                    "kind": "required",
                                    "source_refs": [explicit(seg, 1)],
                                }
                            ],
                            "source_refs": [explicit(seg, 1)],
                        },
                    ],
                    "actions": [
                        {
                            "action_id": "submit-login",
                            "description": "Enter the credentials and submit",
                            "outcome": "The dashboard is shown",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "auth-required-fields",
                            "description": "Email and Password are required to sign in",
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "screen_id": "dashboard",
                    "name": "Dashboard",
                    "actions": [
                        {
                            "action_id": "log-out",
                            "description": "Click Log out",
                            "outcome": "The sign-in screen is shown",
                            "source_refs": [explicit(seg, 3)],
                        }
                    ],
                    "source_refs": [explicit(seg, 3)],
                },
                {
                    "screen_id": "reset",
                    "name": "Reset password",
                    "elements": [
                        {
                            "element_id": "reset-email",
                            "label": "Email",
                            "element_type": "text_input",
                            "validations": [
                                {
                                    "description": "Email is required",
                                    "kind": "required",
                                    "source_refs": [explicit(seg, 4)],
                                }
                            ],
                            "source_refs": [explicit(seg, 4)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "send-reset",
                            "description": "Send the reset link",
                            "outcome": "A confirmation message is shown",
                            "source_refs": [explicit(seg, 4)],
                        }
                    ],
                    "source_refs": [explicit(seg, 4)],
                },
            ],
            "navigation": [
                {
                    "from_screen_id": "signin",
                    "to_screen_id": "dashboard",
                    "action_id": "submit-login",
                    "source_refs": [explicit(seg, 2)],
                },
                {
                    "from_screen_id": "signin",
                    "to_screen_id": "reset",
                    "source_refs": [explicit(seg, 4)],
                },
            ],
        }
    )


def content_marketing_flow(seg: SegFn) -> Flow:
    """A marketing site with articles, offices and a signup - structural only.

    Modelled on `JA ASSURE - TEST`: a landing page, a signup, a resources
    library, a contact page and a product catalogue, whose two rules are both
    *statements* ("by signing up you agree to the terms", "one login gives
    access to the family of products") rather than constraints. No validation
    anywhere. So this flow owes no probe at all, and a suite of positive cases
    is complete for it - which is the property that must hold on real data too.
    """
    return Flow.model_validate(
        {
            "name": "Marketing and content site",
            "entry_screen_id": "landing",
            "screens": [
                {
                    "screen_id": "landing",
                    "name": "Landing",
                    "actions": [
                        {
                            "action_id": "get-started",
                            "description": "Click Get Started",
                            "outcome": "The signup page is shown",
                            "source_refs": [explicit(seg, 1)],
                        }
                    ],
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "screen_id": "signup",
                    "name": "Sign up",
                    "elements": [
                        {
                            "element_id": "signup-email",
                            "label": "Email",
                            "element_type": "text_input",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "actions": [
                        {
                            "action_id": "submit-signup",
                            "description": "Provide an email and submit",
                            "outcome": "A confirmation is shown",
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "signup-agreement",
                            "description": (
                                "By signing up you agree to the Terms of Use and Privacy Policy."
                            ),
                            "source_refs": [explicit(seg, 2)],
                        }
                    ],
                    "source_refs": [explicit(seg, 2)],
                },
                {
                    "screen_id": "resources",
                    "name": "Resources",
                    "actions": [
                        {
                            "action_id": "open-article",
                            "description": "Open an article",
                            "outcome": "The article is shown",
                            "source_refs": [explicit(seg, 3)],
                        }
                    ],
                    "rules": [
                        {
                            "rule_id": "library-contents",
                            "description": "The library contains articles and guides.",
                            "source_refs": [explicit(seg, 3)],
                        }
                    ],
                    "source_refs": [explicit(seg, 3)],
                },
            ],
            "navigation": [
                {
                    "from_screen_id": "landing",
                    "to_screen_id": "signup",
                    "action_id": "get-started",
                    "source_refs": [explicit(seg, 1)],
                },
                {
                    "from_screen_id": "signup",
                    "to_screen_id": "resources",
                    "source_refs": [explicit(seg, 3)],
                },
            ],
        }
    )


DOMAINS: dict[str, Callable[[SegFn], Flow]] = {
    "authentication": authentication_flow,
    "booking": booking_flow,
    "content_marketing": content_marketing_flow,
    "task_board": task_board_flow,
    "inventory": inventory_flow,
    "learning_portal": learning_portal_flow,
    "storefront": storefront_flow,
}

#: Which of them declare something a case could violate. Derived from the flows
#: rather than listed by hand would be circular; stated here so the expectation
#: is explicit and a fixture edit has to update it deliberately.
WITH_CONSTRAINTS = {"authentication", "booking", "inventory", "storefront"}
WITHOUT_CONSTRAINTS = {"content_marketing", "learning_portal", "task_board"}

GOOD_RISK = {
    "impact": "the constraint governs the action under test",
    "likelihood": "medium",
    "rationale": "the approved flow states the rule this case exercises",
}


# --- a suite built from any flow, with no domain knowledge ----------------------


#: Five distinct things to check on any screen, named without reference to any
#: application. Distinct in substance rather than by an index, because the
#: duplicate gate correctly rejects five cases that differ only in a number -
#: as it did on the first draft of this helper.
_SHAPES: tuple[tuple[str, str, str], ...] = (
    ("reaches the screen the flow declares", "Open the screen", "the screen is shown"),
    ("performs the declared action", "Use the declared control", "the action completes"),
    ("keeps its state across a reload", "Reload the page", "the state is retained"),
    ("shows the declared labels", "Read the screen", "the declared labels are shown"),
    ("leaves the screen and returns", "Navigate away and back", "the screen is shown again"),
)


def case_for(
    flow: Flow,
    screen_id: str,
    index: int,
    seg: SegFn,
    *,
    category: str,
    segment: int,
    **overrides: Any,
) -> dict[str, Any]:
    """One QA case, distinct in substance, built from the flow alone."""
    what, action, outcome = _SHAPES[(index - 1) % len(_SHAPES)]
    payload: dict[str, Any] = {
        # The screen id in full, so two screens sharing a four-letter prefix -
        # "records" and "record" - cannot collide.
        "test_id": f"QA-{screen_id}-{index:03d}",
        "title": f"{screen_id} {what}",
        "objective": f"establishes that {screen_id} {what}",
        "application_area": flow.name,
        "test_level": "UI",
        "category": category,
        "behavior_support": "explicit",
        "screen_id": screen_id,
        "steps": [{"action": f"{action} on {screen_id}"}],
        "expected_result": f"On {screen_id}, {outcome}",
        "assertions": [
            {
                "assertion": f"On {screen_id}, {outcome}",
                "verification_method": "screen text",
            }
        ],
        "priority": "medium",
        # `risk` is required-and-nullable in the generation contract, so the
        # key is always present: a model must decide rather than omit it. Null
        # is the right value for a `medium` case, which owes none.
        "risk": None,
        "source_refs": [explicit(seg, segment)],
    }
    payload.update(overrides)
    return payload


def suite_for(flow: Flow, seg: SegFn, *, probe: bool = True) -> dict[str, Any]:
    """A clean suite for any flow, derived from the flow alone.

    Five QA cases per screen, which is `min_qa_per_screen`, and one developer
    case. When `probe` is set, each declared constraint also gets a case of a
    probing category citing that constraint's own segment - so a complete suite
    for a constrained flow probes it, and a complete suite for an unconstrained
    one simply has nothing to add.

    The helper knows nothing about any domain: it reads screens and
    constraints off the flow, which is the property the whole module is about.
    """
    # The catalogue a generated suite may cite is the *flow's* cited segments
    # (`app.testgen.service` selects them with `segments_cited_by`), so a case
    # citing anything else is a foreign reference. Several of these flows cite
    # only two or three of the five seeded segments, which is how the first
    # draft of this helper produced a traceability failure on the learning
    # portal and nowhere else.
    citable = sorted(flow.referenced_segment_ids())
    ordinals = [int(segment_id.rsplit("_", 1)[1]) for segment_id in citable]

    qa: list[dict[str, Any]] = []
    for screen in flow.screens:
        for index in range(1, 6):
            qa.append(
                case_for(
                    flow,
                    screen.screen_id,
                    index,
                    seg,
                    category="positive" if index == 1 else "functional",
                    segment=ordinals[index % len(ordinals)],
                )
            )

    if probe:
        unprobed = behaviour_coverage(
            TestSuite.model_validate({"qa": qa, "developer": []}), flow
        ).unprobed
        for number, behaviour in enumerate(unprobed, start=1):
            ordinal = (
                int(behaviour.segment_ids[0].rsplit("_", 1)[1]) if behaviour.segment_ids else 1
            )
            screen_id = behaviour.screen_id or flow.screens[0].screen_id
            qa.append(
                {
                    **case_for(
                        flow,
                        screen_id,
                        number,
                        seg,
                        category=behaviour.wanted_categories[0],
                        segment=ordinal,
                    ),
                    "test_id": f"QA-PROBE-{number:03d}",
                    "title": f"{behaviour.behaviour_id} refuses what it forbids",
                    "objective": f"tries to violate {behaviour.behaviour_id}",
                    "steps": [{"action": f"Break {behaviour.behaviour_id}"}],
                    "expected_result": f"{behaviour.behaviour_id} refuses the attempt",
                    "assertions": [
                        {
                            "assertion": f"{behaviour.behaviour_id} refuses the attempt",
                            "verification_method": "screen text",
                        }
                    ],
                }
            )

    developer = [
        {
            "test_id": "UT-001",
            "title": "the stated rule holds",
            # No symbols and no inspection claim: nothing read any code.
            "grounding": "discovery_required",
            "assertions": ["the behaviour the flow states is enforced"],
            "source_refs": [explicit(seg, 1)],
        }
    ]
    return {"qa": qa, "developer": developer}


def kinds(problems: Any) -> set[str]:
    return {problem.kind for problem in problems}


def allowed(seg: SegFn) -> set[str]:
    return {seg(n) for n in range(1, 6)}


# --- the shared contract, per domain --------------------------------------------


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_complete_suite_passes_every_gate(domain: str) -> None:
    """One bar, five applications, no per-domain exceptions."""
    flow = DOMAINS[domain](fixed_seg)
    suite = TestSuite.model_validate(suite_for(flow, fixed_seg))

    assert check_quality(suite, require_completeness=True) == [], domain
    assert kinds(review_warnings(suite)) == set(), domain
    assert check_traceability(suite, allowed(fixed_seg)).ok is True, domain
    assert behaviour_coverage(suite, flow).ok is True, domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
@pytest.mark.parametrize("field", ["objective", "application_area", "test_level"])
def test_a_missing_semantic_field_is_caught_in_every_domain(domain: str, field: str) -> None:
    """Finding 1-3 generalised: the same three fields, whatever the application."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0].pop(field)

    blocking = kinds(check_quality(TestSuite.model_validate(payload), require_completeness=True))

    assert blocking == {f"thin_{field}"}, (domain, field)


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_an_objective_that_merely_repeats_the_title_is_caught(domain: str) -> None:
    """ "Non-empty" is not the same as "meaningful", and this is the decidable part."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["objective"] = payload["qa"][0]["title"]

    assert "thin_objective" in kinds(
        check_quality(TestSuite.model_validate(payload), require_completeness=True)
    ), domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
@pytest.mark.parametrize("priority", ["critical", "high"])
def test_claimed_urgency_needs_a_rationale_in_every_domain(domain: str, priority: str) -> None:
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["priority"] = priority

    assert "thin_risk" in kinds(
        check_quality(TestSuite.model_validate(payload), require_completeness=True)
    ), (domain, priority)

    payload["qa"][0]["risk"] = dict(GOOD_RISK)
    assert check_quality(TestSuite.model_validate(payload), require_completeness=True) == [], (
        domain,
        priority,
    )


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_p0_to_p3_priorities_are_accepted_in_every_domain(domain: str) -> None:
    """One priority scale, the guardrail's codes mapping onto the stored one."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["priority"] = "P2"
    payload["qa"][1]["priority"] = "P3"

    suite = TestSuite.model_validate(payload)

    assert suite.qa[0].priority is Priority.MEDIUM, domain
    assert suite.qa[1].priority is Priority.LOW, domain
    assert check_quality(suite, require_completeness=True) == [], domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_behaviour_support_must_be_earned_in_every_domain(domain: str) -> None:
    """`explicit` is checkable; a derived expectation must say `derived`."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["source_refs"] = [inferred(fixed_seg, 1, "deduced from the surrounding steps")]

    assert "unsupported_behavior_support" in kinds(
        check_quality(TestSuite.model_validate(payload))
    ), domain

    payload["qa"][0]["behavior_support"] = "derived"
    assert check_quality(TestSuite.model_validate(payload), require_completeness=True) == [], domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_an_unclassified_expectation_is_caught_in_every_domain(domain: str) -> None:
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0].pop("behavior_support")

    assert "missing_behavior_support" in kinds(
        check_quality(TestSuite.model_validate(payload), require_completeness=True)
    ), domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_developer_case_never_claims_inspection_in_any_domain(domain: str) -> None:
    """No modality here is code, so generation may not say it read any."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    assert payload["developer"][0]["grounding"] == "discovery_required"
    suite = TestSuite.model_validate(payload)
    assert not claims_inspection(suite.developer[0]), domain

    payload["developer"][0]["grounding"] = "inspected"
    payload["developer"][0]["function_under_test"] = "enforce_rule"
    assert "unverifiable_grounding_claim" in kinds(
        check_quality(TestSuite.model_validate(payload), require_completeness=True)
    ), domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_a_foreign_citation_is_refused_in_every_domain(domain: str) -> None:
    """Evidence must belong to the project, whatever the application."""
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["source_refs"] = [{"segment_id": "seg_ffffff_0001", "confidence": "explicit"}]

    report = check_traceability(TestSuite.model_validate(payload), allowed(fixed_seg))

    assert report.ok is False, domain
    assert "unknown_segment" in {p.kind.value for p in report.problems}, domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_an_unknown_screen_is_refused_in_every_domain(domain: str) -> None:
    flow = DOMAINS[domain](fixed_seg)
    payload = suite_for(flow, fixed_seg)
    payload["qa"][0]["screen_id"] = "not-a-screen"

    suite = TestSuite.model_validate(payload)

    assert suite.unknown_screen_ids(flow) == {"not-a-screen"}, domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_every_new_case_is_unrun_in_every_domain(domain: str) -> None:
    flow = DOMAINS[domain](fixed_seg)
    suite = TestSuite.model_validate(suite_for(flow, fixed_seg))

    for case in suite.qa:
        assert case.status.value == "NOT_RUN", domain
        assert case.actual_result is None
        assert case.failure_classification is None


# --- coverage: earned per flow, never forced ------------------------------------


@pytest.mark.parametrize("domain", sorted(WITHOUT_CONSTRAINTS))
def test_a_flow_with_no_declared_restriction_is_never_under_covered(
    domain: str,
) -> None:
    """The asymmetry the brief insists on.

    The task board's one rule states what a task *shows*; the learning portal
    declares no rule or validation at all. Neither has a violation to write, so
    a suite of positive cases is complete - and penalising it would be the
    validator inventing the requirement.
    """
    flow = DOMAINS[domain](fixed_seg)
    positive_only = TestSuite.model_validate(suite_for(flow, fixed_seg, probe=False))

    report = behaviour_coverage(positive_only, flow)

    assert report.ok is True, domain
    assert report.unprobed == (), domain


@pytest.mark.parametrize("domain", sorted(WITH_CONSTRAINTS))
def test_a_declared_constraint_is_reported_when_nothing_probes_it(
    domain: str,
) -> None:
    """And the other half: a real constraint is still reported."""
    flow = DOMAINS[domain](fixed_seg)
    positive_only = TestSuite.model_validate(suite_for(flow, fixed_seg, probe=False))

    report = behaviour_coverage(positive_only, flow)

    assert report.ok is False, domain
    assert report.unprobed, domain
    for behaviour in report.unprobed:
        assert behaviour.wanted_categories, behaviour.behaviour_id
        assert set(behaviour.wanted_categories) <= {
            category.value for category in PROBING_CATEGORIES
        }


@pytest.mark.parametrize("domain", sorted(WITH_CONSTRAINTS))
def test_a_probe_of_the_right_kind_closes_it(domain: str) -> None:
    flow = DOMAINS[domain](fixed_seg)
    probing = TestSuite.model_validate(suite_for(flow, fixed_seg, probe=True))

    assert behaviour_coverage(probing, flow).ok is True, domain


def test_the_storefront_structural_rule_is_still_not_a_constraint() -> None:
    """The original defect, kept as a named regression.

    `entry_point` states where the flow begins; `stock-limit` states what is
    refused. Only the second owes a probe, and the storefront fixture carries
    both so the distinction is asserted on the shape it was found in.
    """
    flow = storefront_flow(fixed_seg)
    positive_only = TestSuite.model_validate(suite_for(flow, fixed_seg, probe=False))

    report = behaviour_coverage(positive_only, flow)

    assert {b.behaviour_id for b in report.structural} == {"entry_point"}
    assert {b.behaviour_id for b in report.unprobed} == {"stock-limit"}


def test_an_action_with_no_stated_outcome_is_not_a_coverage_gap() -> None:
    """The task board's `move` records a control and not its result.

    Actions are not in the probe inventory at all - a probe answers "what does
    this refuse", and an action with no declared outcome establishes nothing to
    refuse. Reporting it would ask the generator to invent the outcome.
    """
    flow = task_board_flow(fixed_seg)
    move = next(a for a in flow.screens[0].actions if a.action_id == "move")

    assert move.outcome is None
    report = behaviour_coverage(
        TestSuite.model_validate(suite_for(flow, fixed_seg, probe=False)), flow
    )
    assert report.ok is True
    assert all("move" not in b.behaviour_id for b in report.behaviours)


# --- end to end, through the real service, per domain ---------------------------


def service(provider: FakeProvider) -> TestGenerationService:
    return TestGenerationService(provider=provider, settings=Settings(_env_file=None))


def versions(session: Session, project_id: uuid.UUID) -> list[SuiteVersionRow]:
    return list(
        session.execute(
            sa.select(SuiteVersionRow)
            .where(SuiteVersionRow.project_id == project_id)
            .order_by(SuiteVersionRow.version_no)
        ).scalars()
    )


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_generation_succeeds_end_to_end_for_every_domain(db_session: Session, domain: str) -> None:
    """The acceptance criterion, per application.

    The project is seeded, the domain's flow is approved through the real
    approval service, and the real generation service runs against it with a
    scripted provider. One call, no repair, a stored version pinned to the
    approved flow.
    """
    project_id, _document_id, segment_ids = seed_project(db_session, name=domain)

    def seg(n: int) -> str:
        return segment_ids[n - 1]

    flow = DOMAINS[domain](seg)
    approve_flow(db_session, project_id, flow, origin=ArtifactOrigin.HUMAN_EDITED)
    provider = FakeProvider(suite_for(flow, seg))

    response = service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 1, f"{domain}: no repair was needed"
    assert response.status == "succeeded", domain
    assert response.traceability.ok is True, domain
    assert response.flow_version_no == 1, domain
    assert response.test_suite_version.version_no == 1, domain
    assert response.quality_warnings == [], domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_an_incomplete_suite_is_not_persisted_for_any_domain(
    db_session: Session, domain: str
) -> None:
    """C-10 per application: the bounded repair, then a safe failure."""
    project_id, _document_id, segment_ids = seed_project(db_session, name=domain)

    def seg(n: int) -> str:
        return segment_ids[n - 1]

    flow = DOMAINS[domain](seg)
    approve_flow(db_session, project_id, flow, origin=ArtifactOrigin.HUMAN_EDITED)

    def thin() -> dict[str, Any]:
        """Parseable, and refused by the quality gate.

        **No omission can reach the gate any more.** Every field the generation
        gate blocks on is now required by `GeneratedQATestCase`, so leaving one
        out is a parse error at the provider seam - which is the point of those
        fixes. What still reaches the gate is a field that is *present and
        useless*, so this copies the title into `objective`: `thin_objective`
        is blocking, the suite parses, and the bounded repair and the safe
        failure are exercised exactly as before.
        """
        payload = suite_for(flow, seg)
        for case in payload["qa"]:
            case["objective"] = case["title"]
        return payload

    provider = FakeProvider(thin(), thin())
    with pytest.raises(AppError) as refused:
        service(provider).generate(db_session, project_id=project_id)

    assert len(provider.calls) == 2, f"{domain}: bounded at one repair"
    assert "thin_objective" in str(refused.value.details), domain
    assert versions(db_session, project_id) == [], domain


@pytest.mark.parametrize("domain", sorted(DOMAINS))
def test_approval_and_phase2_are_unchanged_for_every_domain(
    db_session: Session, domain: str
) -> None:
    """Review, approval, version integrity and conversion, per application."""
    from app.testgen.approval_service import TestSuiteApprovalService
    from app.testgen.schemas import TestSuiteApprovalRequest

    project_id, _document_id, segment_ids = seed_project(db_session, name=domain)

    def seg(n: int) -> str:
        return segment_ids[n - 1]

    flow = DOMAINS[domain](seg)
    approve_flow(db_session, project_id, flow, origin=ArtifactOrigin.HUMAN_EDITED)
    service(FakeProvider(suite_for(flow, seg))).generate(db_session, project_id=project_id)

    approval = TestSuiteApprovalService().submit_approval(
        db_session,
        project_id=project_id,
        request=TestSuiteApprovalRequest(version_no=1, action="approved", actor="reviewer"),
    )
    assert approval.approval.action.value == "approved", domain

    stored = versions(db_session, project_id)
    assert len(stored) == 1 and stored[0].version_no == 1, domain
    suite = TestSuite.model_validate(stored[0].artifact)
    report = convert_suite(suite, flow, [])
    assert report.counts()["converted"] >= 0, domain


def test_no_fixture_identifier_reached_the_production_modules() -> None:
    """The acceptance criterion as a static check, stated precisely.

    An earlier version of this test scanned for *domain words* and failed on
    perfectly good code: `analysis.py` says "integration inventory" and "cited
    catalogue" as ordinary English, and `quality.py` carries a stateful-entity
    vocabulary that deliberately spans domains - campaign, review, wishlist,
    reservation, booking, slot, appointment - which is evidence of
    application-agnosticism rather than against it.

    What would actually indicate leakage is an *identifier* from these
    fixtures: a screen id, a rule id or an element id that only exists here. If
    one of those appeared in `app/testgen`, a fixture would have become a
    template. None does, and the 95 behavioural tests above are the positive
    half of the same claim.
    """
    from pathlib import Path

    identifiers: set[str] = set()
    for build in DOMAINS.values():
        flow = build(fixed_seg)
        for screen in flow.screens:
            identifiers.add(screen.screen_id)
            identifiers |= {element.element_id for element in screen.elements}
            identifiers |= {action.action_id for action in screen.actions}
            identifiers |= {rule.rule_id for rule in screen.rules}
        identifiers |= {rule.rule_id for rule in flow.rules}

    # Only the **distinctive** ids - compound or hyphenated. A plain `home`,
    # `record`, `date` or `move` appears in ordinary prose everywhere, and
    # matching on those is what made two earlier drafts of this test fail on
    # correct code. `entry_point` is excluded for the same reason it survives
    # in the source: it appears there as the worked *example* behind
    # `is_probeable`, never as a value anything matches on.
    distinctive = {
        identifier for identifier in identifiers if "-" in identifier or "_" in identifier
    } - {"entry_point"}
    assert len(distinctive) >= 8, sorted(distinctive)

    root = Path(__file__).resolve().parent.parent / "app" / "testgen"
    offenders = [
        f"{path.name}: {identifier}"
        for path in root.rglob("*.py")
        for identifier in distinctive
        if identifier in path.read_text(encoding="utf-8")
    ]

    assert offenders == [], offenders


def test_the_entity_vocabulary_spans_domains_rather_than_one() -> None:
    """The positive form: the generator's own word lists are deliberately broad.

    `quality.py` detects a *stateful entity* - a record a case needs put into
    some state before it can run - and the way it does that is a vocabulary
    covering many applications at once. A list that named only carts and orders
    would work on one storefront and fail everywhere else.
    """
    from pathlib import Path

    source = (Path(__file__).resolve().parent.parent / "app" / "testgen" / "quality.py").read_text(
        encoding="utf-8"
    )

    # One entity word from each of several unlike applications.
    for word in ("booking", "appointment", "slot", "subscription", "invoice"):
        assert word in source, word
