"""Authentication is declared per project and derived from evidence.

Two defects, both from one cause: there was nowhere for a project to say what
was true of it, so the classifier guessed from a case's prose.

* A case whose purpose was to *exercise* a sign-in form was reported
  `NEEDS_AUTH` and never ran, because its title said "login". The cases most
  certain not to need a prior session were the ones most certain to be refused
  one.
* The profile was the literal `"google"`, so every project on the platform was
  told it needed a Google session whatever it was testing.

The central test here is `test_no_amount_of_prose_can_create_a_requirement`: it
rewrites a case's title, objective, outcome and every step action into the most
authentication-sounding text available and requires the same answer. It is an
invariant, not an example - it fails for *any* future rule that reads those
fields, which is how the defect class is kept closed rather than this instance
of it.
"""

from __future__ import annotations

import pytest

from app.contracts.authentication import (
    AuthenticationPolicy,
    AuthMethod,
    AuthProfile,
    SessionRequirement,
    policy_from_mapping,
)
from app.testgen.phase2.authentication import (
    AuthScenario,
    classify_authentication,
    step_evidence,
)


class _Case:
    """A canonical case, in the shape the classifier reads it."""

    def __init__(self, *, preconditions: tuple[str, ...] = (), **prose: str) -> None:
        self.preconditions = preconditions
        self.title = prose.get("title", "A case")
        self.objective = prose.get("objective", "verify something")
        self.expected_result = prose.get("expected_result", "something happens")
        self.steps = ()


def _policy(**kwargs) -> AuthenticationPolicy:
    defaults = {
        "project_id": "project-a",
        "profiles": {
            "member": AuthProfile(
                name="member",
                provider="acme-sso",
                method=AuthMethod.FORM_CREDENTIALS,
                protected_routes=("/account*", "/orders"),
                signed_out_markers=("Sign in to continue",),
            )
        },
        "default_profile": "member",
    }
    defaults.update(kwargs)
    return AuthenticationPolicy(**defaults)


SIGN_IN_FORM = step_evidence(
    typed_input_types=["email", "password"],
    acted_on=[("textbox", "Email"), ("textbox", "Password"), ("button", "Sign in")],
    submitted=True,
)


# --- 1. the defect, both halves -----------------------------------------------


def test_a_case_that_performs_a_sign_in_does_not_need_a_session() -> None:
    """The case the old classifier refused, and the reason it exists.

    Every prose field says "sign in", because that is what the case is about.
    What decides it is the evidence: the steps typed into a recorded password
    field and a recorded identifier field, which is performing a sign-in, not
    presupposing one.
    """
    case = _Case(
        title="Successful sign in to dashboard",
        objective="Verify that signing in with valid credentials reaches the dashboard",
        expected_result="The user is logged in and sees the dashboard",
    )

    decision = classify_authentication(case, policy=_policy(), steps=SIGN_IN_FORM)

    assert decision.scenario is AuthScenario.PERFORM_LOGIN
    assert decision.requirement.required is False
    assert decision.requirement.satisfied is True


def test_navigating_to_a_login_page_does_not_need_a_session() -> None:
    """The other case the old classifier refused: "Navigate to login from home"."""
    case = _Case(
        title="Navigate to login from home",
        objective="Verify the sign-in link on the landing page opens the login form",
        expected_result="The application navigates to the Sign in screen at /login",
    )

    decision = classify_authentication(
        case,
        policy=_policy(),
        url="https://acme.test/login",
        steps=step_evidence(typed_input_types=[], acted_on=[("link", "Sign in")], submitted=True),
    )

    assert decision.requirement.required is False
    assert decision.signal == "none"


def test_no_profile_is_assumed_for_a_project_that_declares_none() -> None:
    """`"google"` was the answer for every project on the platform."""
    case = _Case(preconditions=("The user is signed in",))

    decision = classify_authentication(case, policy=AuthenticationPolicy(project_id="project-b"))

    assert decision.requirement.required is True
    assert decision.requirement.profile is None
    assert "declares no authentication profile" in decision.requirement.detail


def test_the_profile_is_whatever_the_project_declared() -> None:
    okta = AuthenticationPolicy(
        project_id="project-c",
        profiles={"admin": AuthProfile(name="admin", provider="okta", method=AuthMethod.SSO)},
        default_profile="admin",
    )
    decision = classify_authentication(
        _Case(preconditions=("The user is signed in as an administrator",)), policy=okta
    )
    assert decision.requirement.profile == "admin"
    assert "okta" in decision.requirement.detail


# --- 2. the invariant ----------------------------------------------------------

#: Every authentication-sounding phrase a case could contain. The point is that
#: none of them is read: they are placed in the four fields the old classifier
#: searched, and the answer must not move.
LOUD_PROSE = {
    "title": "Sign in and log in to my account to view watch history",
    "objective": "Log in, authenticate, and open the account settings menu",
    "expected_result": "The user is logged in, authenticated, and signed in to my account",
}


@pytest.mark.parametrize(
    ("preconditions", "steps", "url", "expected_required"),
    [
        pytest.param((), None, "", False, id="nothing-declared"),
        pytest.param((), SIGN_IN_FORM, "", False, id="performs-a-sign-in"),
        pytest.param(("The user is signed in",), None, "", True, id="precondition-says-so"),
        pytest.param((), None, "https://acme.test/orders", True, id="protected-route"),
        pytest.param((), None, "https://acme.test/help", False, id="unprotected-route"),
    ],
)
def test_no_amount_of_prose_can_create_a_requirement(
    preconditions, steps, url, expected_required
) -> None:
    """The invariant. Rewriting every prose field must not move the answer.

    This is what makes the fix structural: a future rule that reads a title,
    an objective, an expected result or a step action fails here, whatever it
    reads them *for*.
    """
    quiet = classify_authentication(
        _Case(preconditions=preconditions), policy=_policy(), url=url, steps=steps
    )
    loud = classify_authentication(
        _Case(preconditions=preconditions, **LOUD_PROSE), policy=_policy(), url=url, steps=steps
    )

    assert quiet.requirement.required is expected_required
    assert loud.requirement.required is quiet.requirement.required
    assert loud.requirement.profile == quiet.requirement.profile
    assert loud.scenario is quiet.scenario
    assert loud.signal == quiet.signal


# --- 3. the scenarios ----------------------------------------------------------


def test_signing_out_needs_a_session_to_sign_out_of() -> None:
    decision = classify_authentication(
        _Case(),
        policy=_policy(),
        steps=step_evidence(
            typed_input_types=[], acted_on=[("button", "Sign out")], submitted=True
        ),
    )
    assert decision.scenario is AuthScenario.LOGOUT
    assert decision.requirement.required is True


def test_registering_an_account_needs_no_session() -> None:
    decision = classify_authentication(
        _Case(),
        policy=_policy(require_all_cases=True),
        steps=step_evidence(
            typed_input_types=["email", "password"],
            acted_on=[("textbox", "Email"), ("button", "Create account")],
            submitted=True,
        ),
    )
    assert decision.scenario is AuthScenario.REGISTRATION
    assert decision.requirement.required is False


def test_an_expired_session_case_needs_a_session() -> None:
    decision = classify_authentication(
        _Case(preconditions=("The session has expired",)), policy=_policy()
    )
    assert decision.scenario is AuthScenario.SESSION_EXPIRY
    assert decision.requirement.required is True


def test_an_unauthorized_access_case_must_not_be_given_a_session() -> None:
    """Supplying one would test the opposite of what the case says."""
    decision = classify_authentication(
        _Case(preconditions=("The user is signed out",)),
        policy=_policy(),
        url="https://acme.test/orders",
    )
    assert decision.scenario is AuthScenario.UNAUTHORIZED_ACCESS
    assert decision.requirement.required is False
    assert "signed out" in decision.evidence[0]


def test_a_project_wide_declaration_adds_a_requirement_evidence_does_not_show() -> None:
    decision = classify_authentication(_Case(), policy=_policy(require_all_cases=True))
    assert decision.requirement.required is True
    assert decision.signal == "project_configuration"


def test_a_project_wide_declaration_still_lets_a_sign_in_be_tested() -> None:
    """Otherwise a project that requires auth could never test its own login."""
    decision = classify_authentication(
        _Case(), policy=_policy(require_all_cases=True), steps=SIGN_IN_FORM
    )
    assert decision.scenario is AuthScenario.PERFORM_LOGIN
    assert decision.requirement.required is False


# --- 4. established, not merely configured --------------------------------------


def test_a_configured_profile_is_not_a_satisfied_one() -> None:
    case = _Case(preconditions=("The user is signed in",))
    unsatisfied = classify_authentication(case, policy=_policy())
    satisfied = classify_authentication(
        case, policy=_policy(), established_profiles=frozenset({"member"})
    )
    assert unsatisfied.requirement.satisfied is False
    assert satisfied.requirement.satisfied is True
    assert satisfied.requirement.blocks is False


def test_a_profile_declaring_no_session_requires_nothing() -> None:
    policy = AuthenticationPolicy(
        project_id="p",
        profiles={
            "public": AuthProfile(
                name="public",
                provider="none",
                method=AuthMethod.NONE,
                session=SessionRequirement.NONE,
            )
        },
        default_profile="public",
    )
    decision = classify_authentication(
        _Case(preconditions=("The user is signed in",)), policy=policy
    )
    assert decision.requirement.required is False


# --- 5. project isolation --------------------------------------------------------


def test_a_policy_refuses_to_answer_about_another_project() -> None:
    """One application's protected routes applied to another's cases would
    produce a `NEEDS_AUTH` indistinguishable from a correct one."""
    policy = _policy()
    assert policy.for_project("project-a") is policy
    with pytest.raises(ValueError, match="belongs to project"):
        policy.for_project("project-b")


def test_the_unattributed_empty_policy_belongs_to_everybody() -> None:
    empty = AuthenticationPolicy()
    assert empty.for_project("anything") is empty
    assert empty.declared is False


def test_two_projects_keep_their_own_providers() -> None:
    a = _policy()
    b = AuthenticationPolicy(
        project_id="project-b",
        profiles={"member": AuthProfile(name="member", provider="auth0")},
        default_profile="member",
    )
    case = _Case(preconditions=("The user is signed in",))
    assert "acme-sso" in classify_authentication(case, policy=a).requirement.detail
    assert "auth0" in classify_authentication(case, policy=b).requirement.detail


# --- 6. the declaration validates itself -------------------------------------------


@pytest.mark.parametrize(
    ("payload", "fragment"),
    [
        ({"default_profile": "ghost"}, "is not declared"),
        ({"require_all_cases": True}, "nothing says which sign-in"),
        (
            {
                "require_all_cases": True,
                "profiles": [
                    {"name": "a", "provider": "x"},
                    {"name": "b", "provider": "y"},
                ],
            },
            "none is the default",
        ),
        ({"profiles": [{"name": "a", "provider": "  "}]}, "names no provider"),
        (
            {"profiles": [{"name": "a", "provider": "x", "session": "fresh"}]},
            "states no window",
        ),
        (
            {
                "profiles": [
                    {"name": "a", "provider": "x", "protected_routes": ["/admin"]},
                    {"name": "b", "provider": "y", "protected_routes": ["/admin"]},
                ]
            },
            "claimed by both",
        ),
    ],
)
def test_an_unusable_declaration_says_what_is_wrong_with_it(payload, fragment) -> None:
    problems = policy_from_mapping(payload).problems()
    assert any(fragment in problem for problem in problems), problems


def test_a_sound_declaration_has_no_problems() -> None:
    assert _policy().problems() == []
    assert policy_from_mapping(None).problems() == []
    assert policy_from_mapping({}).problems() == []


def test_unreadable_stored_data_becomes_the_empty_policy_rather_than_an_error() -> None:
    """A stored policy is operator data read back from JSONB; a readiness
    request must not crash on one written by an older version."""
    assert policy_from_mapping("not a mapping").profiles == {}  # type: ignore[arg-type]
    assert policy_from_mapping({"profiles": "nonsense"}).profiles == {}
    assert policy_from_mapping({"profiles": [{"provider": "x"}]}).profiles == {}
    recovered = policy_from_mapping({"profiles": [{"name": "a", "provider": "x", "method": "???"}]})
    assert recovered.profiles["a"].method is AuthMethod.FORM_CREDENTIALS


# --- 7. protected routes ------------------------------------------------------------


@pytest.mark.parametrize(
    ("pattern", "url", "covered"),
    [
        ("/account*", "https://acme.test/account", True),
        ("/account*", "https://acme.test/account/settings", True),
        ("/account*", "https://acme.test/accounts-payable", True),
        ("/orders", "https://acme.test/orders", True),
        ("/orders", "https://acme.test/orders/17", False),
        ("/orders", "https://acme.test/orders/", True),
        ("/orders", "https://acme.test/help", False),
        ("/orders", "", False),
    ],
)
def test_a_route_is_matched_on_its_path(pattern, url, covered) -> None:
    profile = AuthProfile(name="p", provider="x", protected_routes=(pattern,))
    assert (profile.protects(url) is not None) is covered


def test_the_protecting_profile_is_named_in_the_reason() -> None:
    """A `NEEDS_AUTH` that does not say which sign-in sends an operator
    looking through every one of them."""
    decision = classify_authentication(
        _Case(), policy=_policy(), url="https://acme.test/account/settings"
    )
    assert decision.requirement.profile == "member"
    assert decision.signal == "protected_route"
    assert "/account*" in decision.evidence[0]
