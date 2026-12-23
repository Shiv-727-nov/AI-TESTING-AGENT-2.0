"""Does this case need a session that already exists — decided from evidence.

This replaces `app.testgen.phase2.protection`'s regular expression over a case's
prose. The old rule read `login` or `sign in` anywhere in a title, objective,
expected result or step action and concluded that the case needed an
authenticated session. A case whose entire purpose is to *exercise* a sign-in
form says "sign in" in every one of those fields, so the cases most certain not
to need a prior session were exactly the ones most certain to be refused one.

**The distinction that was missing.** "Performs a sign-in" and "presupposes a
sign-in" are opposite states and the old signal could not tell them apart,
because both are written in the same words. They are told apart here by what
the case *does* and where it *is*, which is evidence:

* a case whose steps enter credentials into recorded password and identifier
  controls is **performing** a sign-in - it needs no session, and requiring one
  would make the sign-in untestable;
* a case whose target route the project declares protected is **behind** a
  sign-in, whatever its prose says;
* a case whose own `preconditions` state a signed-in user is taken at its word,
  because that is the case author speaking rather than a pattern guessing.

**Four signals, strongest first, and prose is not one of them.**

1. **Project configuration.** `require_all_cases` declares that every case runs
   signed in. The only signal that can add a requirement to a case whose
   evidence shows none, and it is a human declaration about one project.
2. **Protected-route evidence.** The case's resolved URL matches a route the
   project declared behind a profile. A statement about the application, from
   the application's owner.
3. **The case's own precondition.** A `preconditions` entry naming the signed-in
   *state*. Prompt rule 31 asks a generator to write exactly this, in these
   words, as its own entry - so the channel exists and is the one to read.
4. **Nothing.** The answer is no. A project with no declaration has no
   authenticated cases, which is correct for most projects and costs nothing.

**Scenarios, because "needs auth" is not one question.** A sign-in flow has at
least seven distinct test shapes and they do not share an answer. They are
classified here so a report can say *which* shape a case is, and so that the
requirement follows from the shape rather than from a keyword.

Pure: no network, no browser, no database, no environment.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from enum import StrEnum
from typing import Any

from app.contracts.authentication import (
    AuthenticationPolicy,
    AuthProfile,
    SessionRequirement,
)
from app.testgen.phase2.gate import AuthRequirement

__all__ = ["AuthDecision", "AuthScenario", "classify_authentication"]


class AuthScenario(StrEnum):
    """Which authentication-shaped thing a case is, if any."""

    #: Not about authentication at all.
    NONE = "none"
    #: Exercises the sign-in form itself - validation, field requirements,
    #: error messages - without necessarily completing a sign-in.
    LOGIN_FORM = "login_form"
    #: Signs in: enters credentials and submits them. Needs **no** prior
    #: session, and requiring one is what made the sign-in untestable.
    PERFORM_LOGIN = "perform_login"
    #: Acts on a page that is behind a sign-in. Needs a session.
    AUTHENTICATED_PAGE = "authenticated_page"
    #: Signs out. Needs a session to sign out *of*.
    LOGOUT = "logout"
    #: Checks what happens when a session has expired. Needs one that can be
    #: expired, so it needs a session.
    SESSION_EXPIRY = "session_expiry"
    #: Checks that a protected route refuses a signed-out visitor. Needs
    #: **no** session - supplying one would test the opposite.
    UNAUTHORIZED_ACCESS = "unauthorized_access"
    #: Creates an account. Needs no session.
    REGISTRATION = "registration"

    @property
    def presupposes_session(self) -> bool:
        """Whether this shape needs a session to already exist."""
        return self in {
            AuthScenario.AUTHENTICATED_PAGE,
            AuthScenario.LOGOUT,
            AuthScenario.SESSION_EXPIRY,
        }

    @property
    def establishes_session(self) -> bool:
        """Whether this shape obtains a session rather than needing one."""
        return self in {AuthScenario.PERFORM_LOGIN, AuthScenario.REGISTRATION}


#: Control roles that carry a secret. Read from the capture's own
#: `input_type`, which Chromium reported - never guessed from a label, because
#: a field labelled "Password hint" is not a password field.
_SECRET_INPUT_TYPES = frozenset({"password"})

#: Input types that identify a user. A sign-in needs one of these *and* a
#: secret; a lone email field is a newsletter box.
_IDENTIFIER_INPUT_TYPES = frozenset({"email", "text", "tel", "number"})

#: A precondition that states the signed-in *state*. The same narrow pattern
#: the old module used for preconditions, kept because that use was correct:
#: it reads a statement the case author made in the field meant for it. It is
#: **not** applied to titles, objectives, expected results or step actions.
_PRECONDITION_SIGNED_IN = re.compile(
    r"\b(?:"
    r"(?:is |are |be |being |already )?(?:logged|signed)[ -]?in"
    r"|authenticated(?: user| session| state)?"
    r"|valid (?:session|login|credentials)"
    r"|user account is (?:active|available)"
    r")\b",
    re.IGNORECASE,
)

#: A precondition stating the session has expired or been invalidated.
_PRECONDITION_EXPIRED = re.compile(
    r"\b(?:session (?:has )?(?:expired|timed out|is invalid)|expired (?:session|token)"
    r"|after the session (?:expires|times out))\b",
    re.IGNORECASE,
)

#: A precondition stating that the user is *not* signed in. Read so an
#: unauthorized-access case can say so and be believed, which is the only way
#: that shape can be expressed without a keyword over its title.
_PRECONDITION_SIGNED_OUT = re.compile(
    r"\b(?:(?:is |are |be |being )?(?:logged|signed)[ -]?out"
    r"|not (?:logged|signed)[ -]?in|without a (?:session|valid session)"
    r"|anonymous (?:user|visitor)|unauthenticated)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class AuthDecision:
    """What this case is, authentication-wise, and what it therefore needs."""

    scenario: AuthScenario
    requirement: AuthRequirement
    #: Which of the four signals decided it, named so a reader can audit it.
    signal: str = "none"
    #: What the signal actually was, quoted.
    evidence: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "scenario": self.scenario.value,
            "signal": self.signal,
            "evidence": list(self.evidence),
            **self.requirement.to_dict(),
        }


@dataclass(frozen=True)
class _StepEvidence:
    """What a case's steps were observed to do, from resolved controls only."""

    #: Input types of the controls its steps typed into.
    typed_into: frozenset[str] = frozenset()
    #: `(role, name)` of every control its steps acted on.
    acted_on: tuple[tuple[str, str], ...] = ()
    #: True when a step submitted or clicked something after typing a secret.
    submitted: bool = False

    @property
    def enters_credentials(self) -> bool:
        """Whether the steps typed a secret *and* an identifier.

        Both, because a password field alone could be a change-password form
        and an email field alone could be a newsletter sign-up. A sign-in is
        the pair.
        """
        return bool(self.typed_into & _SECRET_INPUT_TYPES) and bool(
            self.typed_into & _IDENTIFIER_INPUT_TYPES
        )


def _preconditions(case: Any) -> tuple[str, ...]:
    values = getattr(case, "preconditions", ()) or ()
    return tuple(value for value in values if isinstance(value, str) and value.strip())


def _acts_on_named(evidence: _StepEvidence, pattern: re.Pattern[str]) -> str | None:
    """The first control this case acted on whose *recorded name* matches.

    Reading a control's name is not reading prose: the name came from the
    accessibility tree, so "Sign out" here is a button Chromium reported, not
    a word somebody wrote in a title.
    """
    for role, name in evidence.acted_on:
        if pattern.search(name):
            return f"{role} {name!r}"
    return None


#: Recorded control names that mean "this ends a session". Matched against the
#: accessible name of a control the case acts on - evidence, not prose.
_SIGN_OUT_CONTROL = re.compile(r"\b(?:sign|log)[ -]?out\b|\blogout\b", re.IGNORECASE)

#: Recorded control names that mean "this creates an account".
_REGISTER_CONTROL = re.compile(
    r"\b(?:register|sign[ -]?up|create (?:an )?account)\b", re.IGNORECASE
)


def step_evidence(
    *, typed_input_types: Iterable[str], acted_on: Iterable[tuple[str, str]], submitted: bool
) -> _StepEvidence:
    """Build the step evidence a caller collected while resolving locators.

    Collected by the conversion, which is the only layer that knows which
    control each step actually resolved to. Passing it in keeps this module
    pure and keeps the conversion the single place that resolves a target.
    """
    return _StepEvidence(
        typed_into=frozenset(value.strip().lower() for value in typed_input_types if value),
        acted_on=tuple((role, name) for role, name in acted_on),
        submitted=submitted,
    )


def classify_authentication(
    case: Any,
    *,
    policy: AuthenticationPolicy,
    url: str = "",
    steps: _StepEvidence | None = None,
    established_profiles: frozenset[str] = frozenset(),
) -> AuthDecision:
    """What `case` is and what it needs, from configuration and evidence only.

    `url` is the case's resolved target, which is what a protected-route
    declaration is matched against. `steps` is what the conversion observed the
    steps doing. `established_profiles` names the sign-ins for which a session
    has actually been obtained on this host - configured is not established,
    and reporting a case ready because a profile is *configured* would be the
    same class of optimism this package exists to refuse.

    **No argument is a sentence.** The case's title, objective, expected result
    and step actions are never read. `tests/test_authentication_architecture.py`
    enforces that by rewriting them to nonsense and requiring the same answer.
    """
    observed = steps or _StepEvidence()
    preconditions = _preconditions(case)
    scenario = _scenario_for(observed, preconditions, policy, url)

    # --- 1. the project says every case runs signed in ----------------------
    if policy.require_all_cases and not scenario.establishes_session:
        profile = policy.profile(None)
        name = profile.name if profile is not None else policy.default_profile
        return AuthDecision(
            scenario=scenario
            if scenario is not AuthScenario.NONE
            else AuthScenario.AUTHENTICATED_PAGE,
            requirement=_requirement(name, profile, established_profiles, policy),
            signal="project_configuration",
            evidence=(
                f"project {policy.project_id or 'this project'} declares that every case runs signed in",
            ),
        )

    # --- 2. the route is declared protected ---------------------------------
    protecting = policy.protecting(url) if url else None
    if protecting is not None and not scenario.establishes_session:
        name, pattern = protecting
        if scenario is AuthScenario.UNAUTHORIZED_ACCESS:
            # The case is *about* reaching a protected route signed out.
            # Supplying a session would test the opposite of what it says.
            return AuthDecision(
                scenario=scenario,
                requirement=AuthRequirement(required=False, satisfied=True),
                signal="protected_route",
                evidence=(
                    f"{url} is behind {name!r} ({pattern}), and this case states it runs signed out",
                ),
            )
        return AuthDecision(
            scenario=scenario
            if scenario is not AuthScenario.NONE
            else AuthScenario.AUTHENTICATED_PAGE,
            requirement=_requirement(name, policy.profiles.get(name), established_profiles, policy),
            signal="protected_route",
            evidence=(f"{url} matches the route {pattern!r} that profile {name!r} protects",),
        )

    # --- 3. the case's own precondition -------------------------------------
    for precondition in preconditions:
        if _PRECONDITION_SIGNED_OUT.search(precondition):
            break
        if _PRECONDITION_SIGNED_IN.search(precondition) or _PRECONDITION_EXPIRED.search(
            precondition
        ):
            profile = policy.profile(None)
            name = profile.name if profile is not None else policy.default_profile
            return AuthDecision(
                scenario=scenario
                if scenario.presupposes_session
                else AuthScenario.AUTHENTICATED_PAGE,
                requirement=_requirement(name, profile, established_profiles, policy),
                signal="case_precondition",
                evidence=(f"a precondition states the session: {precondition!r}",),
            )

    # --- 4. a scenario that presupposes a session, from evidence -------------
    if scenario.presupposes_session:
        profile = policy.profile(None)
        name = profile.name if profile is not None else policy.default_profile
        return AuthDecision(
            scenario=scenario,
            requirement=_requirement(name, profile, established_profiles, policy),
            signal="observed_steps",
            evidence=(
                _acts_on_named(observed, _SIGN_OUT_CONTROL) or "the case acts inside a session",
            ),
        )

    # --- 5. nothing says so, so the answer is no ----------------------------
    return AuthDecision(
        scenario=scenario,
        requirement=AuthRequirement(required=False, satisfied=True),
        signal="none",
        evidence=(),
    )


def _scenario_for(
    observed: _StepEvidence,
    preconditions: Sequence[str],
    policy: AuthenticationPolicy,
    url: str,
) -> AuthScenario:
    """Which shape this case is, from evidence and its own preconditions."""
    if any(_PRECONDITION_EXPIRED.search(value) for value in preconditions):
        return AuthScenario.SESSION_EXPIRY

    signed_out = any(_PRECONDITION_SIGNED_OUT.search(value) for value in preconditions)
    if signed_out and url and policy.protecting(url) is not None:
        return AuthScenario.UNAUTHORIZED_ACCESS

    registering = _acts_on_named(observed, _REGISTER_CONTROL)
    if registering is not None:
        return AuthScenario.REGISTRATION

    signing_out = _acts_on_named(observed, _SIGN_OUT_CONTROL)
    if signing_out is not None:
        return AuthScenario.LOGOUT

    if observed.enters_credentials:
        return AuthScenario.PERFORM_LOGIN

    # Typed a secret without an identifier, or touched the form without
    # completing it: the form is what is under test.
    if observed.typed_into & _SECRET_INPUT_TYPES:
        return AuthScenario.LOGIN_FORM

    if any(_PRECONDITION_SIGNED_IN.search(value) for value in preconditions):
        return AuthScenario.AUTHENTICATED_PAGE

    return AuthScenario.NONE


def _requirement(
    name: str | None,
    profile: AuthProfile | None,
    established: frozenset[str],
    policy: AuthenticationPolicy,
) -> AuthRequirement:
    """The requirement for a named profile, honest about what is missing."""
    if name is None:
        return AuthRequirement(
            required=True,
            satisfied=False,
            profile=None,
            detail=(
                "this case runs signed in and the project declares no authentication "
                "profile, so nothing says which sign-in it needs. Declare one in the "
                "project's execution configuration."
            ),
        )
    if profile is None:
        profile = policy.profiles.get(name)
    detail = (
        f"profile {name!r} ({profile.provider} via {profile.method.value})"
        if profile is not None
        else f"profile {name!r}"
    )
    needs_session = profile is None or profile.session is not SessionRequirement.NONE
    return AuthRequirement(
        required=needs_session,
        satisfied=(not needs_session) or name in established,
        profile=name,
        detail=detail,
    )
