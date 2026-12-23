"""What a project's authentication is, declared per project and never assumed.

**The two defects this replaces.**

*Keyword classification.* A case needing a signed-in session was decided by a
regular expression over its title, objective, expected result and step actions.
"Navigate to login from home" contains `login`, so a case whose whole purpose
was to exercise a sign-in form was reported `NEEDS_AUTH` and never ran. The
module that did it said in its own docstring why that is the expensive error -
"a false positive silently removes a working test" - and then made it anyway,
because prose is the only signal it had.

*A universal provider.* The same code read `require_profile or ("google" if
detected else None)`. Every project on the platform was therefore told it
needed a **Google** session, whatever it was testing. That is one application's
configuration compiled into a shared path.

**What replaces them.** A project declares its authentication; nothing infers
it. A declaration names the provider, how a session is obtained, which
credential profile supplies it, whether a session must already exist, and
which routes are behind it. A project that declares nothing is a project with
no authentication - which is the common case and must cost nothing.

**Isolation is structural, not conventional.** A policy is built from one
project's own configuration and carries that project's id. `for_project`
refuses to answer about a different one, so a policy cannot leak between
projects by being passed to the wrong call. There is no module-level default
policy to fall back on.

**Credentials are not here.** A profile names the *profile*; the secret lives
in the environment and is read by `app.execution.auth` at execution time. A
policy is persisted, reported through the API and may reach a prompt, so a
credential in it would be a credential in all three.

Pure: no database, no browser, no provider, no network, no environment.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any
from urllib.parse import urlsplit

__all__ = [
    "AuthMethod",
    "AuthProfile",
    "AuthenticationPolicy",
    "SessionRequirement",
    "policy_from_mapping",
]


class AuthMethod(StrEnum):
    """How a session is obtained. Describes the mechanism, not a vendor."""

    #: Credentials typed into the application's own form.
    FORM_CREDENTIALS = "form_credentials"
    #: A redirect to an identity provider and back.
    OAUTH_REDIRECT = "oauth_redirect"
    #: An enterprise single-sign-on hand-off.
    SSO = "sso"
    #: A token or cookie injected without a browser sign-in.
    API_TOKEN = "api_token"
    #: Declared explicitly: this project has no authentication.
    NONE = "none"


class SessionRequirement(StrEnum):
    """What state a case behind this profile needs before it starts."""

    #: No session. A case may still *perform* a sign-in.
    NONE = "none"
    #: A session must already exist when the case starts.
    ESTABLISHED = "established"
    #: A session must exist and must have been obtained recently - a flow that
    #: re-asks for credentials before a sensitive action.
    FRESH = "fresh"


#: A route pattern's wildcard. Deliberately one character with one meaning:
#: a glob is a vocabulary an operator has to learn, and a path prefix with a
#: trailing `*` is what every real declaration has needed.
_WILDCARD = "*"


@dataclass(frozen=True)
class AuthProfile:
    """One way of being signed in to one project.

    A project may have several - an administrator and an ordinary member are
    two profiles of the same provider - which is why cases name a profile
    rather than a boolean.
    """

    name: str
    provider: str
    method: AuthMethod = AuthMethod.FORM_CREDENTIALS
    session: SessionRequirement = SessionRequirement.ESTABLISHED
    #: Route prefixes this profile protects, matched on an absolute path.
    #: `"/admin*"` protects `/admin` and everything under it; `"/account"`
    #: protects that exact path. Empty means "this profile protects nothing in
    #: particular", which is honest for a project that has not mapped its
    #: boundaries yet.
    protected_routes: tuple[str, ...] = ()
    #: Text a signed-out page shows, used by execution to verify a session is
    #: really established rather than assuming the cookie worked.
    signed_out_markers: tuple[str, ...] = ()
    #: Seconds after which `FRESH` stops being fresh. `None` when the project
    #: has not stated one, in which case `FRESH` behaves as `ESTABLISHED` and
    #: says so rather than inventing a window.
    reauthenticate_after_seconds: int | None = None
    #: A human note, carried into reports.
    detail: str = ""

    def protects(self, url_or_path: str) -> str | None:
        """The route pattern that covers this URL, or `None`.

        Matched on the path only: a protected route is a property of the
        application, and the host is already decided by the project's target.
        """
        path = _path_of(url_or_path)
        if not path:
            return None
        for pattern in self.protected_routes:
            if _matches(path, pattern):
                return pattern
        return None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "provider": self.provider,
            "method": self.method.value,
            "session": self.session.value,
            "protected_routes": list(self.protected_routes),
            "signed_out_markers": list(self.signed_out_markers),
            "reauthenticate_after_seconds": self.reauthenticate_after_seconds,
            "detail": self.detail,
        }


def _path_of(url_or_path: str) -> str:
    value = (url_or_path or "").strip()
    if not value:
        return ""
    if "://" in value:
        value = urlsplit(value).path or "/"
    if not value.startswith("/"):
        value = "/" + value
    return re.sub(r"/{2,}", "/", value)


def _matches(path: str, pattern: str) -> bool:
    """Whether `path` is covered by `pattern`. Prefix, or exact."""
    wanted = (
        _path_of(pattern.rstrip(_WILDCARD)) if pattern.endswith(_WILDCARD) else _path_of(pattern)
    )
    if not wanted:
        return False
    if pattern.endswith(_WILDCARD):
        return path == wanted or path.startswith((wanted.rstrip("/") + "/", wanted))
    return path.rstrip("/") == wanted.rstrip("/")


@dataclass(frozen=True)
class AuthenticationPolicy:
    """One project's complete authentication declaration.

    The empty policy - no profiles, nothing required - is the default and is a
    real answer: this project has no authentication, so no case needs one and
    none is reported `NEEDS_AUTH`.
    """

    project_id: str = ""
    profiles: Mapping[str, AuthProfile] = field(default_factory=dict)
    #: The profile a case needing authentication uses when it names none.
    #: `None` when the project declares no default, in which case a case that
    #: needs a session and names no profile is reported as needing one *and*
    #: as not saying which - which is a configuration gap, not a guess.
    default_profile: str | None = None
    #: Every case runs signed in. The one declaration that can *add* a
    #: requirement to a case whose evidence shows none.
    require_all_cases: bool = False

    @property
    def declared(self) -> bool:
        """Whether this project has said anything about authentication."""
        return bool(self.profiles) or self.require_all_cases

    def for_project(self, project_id: str) -> AuthenticationPolicy:
        """This policy, confirmed to be about `project_id`.

        **Isolation, enforced rather than trusted.** A policy passed to the
        wrong project would silently apply one application's protected routes
        to another's cases, and the resulting `NEEDS_AUTH` would look exactly
        like a correct one. An empty `project_id` is the unattributed empty
        policy and belongs to everybody.
        """
        if self.project_id and project_id and self.project_id != project_id:
            raise ValueError(
                f"this authentication policy belongs to project {self.project_id!r}, "
                f"not {project_id!r}"
            )
        return self

    def profile(self, name: str | None) -> AuthProfile | None:
        if name:
            return self.profiles.get(name)
        return self.profiles.get(self.default_profile) if self.default_profile else None

    def protecting(self, url_or_path: str) -> tuple[str, str] | None:
        """`(profile name, route pattern)` covering this URL, or `None`.

        The first profile that claims it, in declaration order. Two profiles
        claiming one route is a configuration to report, which `problems`
        does, not something to resolve by picking one here.
        """
        for name, profile in self.profiles.items():
            pattern = profile.protects(url_or_path)
            if pattern is not None:
                return name, pattern
        return None

    def problems(self) -> list[str]:
        """Everything wrong with this declaration. Empty when it is sound.

        Called before execution, never during: a policy that names a profile
        the project does not declare should stop a run from starting, not
        produce a confusing failure in the middle of one.
        """
        found: list[str] = []
        if self.default_profile and self.default_profile not in self.profiles:
            found.append(
                f"the default profile {self.default_profile!r} is not declared; "
                f"declared profiles: {', '.join(sorted(self.profiles)) or 'none'}"
            )
        if self.require_all_cases and not self.profiles:
            found.append(
                "every case is declared to run signed in, and no profile is declared, "
                "so nothing says which sign-in that is"
            )
        if self.require_all_cases and not self.default_profile and len(self.profiles) > 1:
            found.append(
                "every case is declared to run signed in and several profiles are "
                "declared, but none is the default, so which one a case uses is unstated"
            )
        for name, profile in self.profiles.items():
            if name != profile.name:
                found.append(f"profile {name!r} is declared under the name {profile.name!r}")
            if not profile.provider.strip():
                found.append(f"profile {name!r} names no provider")
            if profile.method is AuthMethod.NONE and profile.session is not SessionRequirement.NONE:
                found.append(
                    f"profile {name!r} declares no authentication method and still "
                    f"requires a {profile.session.value} session"
                )
            if (
                profile.session is SessionRequirement.FRESH
                and profile.reauthenticate_after_seconds is None
            ):
                found.append(
                    f"profile {name!r} requires a fresh session and states no window, "
                    "so 'fresh' cannot be decided; it will be treated as 'established'"
                )
            for pattern in profile.protected_routes:
                if not _path_of(pattern.rstrip(_WILDCARD)):
                    found.append(f"profile {name!r} declares the unusable route {pattern!r}")
        claimed: dict[str, str] = {}
        for name, profile in self.profiles.items():
            for pattern in profile.protected_routes:
                owner = claimed.setdefault(pattern, name)
                if owner != name:
                    found.append(
                        f"the route {pattern!r} is claimed by both {owner!r} and {name!r}; "
                        f"a case reaching it would be attributed to {owner!r}"
                    )
        return found

    def to_dict(self) -> dict[str, Any]:
        return {
            "project_id": self.project_id,
            "declared": self.declared,
            "default_profile": self.default_profile,
            "require_all_cases": self.require_all_cases,
            "profiles": [profile.to_dict() for profile in self.profiles.values()],
            "problems": self.problems(),
        }


def _strings(value: Any) -> tuple[str, ...]:
    if isinstance(value, str):
        return (value,) if value.strip() else ()
    if isinstance(value, Iterable):
        return tuple(str(item).strip() for item in value if str(item).strip())
    return ()


def policy_from_mapping(
    payload: Mapping[str, Any] | None, *, project_id: str = ""
) -> AuthenticationPolicy:
    """Read a stored declaration into a policy. Never raises on bad input.

    A stored policy is operator data: it is read back from a JSON column and
    may predate any field here. An unreadable entry is dropped rather than
    crashing a readiness request, and `problems()` is what reports the
    consequences - a policy that silently became empty would be worse than one
    that says a profile could not be read.
    """
    if not isinstance(payload, Mapping):
        return AuthenticationPolicy(project_id=project_id)

    profiles: dict[str, AuthProfile] = {}
    raw_profiles = payload.get("profiles")
    entries: Sequence[Any]
    if isinstance(raw_profiles, Mapping):
        entries = [
            {"name": key, **value}
            for key, value in raw_profiles.items()
            if isinstance(value, Mapping)
        ]
    elif isinstance(raw_profiles, Sequence) and not isinstance(raw_profiles, (str, bytes)):
        entries = [entry for entry in raw_profiles if isinstance(entry, Mapping)]
    else:
        entries = []

    for entry in entries:
        name = str(entry.get("name") or "").strip()
        if not name:
            continue
        try:
            method = AuthMethod(str(entry.get("method") or AuthMethod.FORM_CREDENTIALS.value))
        except ValueError:
            method = AuthMethod.FORM_CREDENTIALS
        try:
            session = SessionRequirement(
                str(entry.get("session") or SessionRequirement.ESTABLISHED.value)
            )
        except ValueError:
            session = SessionRequirement.ESTABLISHED
        window = entry.get("reauthenticate_after_seconds")
        profiles[name] = AuthProfile(
            name=name,
            provider=str(entry.get("provider") or "").strip(),
            method=method,
            session=session,
            protected_routes=_strings(entry.get("protected_routes")),
            signed_out_markers=_strings(entry.get("signed_out_markers")),
            reauthenticate_after_seconds=int(window) if isinstance(window, (int, float)) else None,
            detail=str(entry.get("detail") or ""),
        )

    default = payload.get("default_profile")
    return AuthenticationPolicy(
        project_id=project_id,
        profiles=profiles,
        default_profile=str(default).strip()
        if isinstance(default, str) and default.strip()
        else None,
        require_all_cases=bool(payload.get("require_all_cases")),
    )
