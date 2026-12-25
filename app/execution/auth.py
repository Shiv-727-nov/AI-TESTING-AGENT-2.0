"""Authenticated browser sessions, for test cases that run behind a sign-in.

A test case that needs a signed-in user is not executable without one, and
until now nothing in this system could produce one. This module is the whole
answer: where the credentials come from, how a session is established, how it
is proven, where it is kept, and when it is thrown away.

**The security position, stated once and enforced throughout.**

* Credentials live in **environment variables only** — `E2E_GOOGLE_EMAIL` and
  `E2E_GOOGLE_PASSWORD` for the Google profile. There is no field for them in
  any settings model, no default, and no code path that accepts one as an
  argument from a request.
* Nothing here logs, returns or stores a credential. `Credentials.__repr__` is
  overridden, the password is a `SecretStr`, and `redact` is applied to every
  message that could have interpolated one. A credential reaching a log is the
  failure this module is most careful about, because logs are copied into bug
  reports.
* **Nothing here is ever sent to a model.** Authentication happens in the
  execution half of the pipeline; no prompt is built in this module and no
  caller passes its output into one. `app.testgen.phase2.problems.SENSITIVE_VALUE`
  independently refuses to write a secret-shaped value into an exported case.
* Storage state — the cookies that *are* the session — is written outside the
  source tree under `AUTH_STATE_DIR` and is ignored by git. It is as sensitive
  as the password, and is treated so: created with owner-only permissions
  where the platform supports it.
* The account is expected to be a **dedicated test account**. Nothing can
  enforce that, so it is said plainly here and in the README, and
  `python -m app.execution.auth_login` says it again before it opens a browser.

**Google's protections are not bypassed, and that shapes the design.** A real
sign-in may demand a CAPTCHA, a second factor, or a "was this you" check, and
automating past any of them would be both wrong and fragile. So the first
sign-in is **headed and interactive**: the browser opens, the configured email
and password are filled in, and if Google asks for anything more the operator
completes it by hand while the session waits. Only the resulting storage state
is reused, which is ordinary session reuse and not an evasion.

**Reuse, and honest expiry.** A saved session is reused while it verifies; when
it does not, the case is reported as needing authentication rather than run
anonymously. An authenticated test that silently ran signed-out would report
the application broken for the wrong reason, and that is the failure mode this
module exists to prevent.

No LLM. No database. The live parts need Playwright; everything else — profile
lookup, credential presence, storage-state freshness, redaction — is pure and
tested without a browser.
"""

from __future__ import annotations

import json
import logging
import os
import re
import stat
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from app.core.errors import AppError

logger = logging.getLogger(__name__)

__all__ = [
    "PROFILES",
    "AuthProfile",
    "AuthenticationFailed",
    "Credentials",
    "CredentialsMissing",
    "SessionState",
    "StorageState",
    "UnknownAuthProfile",
    "credentials_for",
    "profile_named",
    "redact",
    "storage_state_for",
    "verify_signed_in",
]


class CredentialsMissing(AppError):
    """The environment does not carry the credentials this profile needs."""

    code = "auth_credentials_missing"
    http_status = 422


class UnknownAuthProfile(AppError):
    """No authentication profile by that name."""

    code = "auth_profile_unknown"
    http_status = 404


class AuthenticationFailed(AppError):
    """A sign-in did not end in a verified session."""

    code = "authentication_failed"
    http_status = 502


@dataclass(frozen=True)
class AuthProfile:
    """One way of signing in, as data.

    Adding a provider is a new entry in `PROFILES`; nothing else changes. The
    selectors are deliberately *accessible-name* based rather than CSS: a
    sign-in page's class names change weekly and its labels do not, and the
    same preference is what `app.testgen.phase2.evidence` applies to every
    other locator this system generates.
    """

    name: str
    #: Environment variables, named here so an error can say which to set.
    email_var: str
    password_var: str
    #: Where the sign-in starts.
    sign_in_url: str
    #: A page that only a signed-in user sees, used to prove the session.
    verify_url: str
    #: A URL fragment that means "still signing in". Reaching one of these at
    #: the end of a sign-in is a failure, never a success.
    pending_markers: tuple[str, ...]
    #: What the operator is being asked to sign into, for the console notice.
    description: str

    #: Text on the verification page that means **not signed in**, for an
    #: application that serves a signed-out page at the protected address
    #: instead of redirecting.
    #:
    #: Checking the URL alone is not enough, and assuming it is produced
    #: exactly the failure this module exists to prevent: an application that
    #: answers `/dashboard` with "you must sign in" leaves the browser on
    #: `/dashboard`, the session verifies, the case runs, and every assertion
    #: fails as though the application were broken. Matched case-insensitively
    #: against the page's visible text.
    signed_out_text: tuple[str, ...] = ()


#: The profiles this deployment knows. Google is the one the brief asks for.
PROFILES: dict[str, AuthProfile] = {
    "google": AuthProfile(
        name="google",
        email_var="E2E_GOOGLE_EMAIL",
        password_var="E2E_GOOGLE_PASSWORD",
        sign_in_url="https://accounts.google.com/ServiceLogin",
        # Not Gmail: opening a mailbox is more access than proving a session
        # needs, and this page states the signed-in account plainly.
        verify_url="https://myaccount.google.com/",
        pending_markers=(
            "accounts.google.com",
            "signin",
            "challenge",
            "speedbump",
            "rejected",
        ),
        description="a dedicated Google test account",
    ),
}


def profile_named(name: str, env: dict[str, str] | None = None) -> AuthProfile:
    normalized = name.strip().lower()
    profile = PROFILES.get(normalized)
    if profile is not None:
        return profile

    # Generic environment-defined profile support: operators testing non-Google
    # apps can declare E2E_PROFILE_<NAME>_SIGN_IN_URL and _VERIFY_URL without
    # editing source code. No provider or credential is hardcoded here.
    slug = re.sub(r"[^A-Za-z0-9]+", "_", normalized).strip("_").upper()
    if slug:
        source = os.environ if env is None else env
        sign_in_url = (source.get(f"E2E_PROFILE_{slug}_SIGN_IN_URL") or "").strip()
        verify_url = (source.get(f"E2E_PROFILE_{slug}_VERIFY_URL") or "").strip()
        if sign_in_url and verify_url:
            pending_raw = source.get(f"E2E_PROFILE_{slug}_PENDING_MARKERS") or ""
            signed_out_raw = source.get(f"E2E_PROFILE_{slug}_SIGNED_OUT_TEXT") or ""
            return AuthProfile(
                name=normalized,
                email_var=f"E2E_PROFILE_{slug}_EMAIL",
                password_var=f"E2E_PROFILE_{slug}_PASSWORD",
                sign_in_url=sign_in_url,
                verify_url=verify_url,
                pending_markers=tuple(p.strip() for p in pending_raw.split(",") if p.strip()),
                description=f"a dedicated {normalized} test account",
                signed_out_text=tuple(m.strip() for m in signed_out_raw.split(",") if m.strip()),
            )

    raise UnknownAuthProfile(
        f"no authentication profile named {name!r}",
        details={"known": sorted(PROFILES)},
    )


# --- credentials ------------------------------------------------------------------


@dataclass(frozen=True)
class Credentials:
    """An email and a password, read from the environment and never printed."""

    email: str
    password: SecretStr = field(repr=False)

    def __repr__(self) -> str:  # pragma: no cover - trivial, but load-bearing
        return f"Credentials(email={_mask_email(self.email)!r}, password=<hidden>)"

    __str__ = __repr__


def _mask_email(email: str) -> str:
    """`alice@example.com` -> `a***@example.com`.

    Enough to tell two accounts apart in a log, not enough to be one.
    """
    local, _, domain = email.partition("@")
    if not domain:
        return "***"
    head = local[:1] if local else ""
    return f"{head}***@{domain}"


def credentials_for(profile: AuthProfile, env: dict[str, str] | None = None) -> Credentials:
    """Read this profile's credentials, or say precisely what is unset.

    Checked **before** a browser opens, so a misconfigured run costs nothing
    and says which variable to set rather than failing at a login form.
    """
    source = os.environ if env is None else env
    email = (source.get(profile.email_var) or "").strip()
    password = source.get(profile.password_var) or ""
    missing = [
        name
        for name, value in ((profile.email_var, email), (profile.password_var, password))
        if not value
    ]
    if missing:
        raise CredentialsMissing(
            f"authentication profile {profile.name!r} needs {' and '.join(missing)}, "
            "which is unset. Set it in the environment (or .env) to a dedicated "
            "test account - never a personal one.",
            details={"profile": profile.name, "missing": missing},
        )
    return Credentials(email=email, password=SecretStr(password))


def redact(message: str, credentials: Credentials | None = None) -> str:
    """`message` with anything credential-shaped removed.

    Applied to every string this module puts in a log or an error. Two layers,
    because either alone has been seen to fail: the *known* values are removed
    by equality, and anything that looks like an email or a long opaque token
    is removed by shape — a provider's own error text can quote the address it
    rejected.
    """
    cleaned = message
    if credentials is not None:
        secret = credentials.password.get_secret_value()
        if secret:
            cleaned = cleaned.replace(secret, "<redacted>")
        if credentials.email:
            cleaned = cleaned.replace(credentials.email, _mask_email(credentials.email))
    cleaned = _EMAIL_SHAPE.sub(lambda m: _mask_email(m.group()), cleaned)
    return _TOKEN_SHAPE.sub("<redacted>", cleaned)


_EMAIL_SHAPE = re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+")
#: A long opaque run of credential-ish characters. Deliberately conservative:
#: it must be long and mixed, so a URL path or a sentence is not mangled.
_TOKEN_SHAPE = re.compile(r"\b(?=[A-Za-z0-9_-]*[A-Za-z])(?=[A-Za-z0-9_-]*\d)[A-Za-z0-9_-]{32,}\b")


# --- storage state ----------------------------------------------------------------


@dataclass(frozen=True)
class StorageState:
    """Where one profile's session is kept, and whether it is usable.

    The file is Playwright's own `storage_state` JSON: cookies and local
    storage. It *is* the session, so it is as sensitive as the password.
    """

    profile: str
    path: Path
    max_age_seconds: float

    @property
    def exists(self) -> bool:
        return self.path.is_file()

    @property
    def age_seconds(self) -> float | None:
        if not self.exists:
            return None
        return max(0.0, time.time() - self.path.stat().st_mtime)

    @property
    def fresh(self) -> bool:
        """Within its configured age. Not the same as *valid*.

        Freshness is cheap and local; validity needs a browser and is
        `verify_signed_in`. A fresh state can still have been revoked, which is
        why nothing here reports a case runnable on freshness alone.
        """
        age = self.age_seconds
        return age is not None and age <= self.max_age_seconds

    def read(self) -> dict[str, Any] | None:
        """The saved state, or None when it is absent or unreadable.

        A corrupt file is treated as no file: re-authenticating is always
        available, and refusing to run because a cache is malformed would be a
        worse failure than ignoring it.
        """
        if not self.exists:
            return None
        try:
            loaded = json.loads(self.path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            logger.warning(
                "the saved %s session could not be read; it will be re-established",
                self.profile,
            )
            return None
        return loaded if isinstance(loaded, dict) else None

    def write(self, state: dict[str, Any]) -> None:
        """Save the session, readable only by this user where that is supported."""
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.write_text(json.dumps(state), encoding="utf-8")
        try:
            self.path.chmod(stat.S_IRUSR | stat.S_IWUSR)
        except OSError:  # pragma: no cover - platform dependent
            # Windows ACLs do not map onto POSIX bits. The directory is outside
            # the repository and git-ignored either way.
            logger.debug("could not restrict permissions on the saved session")

    def discard(self) -> bool:
        """Delete the saved session. True when there was one."""
        if not self.exists:
            return False
        self.path.unlink()
        return True

    def to_dict(self) -> dict[str, Any]:
        """Describable without revealing anything. Never includes the cookies."""
        age = self.age_seconds
        return {
            "profile": self.profile,
            "exists": self.exists,
            "fresh": self.fresh,
            "age_seconds": round(age, 1) if age is not None else None,
            "max_age_seconds": self.max_age_seconds,
            # The *name* of the file, never its contents and never its
            # directory, which may be outside anything the caller should see.
            "filename": self.path.name,
        }


def storage_state_for(profile: AuthProfile, settings: Any) -> StorageState:
    """Where this profile's session lives, from configuration."""
    directory = Path(settings.auth_state_dir).expanduser()
    return StorageState(
        profile=profile.name,
        path=directory / f"{profile.name}.storage-state.json",
        max_age_seconds=float(settings.auth_state_max_age_seconds),
    )


# --- proving a session ---------------------------------------------------------------


@dataclass(frozen=True)
class SessionState:
    """What a verification found. Carries no credential and no cookie."""

    profile: str
    authenticated: bool
    url: str = ""
    detail: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "profile": self.profile,
            "authenticated": self.authenticated,
            "url": self.url,
            "detail": self.detail,
        }


def verify_signed_in(page: Any, profile: AuthProfile, *, timeout_ms: int = 20_000) -> SessionState:
    """Navigate to the profile's verification page and read whether it is ours.

    **The check that stops a false pass.** Without it an expired session simply
    lands on the sign-in page, every later step fails to find its element, and
    the run reports the application broken. So the question asked is not "did
    navigation succeed" but "did we end up somewhere only a signed-in user
    reaches" — and landing on anything in `pending_markers` is a negative
    answer, not an error.

    Takes a Playwright `Page` rather than creating one: the caller owns the
    browser, and this is used both during sign-in and before a protected run.
    """
    try:
        page.goto(profile.verify_url, wait_until="domcontentloaded", timeout=timeout_ms)
    except Exception as exc:  # noqa: BLE001 - any navigation failure is "unproven"
        return SessionState(
            profile=profile.name,
            authenticated=False,
            detail=redact(f"the verification page could not be opened: {type(exc).__name__}"),
        )

    try:
        landed = str(page.url)
    except Exception:  # noqa: BLE001 - a closed page is also unproven
        return SessionState(
            profile=profile.name, authenticated=False, detail="the browser is no longer available"
        )

    pending = next((m for m in profile.pending_markers if m in landed.lower()), None)
    if pending is not None:
        return SessionState(
            profile=profile.name,
            authenticated=False,
            url=landed,
            detail=(
                f"the browser is on {pending!r}, which is part of the sign-in flow, "
                "so this session is not authenticated"
            ),
        )
    # The URL is not the whole answer. An application that serves a signed-out
    # page *at the protected address* leaves the browser exactly where a
    # signed-in one would, so the page itself has to be read.
    for marker in profile.signed_out_text:
        try:
            seen = page.get_by_text(marker, exact=False).count()
        except Exception:  # noqa: BLE001 - an unreadable page is unproven, not fatal
            break
        if seen:
            return SessionState(
                profile=profile.name,
                authenticated=False,
                url=landed,
                detail=(
                    f"the verification page shows {marker!r}, which this profile "
                    "declares means signed out"
                ),
            )

    return SessionState(
        profile=profile.name,
        authenticated=True,
        url=landed,
        detail="the verification page loaded without redirecting to sign-in",
    )
