"""Credentials, storage state and session verification. No browser, no network.

The half of `app.execution.auth` that can be proved without signing into
anything: where credentials come from, that they never come out, how a saved
session is judged fresh or stale, and that an unverified session is reported as
unverified rather than assumed good.

The live half — opening Google, filling a form, waiting while an operator
answers a challenge — is deliberately not automated here. Automating a real
sign-in in a test suite is what the module refuses to do, and a test that did
it would be asserting against someone's account.

The verification logic *is* tested, against a fake page: `verify_signed_in`
takes a Playwright `Page` and only ever calls `goto`, reads `url` and looks for
text, so a double exercises every branch that decides whether a session counts.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import pytest

from app.config import Settings
from app.execution.auth import (
    PROFILES,
    AuthProfile,
    Credentials,
    CredentialsMissing,
    StorageState,
    UnknownAuthProfile,
    credentials_for,
    profile_named,
    redact,
    storage_state_for,
    verify_signed_in,
)

SECRET = "hunter2-correct-horse-battery"
EMAIL = "qa.bot@example.test"


@pytest.fixture
def profile() -> AuthProfile:
    return profile_named("google")


# --- where credentials come from ---------------------------------------------------------


def test_the_google_profile_names_the_variables_the_brief_asked_for(
    profile: AuthProfile,
) -> None:
    assert profile.email_var == "E2E_GOOGLE_EMAIL"
    assert profile.password_var == "E2E_GOOGLE_PASSWORD"


def test_an_unknown_profile_says_which_ones_exist() -> None:
    with pytest.raises(UnknownAuthProfile) as caught:
        profile_named("facebook")
    assert caught.value.details["known"] == sorted(PROFILES)


def test_missing_credentials_are_refused_by_name(profile: AuthProfile) -> None:
    """Checked before a browser opens, and the message says what to set."""
    with pytest.raises(CredentialsMissing) as caught:
        credentials_for(profile, env={})
    assert caught.value.details["missing"] == [
        "E2E_GOOGLE_EMAIL",
        "E2E_GOOGLE_PASSWORD",
    ]
    assert "dedicated" in caught.value.message


def test_a_half_configured_profile_names_only_the_missing_half(
    profile: AuthProfile,
) -> None:
    with pytest.raises(CredentialsMissing) as caught:
        credentials_for(profile, env={"E2E_GOOGLE_EMAIL": EMAIL})
    assert caught.value.details["missing"] == ["E2E_GOOGLE_PASSWORD"]


def test_credentials_are_read_from_the_environment(profile: AuthProfile) -> None:
    found = credentials_for(
        profile, env={"E2E_GOOGLE_EMAIL": f"  {EMAIL} ", "E2E_GOOGLE_PASSWORD": SECRET}
    )
    assert found.email == EMAIL
    assert found.password.get_secret_value() == SECRET


def test_no_settings_field_can_carry_a_credential() -> None:
    """The position the module's header states, pinned.

    A credential in a settings model is a credential in `/docs`, in a config
    dump and in anything that serialises settings. There is deliberately no
    such field, and this fails if one is ever added.
    """
    fields = set(Settings.model_fields)
    for name in fields:
        assert "e2e_google" not in name, f"{name} would put a credential in settings"
    assert "auth_state_dir" in fields, "the state *location* is configuration"


# --- and that they never come out ---------------------------------------------------------


def test_repr_hides_the_password_and_masks_the_address() -> None:
    """`repr` is what ends up in a traceback, a log line and a bug report."""
    found = Credentials(email=EMAIL, password=__import__("pydantic").SecretStr(SECRET))
    for rendered in (repr(found), str(found), f"{found}"):
        assert SECRET not in rendered
        assert EMAIL not in rendered
        assert "q***@example.test" in rendered


def test_redaction_removes_the_known_values(profile: AuthProfile) -> None:
    found = credentials_for(profile, env={"E2E_GOOGLE_EMAIL": EMAIL, "E2E_GOOGLE_PASSWORD": SECRET})
    message = f"the provider rejected {EMAIL} with password {SECRET}"
    cleaned = redact(message, found)
    assert SECRET not in cleaned
    assert EMAIL not in cleaned


def test_redaction_removes_credential_shapes_it_was_never_told_about() -> None:
    """A provider's own error text quotes addresses and tokens we never passed."""
    cleaned = redact(
        "sign-in failed for someone.else@example.com (ref ab12cd34ef56ab78cd90ef12ab34cd56)"
    )
    assert "someone.else@example.com" not in cleaned
    assert "ab12cd34ef56ab78cd90ef12ab34cd56" not in cleaned
    assert "<redacted>" in cleaned


def test_redaction_leaves_ordinary_text_alone() -> None:
    """A guard that mangles its own diagnostics is a guard nobody keeps."""
    message = "the verification page at https://myaccount.google.com/ did not load"
    assert redact(message) == message


# --- storage state ---------------------------------------------------------------------------


def test_an_absent_session_is_absent_rather_than_an_error(tmp_path: Path) -> None:
    state = StorageState(profile="x", path=tmp_path / "none.json", max_age_seconds=60)
    assert not state.exists
    assert not state.fresh
    assert state.age_seconds is None
    assert state.read() is None
    assert state.discard() is False


def test_a_written_session_is_read_back_and_is_fresh(tmp_path: Path) -> None:
    state = StorageState(profile="x", path=tmp_path / "s.json", max_age_seconds=60)
    state.write({"cookies": [{"name": "sid", "value": "abc"}], "origins": []})
    assert state.exists and state.fresh
    assert state.read() == {"cookies": [{"name": "sid", "value": "abc"}], "origins": []}


def test_a_session_older_than_its_limit_is_not_fresh(tmp_path: Path) -> None:
    state = StorageState(profile="x", path=tmp_path / "s.json", max_age_seconds=0.3)
    state.write({"cookies": [], "origins": []})
    time.sleep(0.5)
    assert state.exists
    assert not state.fresh


def test_a_corrupt_session_reads_as_absent_rather_than_raising(tmp_path: Path) -> None:
    """Re-authenticating is always available; refusing to run over a bad cache is not."""
    path = tmp_path / "s.json"
    path.write_text("{not json", encoding="utf-8")
    state = StorageState(profile="x", path=path, max_age_seconds=60)
    assert state.exists
    assert state.read() is None


def test_describing_a_session_never_includes_its_cookies(tmp_path: Path) -> None:
    """`to_dict` is served to a UI. The cookies *are* the session."""
    state = StorageState(profile="x", path=tmp_path / "s.json", max_age_seconds=60)
    state.write({"cookies": [{"name": "sid", "value": "super-secret-value"}], "origins": []})
    described = json.dumps(state.to_dict())
    assert "super-secret-value" not in described
    assert "sid" not in described
    # Nor the directory, which may be outside anything the caller should see.
    assert str(tmp_path) not in described
    assert state.to_dict()["filename"] == "s.json"


def test_the_state_directory_comes_from_configuration(profile: AuthProfile) -> None:
    state = storage_state_for(profile, Settings(_env_file=None))
    assert state.path.name == "google.storage-state.json"
    assert "auth-state" in str(state.path)


def test_discarding_removes_the_session(tmp_path: Path) -> None:
    state = StorageState(profile="x", path=tmp_path / "s.json", max_age_seconds=60)
    state.write({"cookies": [], "origins": []})
    assert state.discard() is True
    assert not state.exists


# --- proving a session ------------------------------------------------------------------------


class _FakePage:
    """Enough of a Playwright page for `verify_signed_in` to run against."""

    def __init__(self, *, url: str, text: tuple[str, ...] = (), fail: bool = False) -> None:
        self.url = url
        self._text = text
        self._fail = fail
        self.visited: list[str] = []

    def goto(self, url: str, **_: Any) -> None:
        if self._fail:
            raise RuntimeError("net::ERR_CONNECTION_REFUSED")
        self.visited.append(url)

    def get_by_text(self, marker: str, exact: bool = False) -> Any:
        seen = sum(1 for candidate in self._text if marker.lower() in candidate.lower())
        return type("Locator", (), {"count": lambda _self=None: seen})()


def test_landing_on_the_verification_page_counts_as_signed_in(profile: AuthProfile) -> None:
    page = _FakePage(url="https://myaccount.google.com/")
    state = verify_signed_in(page, profile)
    assert state.authenticated
    assert page.visited == [profile.verify_url]


def test_landing_back_on_the_sign_in_flow_does_not(profile: AuthProfile) -> None:
    page = _FakePage(url="https://accounts.google.com/signin/v2/challenge/pwd")
    state = verify_signed_in(page, profile)
    assert not state.authenticated
    assert "sign-in flow" in state.detail


def test_a_navigation_failure_is_unproven_rather_than_signed_in(
    profile: AuthProfile,
) -> None:
    """The failure that matters: "could not check" must never read as "fine"."""
    page = _FakePage(url="about:blank", fail=True)
    state = verify_signed_in(page, profile)
    assert not state.authenticated
    assert "could not be opened" in state.detail


def test_a_signed_out_page_at_the_protected_url_is_detected(demo_profile_text: AuthProfile) -> None:
    """An application that does not redirect would otherwise verify as signed in.

    This is the whole reason `signed_out_text` exists: the browser is on
    `/dashboard`, which is where a signed-in user would be, and the page says
    to sign in.
    """
    page = _FakePage(
        url="http://127.0.0.1:9/dashboard", text=("You must sign in to view this page.",)
    )
    state = verify_signed_in(page, demo_profile_text)
    assert not state.authenticated
    assert "means signed out" in state.detail


def test_the_same_page_without_that_text_verifies(demo_profile_text: AuthProfile) -> None:
    page = _FakePage(url="http://127.0.0.1:9/dashboard", text=("Signed in as demo.user",))
    assert verify_signed_in(page, demo_profile_text).authenticated


def test_a_session_state_carries_no_credential(profile: AuthProfile) -> None:
    page = _FakePage(url="https://myaccount.google.com/")
    described = json.dumps(verify_signed_in(page, profile).to_dict())
    assert SECRET not in described
    assert EMAIL not in described


@pytest.fixture
def demo_profile_text() -> AuthProfile:
    return AuthProfile(
        name="demo",
        email_var="DEMO_EMAIL",
        password_var="DEMO_PASSWORD",
        sign_in_url="http://127.0.0.1:9/login",
        verify_url="http://127.0.0.1:9/dashboard",
        pending_markers=("/login",),
        description="a local demo application",
        signed_out_text=("You must sign in",),
    )
