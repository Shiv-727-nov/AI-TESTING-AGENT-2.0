"""Local-mode runs record `/evidence/...` screenshot links; the API serves them."""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.core.auth import digest
from app.main import create_app

TOKEN = "evidence-reader-token"


def _symlinks_are_permitted() -> bool:
    """Whether this process may create a symlink at all.

    Windows refuses `os.symlink` with `WinError 1314` unless the account holds
    SeCreateSymbolicLinkPrivilege - administrator, or Developer Mode on. That
    is a property of the machine, not of the application, and it used to make
    the fixture below raise during *setup*, so all nine tests in this module
    errored - including the six about `..` traversal and the three about auth
    and http mode, none of which involve a symlink. One missing privilege hid
    eight working checks and produced errors that read like defects.
    """
    import os
    import tempfile

    with tempfile.TemporaryDirectory() as directory:
        target = Path(directory) / "target"
        target.write_text("probe")
        try:
            os.symlink(target, Path(directory) / "link")
        except (OSError, NotImplementedError, AttributeError):
            return False
    return True


#: Probed once per session: the answer cannot change while the process runs.
SYMLINKS_PERMITTED = _symlinks_are_permitted()


def _client(monkeypatch: pytest.MonkeyPatch, root: Path, **env: str) -> TestClient:
    monkeypatch.setenv("EXECUTION_EVIDENCE_DIR", str(root))
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    get_settings.cache_clear()
    return TestClient(create_app())


@pytest.fixture
def evidence(tmp_path: Path) -> Iterator[Path]:
    root = tmp_path / "evidence"
    (root / "QA-001_1").mkdir(parents=True)
    (root / "QA-001_1" / "step_1_after.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
    (tmp_path / "secret.txt").write_text("outside the evidence folder")
    if SYMLINKS_PERMITTED:
        # The one piece of the fixture a machine can refuse. Built when it can
        # be, and the single case that reads it skips when it cannot - rather
        # than the whole module failing to set up.
        (root / "QA-001_1" / "escape.png").symlink_to(tmp_path / "secret.txt")
    yield root
    get_settings.cache_clear()


def test_a_recorded_screenshot_link_resolves(
    monkeypatch: pytest.MonkeyPatch, evidence: Path
) -> None:
    client = _client(monkeypatch, evidence, EXECUTION_MODE="local")
    response = client.get("/evidence/QA-001_1/step_1_after.png")
    assert response.status_code == 200
    assert response.content.startswith(b"\x89PNG")
    assert response.headers["content-type"] == "image/png"
    assert response.headers["x-content-type-options"] == "nosniff"


@pytest.mark.parametrize(
    "path",
    [
        "QA-001_1/missing.png",
        "../secret.txt",
        "QA-001_1/../../secret.txt",
        "%2e%2e/secret.txt",
        pytest.param(
            "QA-001_1/escape.png",
            marks=pytest.mark.skipif(
                not SYMLINKS_PERMITTED,
                reason=(
                    "this account may not create symlinks (Windows needs "
                    "administrator or Developer Mode), so the symlink to escape "
                    "through does not exist. The guard itself - `is_relative_to` "
                    "after `resolve()` - is unchanged and the other five paths "
                    "still exercise it."
                ),
            ),
        ),
        "QA-001_1",
    ],
)
def test_nothing_outside_the_evidence_folder_is_served(
    monkeypatch: pytest.MonkeyPatch, evidence: Path, path: str
) -> None:
    client = _client(monkeypatch, evidence, EXECUTION_MODE="local")
    response = client.get(f"/evidence/{path}")
    assert response.status_code == 404
    assert b"outside the evidence folder" not in response.content


def test_evidence_needs_a_token_when_auth_is_on(
    monkeypatch: pytest.MonkeyPatch, evidence: Path
) -> None:
    client = _client(
        monkeypatch,
        evidence,
        EXECUTION_MODE="local",
        AUTH_REQUIRED="true",
        AUTH_TOKENS=f'{{"human:priya": "{digest(TOKEN)}"}}',
    )
    assert client.get("/evidence/QA-001_1/step_1_after.png").status_code == 401
    ok = client.get(
        "/evidence/QA-001_1/step_1_after.png", headers={"Authorization": f"Bearer {TOKEN}"}
    )
    assert ok.status_code == 200


def test_http_mode_serves_no_local_evidence(
    monkeypatch: pytest.MonkeyPatch, evidence: Path
) -> None:
    """The execution service keeps and serves its own evidence in http mode."""
    client = _client(monkeypatch, evidence, EXECUTION_MODE="http")
    assert client.get("/evidence/QA-001_1/step_1_after.png").status_code == 404
