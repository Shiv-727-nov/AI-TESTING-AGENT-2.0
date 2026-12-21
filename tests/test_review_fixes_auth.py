"""Every route but health and /me needs a token when auth is on (R-01)."""

from __future__ import annotations

import uuid
from collections.abc import Iterator

import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.core.auth import acting_as, authenticate, digest
from app.main import create_app

TOKEN = "s3cret-token-for-priya"
OPEN_ROUTES = {"/health", "/api/v1/me"}


@pytest.fixture
def secured(monkeypatch: pytest.MonkeyPatch) -> Iterator[TestClient]:
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.setenv("AUTH_TOKENS", f'{{"human:priya": "{digest(TOKEN)}"}}')
    monkeypatch.setenv("DEMO_API_ENABLED", "true")
    get_settings.cache_clear()
    try:
        with TestClient(create_app(), raise_server_exceptions=False) as client:
            yield client
    finally:
        get_settings.cache_clear()


def _concrete(path: str) -> str:
    import re

    return re.sub(r"\{[^}]+\}", lambda m: str(uuid.uuid4()) if "id" in m.group(0) else "1", path)


def test_every_route_except_the_open_ones_refuses_without_a_token(secured: TestClient) -> None:
    # The OpenAPI schema lists every mounted operation, however routers nest.
    # Complete: `test_the_schema_inventory_is_every_route` checks it.
    paths = secured.app.openapi()["paths"]
    assert len(paths) > 20, "the inventory found the API"
    checked = 0
    for path, operations in paths.items():
        if path in OPEN_ROUTES:
            continue
        for method in operations:
            response = secured.request(method.upper(), _concrete(path))
            assert response.status_code == 401, f"{method} {path} -> {response.status_code}"
            assert response.json()["detail"]["code"] == "unauthenticated"
            checked += 1
    assert checked > 20


def _leaf_routes(routes) -> list:
    """Every APIRoute under these routes, through included routers."""
    from fastapi.routing import APIRoute

    found = []
    for route in routes:
        inner = getattr(route, "original_router", None)
        if inner is not None:
            found += _leaf_routes(inner.routes)
        elif isinstance(route, APIRoute):
            found.append(route)
    return found


def test_the_schema_inventory_is_every_route(secured: TestClient) -> None:
    """The refusal test walks the schema, so no route may be left out of it."""
    leaves = _leaf_routes(secured.app.routes)
    assert all(route.include_in_schema for route in leaves), "a route hidden from the schema"
    operations = sum(len(route.methods - {"HEAD", "OPTIONS"}) for route in leaves)
    in_schema = sum(len(ops) for ops in secured.app.openapi()["paths"].values())
    assert operations == in_schema > 20


def test_a_valid_token_is_let_through_and_named(secured: TestClient) -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    me = secured.get("/api/v1/me", headers=headers).json()
    assert me == {"actor": "human:priya", "auth_required": True}
    # Past auth: an unknown project is a 404, not a 401.
    response = secured.get(f"/api/v1/projects/{uuid.uuid4()}/flow", headers=headers)
    assert response.status_code != 401


def test_a_wrong_token_or_scheme_is_refused(secured: TestClient) -> None:
    for header in ("Bearer nope", f"Basic {TOKEN}", TOKEN, "Bearer "):
        response = secured.get(
            f"/api/v1/projects/{uuid.uuid4()}/flow", headers={"Authorization": header}
        )
        assert response.status_code == 401, header


def test_me_is_open_and_says_who_is_signed_in(secured: TestClient) -> None:
    assert secured.get("/api/v1/me").json() == {"actor": None, "auth_required": True}
    assert secured.get("/health").status_code == 200


def test_the_app_refuses_to_start_open_by_accident(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("AUTH_REQUIRED", "true")
    monkeypatch.delenv("AUTH_TOKENS", raising=False)
    get_settings.cache_clear()
    try:
        with pytest.raises(RuntimeError, match="AUTH_TOKENS"):
            create_app()
    finally:
        get_settings.cache_clear()


def test_auth_is_on_by_default_outside_development() -> None:
    from app.config import Settings

    assert Settings(_env_file=None, app_env="production").auth_required is True
    assert Settings(_env_file=None, app_env="development").auth_required is False


def test_the_authenticated_actor_wins_over_the_body() -> None:
    from types import SimpleNamespace

    signed_in = SimpleNamespace(state=SimpleNamespace(actor="human:priya"))
    anonymous = SimpleNamespace(state=SimpleNamespace(actor=None))
    assert acting_as(signed_in, "human:someone-else") == "human:priya"
    assert acting_as(anonymous, "human:dev") == "human:dev"


def test_digests_are_compared_not_tokens() -> None:
    from app.config import Settings

    settings = Settings(_env_file=None, auth_tokens={"human:a": digest("x").upper()})
    assert authenticate("Bearer x", settings) == "human:a"
    assert authenticate("Bearer " + digest("x"), settings) is None, "the digest is not a token"


def test_the_execution_client_sends_the_service_token(monkeypatch: pytest.MonkeyPatch) -> None:
    import httpx

    from app.execution.client import HttpTransport

    sent: dict[str, object] = {}

    def fake_post(url, **kwargs):
        sent.update(kwargs)
        return httpx.Response(200, json={"result": {}}, request=httpx.Request("POST", url))

    monkeypatch.setattr(httpx, "post", fake_post)
    HttpTransport(base_url="http://runner.test", timeout_seconds=5, token="svc").post_case(
        {"id": "x"}
    )
    assert sent["headers"] == {"Authorization": "Bearer svc"}


def test_a_token_that_identifies_no_one_is_refused_by_me(secured: TestClient) -> None:
    response = secured.get("/api/v1/me", headers={"Authorization": "Bearer stale"})
    assert response.status_code == 401


def test_the_schema_is_not_served_when_auth_is_on(secured: TestClient) -> None:
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert secured.get(path).status_code == 404, path


@pytest.mark.parametrize(
    "tokens",
    [
        '{"human:priya": "not-a-digest"}',
        '{"  ": "' + "a" * 64 + '"}',
        '{"a": "' + "b" * 64 + '", "c": "' + "B" * 64 + '"}',
        '{"' + "x" * 121 + '": "' + "a" * 64 + '"}',
    ],
)
def test_malformed_auth_tokens_are_refused_at_startup(
    monkeypatch: pytest.MonkeyPatch, tokens: str
) -> None:
    from pydantic import ValidationError

    from app.config import Settings

    monkeypatch.setenv("AUTH_TOKENS", tokens)
    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_put_execution_config_records_the_authenticated_actor(secured: TestClient) -> None:
    headers = {"Authorization": f"Bearer {TOKEN}"}
    project = secured.post(
        "/demo/websites", json={"name": "w", "base_url": "https://w.example"}, headers=headers
    ).json()
    project = secured.post(
        "/demo/projects", json={"website_id": project["id"], "name": "p"}, headers=headers
    ).json()
    response = secured.put(
        f"/api/v1/projects/{project['id']}/execution/config",
        json={"updated_by": "human:someone-else"},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    assert "human:someone-else" not in response.text
    assert "human:priya" in response.text
