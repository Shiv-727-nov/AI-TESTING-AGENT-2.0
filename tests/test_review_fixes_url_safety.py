"""A browser is only ever sent to a public http(s) address (R-03, R-05, R-07).

The rules live in `app.execution.url_safety`; `ExecutionService` applies them
to every case just before dispatch. A refused case is recorded as blocked with
the reason, never silently dropped and never sent.
"""

from __future__ import annotations

import pytest
from sqlalchemy.orm import Session

from app.execution.client import ExecutionClient
from app.execution.configuration import ExecutionSettings
from app.execution.service import ExecutionService, _is_absolute
from app.execution.url_safety import TargetPolicy, unsafe_reason
from app.schemas.enums import ExecutionStatus
from tests.execution_fixtures import ExecutionSeed, seed_executable_project
from tests.test_execution_service import FakeTransport


def _resolver(table: dict[str, list[str]]):
    def resolve(host: str) -> list[str]:
        if host not in table:
            raise OSError("no such host")
        return table[host]

    return resolve


PUBLIC = TargetPolicy(resolver=_resolver({"shop.example": ["93.184.216.34"]}))


# --- the rules -------------------------------------------------------------------


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "javascript:alert(1)",
        "data:text/html,hi",
        "ftp://shop.example/",
        "/relative/path",
        "http://",
        "https://user:pass@shop.example/",
        "http://localhost:8000/",
        "http://api.localhost/",
        "http://127.0.0.1/",
        "http://169.254.169.254/latest/meta-data/",
        "http://10.1.2.3/",
        "http://192.168.0.1/",
        "http://[::1]/",
        "http://[::ffff:127.0.0.1]/",
        "http://0.0.0.0/",
    ],
)
def test_unsafe_urls_are_refused(url: str) -> None:
    assert unsafe_reason(url, PUBLIC) is not None


def test_a_public_host_is_allowed() -> None:
    assert unsafe_reason("https://shop.example/cart", PUBLIC) is None
    assert unsafe_reason("https://93.184.216.34/", PUBLIC) is None


def test_a_name_that_resolves_inside_the_network_is_refused() -> None:
    policy = TargetPolicy(resolver=_resolver({"intranet.corp": ["10.0.0.7"]}))
    reason = unsafe_reason("https://intranet.corp/", policy)
    assert reason is not None and "10.0.0.7" in reason


def test_one_private_address_among_public_ones_is_enough_to_refuse() -> None:
    policy = TargetPolicy(resolver=_resolver({"mixed.example": ["93.184.216.34", "127.0.0.1"]}))
    assert unsafe_reason("https://mixed.example/", policy) is not None


def test_the_operator_allow_list_lets_a_private_staging_host_through() -> None:
    policy = TargetPolicy(
        allowed_private_hosts=frozenset({"staging.corp"}),
        resolver=_resolver({"staging.corp": ["10.0.0.9"]}),
    )
    assert unsafe_reason("https://STAGING.corp/login", policy) is None
    # The allow-list never lifts the scheme or credential rules.
    assert unsafe_reason("file://staging.corp/etc/passwd", policy) is not None
    assert unsafe_reason("https://a:b@staging.corp/", policy) is not None


def test_an_unresolvable_host_is_left_to_the_runner() -> None:
    assert unsafe_reason("https://only-on-the-vpn.example/", PUBLIC) is None


def test_the_allow_list_is_read_from_server_settings() -> None:
    from types import SimpleNamespace

    policy = TargetPolicy.from_settings(
        SimpleNamespace(
            execution_allowed_private_hosts=[" Staging.Corp ", ""],
            execution_block_private_targets=True,
        )
    )
    assert policy.allowed_private_hosts == frozenset({"staging.corp"})


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("/checkout", False),
        ("checkout?x=1", False),
        ("#top", False),
        ("https://a.example/", True),
        ("//a.example/", True),
        ("file:///etc/passwd", True),
        ("javascript:alert(1)", True),
    ],
)
def test_which_navigation_values_are_checked(value: str, expected: bool) -> None:
    assert _is_absolute(value) is expected


# --- R-07: credentials are not part of a base URL ----------------------------------


def test_a_base_url_with_credentials_is_rejected() -> None:
    with pytest.raises(ValueError):
        ExecutionSettings(base_url_override="https://user:secret@staging.example")


# --- the service applies the rules before dispatch -------------------------------


@pytest.fixture
def approved(db_session: Session) -> ExecutionSeed:
    return seed_executable_project(db_session)


def _service(transport: FakeTransport, policy: TargetPolicy) -> ExecutionService:
    return ExecutionService(
        ExecutionClient(transport=transport, max_concurrency=1), target_policy=policy
    )


def test_a_metadata_base_url_dispatches_nothing_and_says_why(
    db_session: Session, approved: ExecutionSeed
) -> None:
    transport = FakeTransport()
    run = _service(transport, PUBLIC).execute_approved(
        db_session,
        project_id=approved.project_id,
        base_url_override="http://169.254.169.254",
    )

    assert transport.sent == [], "no browser was sent to the metadata service"
    assert run.cases, "every refused case is still accounted for"
    for record in run.cases:
        assert record.status == ExecutionStatus.BLOCKED.value
        assert record.dispatched is False
        assert "unsafe target URL" in record.detail


def test_a_site_that_resolves_internally_is_refused_unless_allowed(
    db_session: Session, approved: ExecutionSeed
) -> None:
    internal = _resolver({"www.demoblaze.com": ["10.20.30.40"]})

    blocked = FakeTransport()
    _service(blocked, TargetPolicy(resolver=internal)).execute_approved(
        db_session, project_id=approved.project_id
    )
    assert blocked.sent == []

    allowed = FakeTransport()
    run = _service(
        allowed,
        TargetPolicy(allowed_private_hosts=frozenset({"www.demoblaze.com"}), resolver=internal),
    ).execute_approved(db_session, project_id=approved.project_id)
    assert allowed.sent, "an operator-allowed staging host is dispatched"
    assert all(record.dispatched for record in run.cases)


def test_a_public_site_is_dispatched_as_before(
    db_session: Session, approved: ExecutionSeed
) -> None:
    transport = FakeTransport()
    policy = TargetPolicy(resolver=_resolver({"www.demoblaze.com": ["93.184.216.34"]}))
    run = _service(transport, policy).execute_approved(db_session, project_id=approved.project_id)
    assert transport.sent
    assert len(transport.sent) == len(run.cases)


# --- R-02 / R-06: the demo status endpoint and upload size -----------------------


def test_read_capped_refuses_an_oversized_upload() -> None:
    import io
    from types import SimpleNamespace

    from fastapi import HTTPException

    from app.demo.router import _read_capped

    small = SimpleNamespace(file=io.BytesIO(b"x" * 10))
    assert _read_capped(small, 10) == b"x" * 10

    big = SimpleNamespace(file=io.BytesIO(b"x" * (3 * 1024 * 1024)))
    with pytest.raises(HTTPException) as exc:
        _read_capped(big, 1024 * 1024)
    assert exc.value.status_code == 413
