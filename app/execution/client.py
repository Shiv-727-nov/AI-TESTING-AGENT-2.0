"""The HTTP seam to the execution service.

One POST per case to `/execute/functional`, bounded three ways:

* **a timeout**, so a hung browser cannot hold a request open;
* **a concurrency limit**, because each case is a real browser against
  someone's application and a test suite is not a load test;
* **no retries.** A case that timed out may have clicked "Place order"
  already. Re-sending it would repeat an action that changes state, so a
  transport failure is reported as a result rather than retried - which is
  also why `/execute/full` is not used: it would run k6 and a ZAP scan too.

Transport failures become `ExecutionUnavailable`, which the API maps to 503,
and per-case failures become a `CaseResult` the mapping can read. The
distinction matters: the service being down is not a test result.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Any, Protocol
from urllib.parse import urljoin

from app.core.errors import AppError
from app.execution.contract import EXECUTE_FUNCTIONAL_PATH, CaseResult

__all__ = ["ExecutionClient", "ExecutionTransport", "ExecutionUnavailable", "HttpTransport"]


class ExecutionUnavailable(AppError):
    """The execution service could not be reached or did not answer usably.

    Not a test result: nothing was learned about the application, so no case
    may be recorded as passed or failed because of it.
    """

    code = "execution_unavailable"
    http_status = 503


#: Statuses that mean "this path is not served here" rather than "your request
#: was wrong". `405` is included because a router that owns the path for another
#: method is equally not the runner.
_ENDPOINT_ABSENT = frozenset({404, 405})


class ExecutionTransport(Protocol):
    """One request to the execution service. Substituted wholesale in tests."""

    def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Send one converted case; return the parsed JSON body."""


@dataclass(frozen=True)
class HttpTransport:
    """`httpx` against a configured base URL.

    `httpx` is imported inside the call rather than at module scope so this
    module stays importable - and unit-testable against a fake transport - in
    an environment that has no HTTP client installed.
    """

    base_url: str
    timeout_seconds: float
    #: Sent as a bearer token; the execution service requires one (R-01).
    token: str | None = None

    def post_case(self, payload: dict[str, Any]) -> dict[str, Any]:
        import httpx

        url = urljoin(self.base_url.rstrip("/") + "/", EXECUTE_FUNCTIONAL_PATH.lstrip("/"))
        extra: dict[str, Any] = (
            {"headers": {"Authorization": f"Bearer {self.token}"}} if self.token else {}
        )
        try:
            response = httpx.post(url, json=payload, timeout=self.timeout_seconds, **extra)
        except Exception as exc:  # httpx raises several unrelated types
            raise ExecutionUnavailable(
                "the execution service could not be reached",
                details={"url": url, "reason": type(exc).__name__},
            ) from exc

        if response.status_code >= 500:
            raise ExecutionUnavailable(
                "the execution service failed to handle the request",
                details={"url": url, "status_code": response.status_code},
            )
        if response.status_code in _ENDPOINT_ABSENT:
            # Something answered, and it is not a Phase 2 runner: the one
            # endpoint this integration uses is not there. Reported as its own
            # cause because the remedy is a different one - this is an address
            # pointing at the wrong service, not a service that is down, and
            # saying "rejected the request" sent a reader looking for a bad
            # payload. The live instance of this was EXECUTION_BASE_URL set to
            # the Phase 1 API's own origin, which answers every other path.
            raise ExecutionUnavailable(
                "the address configured as the execution service answered, but it does "
                f"not serve {EXECUTE_FUNCTIONAL_PATH} - so it is not a Phase 2 execution "
                "service. Point EXECUTION_BASE_URL at the execution service, or set "
                "EXECUTION_MODE=local to run the vendored runner in this process.",
                details={
                    "url": url,
                    "status_code": response.status_code,
                    "setting": "EXECUTION_BASE_URL",
                    "remedy": "EXECUTION_MODE=local",
                },
            )
        if response.status_code in (401, 403):
            raise ExecutionUnavailable(
                "the execution service refused this app's credentials. Set "
                "EXECUTION_SERVICE_TOKEN to a token whose digest is in the service's "
                "API_TOKENS.",
                details={
                    "url": url,
                    "status_code": response.status_code,
                    "setting": "EXECUTION_SERVICE_TOKEN",
                },
            )
        if response.status_code >= 400:
            raise ExecutionUnavailable(
                "the execution service rejected the request",
                details={"url": url, "status_code": response.status_code},
            )
        try:
            body = response.json()
        except ValueError as exc:
            raise ExecutionUnavailable(
                "the execution service returned a body that is not JSON",
                details={"url": url},
            ) from exc
        return body if isinstance(body, dict) else {"result": body}


@dataclass(frozen=True)
class Batch:
    """What `ExecutionClient.run_batch` learned, and why it stopped early if it did."""

    #: Every answer obtained, in input order.
    results: list[CaseResult]
    error: ExecutionUnavailable | None = None
    #: `None` (every case ran), `"execution_unavailable"` or `"deadline"`.
    stopped_reason: str | None = None
    #: One entry per payload, by position: its answer, or `None`. Positional,
    #: so two cases sharing a `test_id` can never be given each other's answer.
    answers: tuple[CaseResult | None, ...] = ()
    #: Positions that were *sent* but whose request failed. Not the same as
    #: never started: the case may have acted on the application.
    failed: frozenset[int] = frozenset()


@dataclass(frozen=True)
class ExecutionClient:
    """Dispatches converted cases and reads the results back.

    The runner wraps its result as `{"message": ..., "result": {...}}` on
    `/execute/functional`; both that shape and a bare result are accepted,
    because the wrapper is the endpoint's and the contract is the runner's.
    """

    transport: ExecutionTransport
    max_concurrency: int = 2

    def run_case(self, payload: dict[str, Any]) -> CaseResult:
        """One case. Raises `ExecutionUnavailable`; never raises for a failure."""
        test_id = str(payload.get("id") or payload.get("test_id") or "")
        body = self.transport.post_case(payload)
        inner = body.get("result") if isinstance(body.get("result"), dict) else body
        return CaseResult.read(inner, fallback_test_id=test_id)

    def run_batch(
        self,
        payloads: Sequence[dict[str, Any]],
        *,
        deadline_seconds: float | None = None,
    ) -> Batch:
        """Every case that can still be run, keeping what was learned (R-15, R-16).

        Never raises `ExecutionUnavailable`. On the first one - or once
        `deadline_seconds` has passed - no further case is *started*; cases
        already running finish, and every result obtained is returned with why
        the batch stopped. A case that was not started is simply absent from
        `results`: it was never sent, so nothing about it is known.
        """
        stop = threading.Event()
        errors: list[ExecutionUnavailable] = []
        reasons: list[str] = []
        lock = threading.Lock()
        deadline = time.monotonic() + deadline_seconds if deadline_seconds else None

        failed: set[int] = set()

        def attempt(indexed: tuple[int, dict[str, Any]]) -> CaseResult | None:
            index, payload = indexed
            if stop.is_set():
                return None
            if deadline is not None and time.monotonic() >= deadline:
                with lock:
                    if not reasons:
                        reasons.append("deadline")
                stop.set()
                return None
            try:
                return self.run_case(payload)
            except ExecutionUnavailable as exc:
                with lock:
                    failed.add(index)
                    errors.append(exc)
                    if not reasons:
                        reasons.append("execution_unavailable")
                stop.set()
                return None

        indexed = list(enumerate(payloads))
        if self.max_concurrency <= 1 or len(payloads) <= 1:
            outcomes = [attempt(item) for item in indexed]
        else:
            with ThreadPoolExecutor(max_workers=self.max_concurrency) as pool:
                outcomes = list(pool.map(attempt, indexed))
        return Batch(
            results=[result for result in outcomes if result is not None],
            error=errors[0] if errors else None,
            stopped_reason=reasons[0] if reasons else None,
            answers=tuple(outcomes),
            failed=frozenset(failed),
        )
