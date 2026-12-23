"""Per-project execution settings: the contract, the validation, the row.

Three things live here, and the division matters.

* `ExecutionSettings` - what an operator may choose. Validated, so a base URL
  that is not a URL is refused at the edge instead of becoming a run of
  fourteen navigation failures.
* `RunnerCapabilities` - what the runner *is*, read from the vendored module
  rather than typed out again. These are reported to the UI so Execution Setup
  can show the browser and the vocabularies as the fixed facts they are, and
  cannot drift from the engine that will run.
* `load` / `save` - the row, upserted.

**Why capabilities are read and not declared.** Execution Setup has to show
something about the browser, and the honest answer is "headless Chromium at
1440x900, always with screenshots and network logs, and you cannot change
any of it". Writing that as a constant here would let it quietly become untrue.
Reading the action and assertion vocabularies out of the runner means the
screen cannot claim support for an operation the engine would reject.

No LLM, no browser and no HTTP in this module.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import sqlalchemy as sa
from pydantic import Field, field_validator
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.exc import DatabaseError
from sqlalchemy.orm import Session

from app.config import Settings, get_settings
from app.contracts.authentication import AuthenticationPolicy, policy_from_mapping
from app.core.errors import AppError
from app.execution.contract import (
    RUNNER_ACTIONS,
    RUNNER_CONTRACT_VERSION,
    RUNNER_EXPECTED_TYPES,
    RUNNER_NAVIGATE_ACTIONS,
)
from app.execution.parity import LOCAL_ENGINE, engine_for_mode, local_mode_gaps
from app.models.execution import ExecutionConfig as ExecutionConfigRow
from app.schemas.common import ContractModel
from app.testgen.phase2 import PLAYWRIGHT_RUNNER

__all__ = [
    "ExecutionSchemaMissing",
    "ExecutionSettings",
    "InvalidExecutionConfig",
    "ResolvedExecutionSettings",
    "RunnerCapabilities",
    "apply_base_url",
    "load_settings",
    "resolve_settings",
    "runner_capabilities",
    "save_settings",
]

#: The only schemes a case may be executed against. A `file://` URL would make
#: the runner read the API host's disk, which is not a thing a saved setting
#: should be able to ask for.
ALLOWED_SCHEMES = frozenset({"http", "https"})

#: Bounds on the per-project overrides. Each case is a real browser against
#: someone's application, so neither is unbounded.
MAX_TIMEOUT_SECONDS = 900.0
MAX_CONCURRENCY = 8


#: Postgres SQLSTATEs that mean "this database has not been migrated to the
#: revision this code expects". Matched on the code rather than on the driver's
#: exception class so the check does not import psycopg, and rather than on the
#: message text so it does not depend on wording or locale.
#:
#:   42P01 undefined_table   - the table is not there at all
#:   42703 undefined_column  - the table is there, missing a column
_SCHEMA_SQLSTATES = frozenset({"42P01", "42703"})


class ExecutionSchemaMissing(AppError):
    """The execution tables this code expects are not in the database.

    In practice: `alembic upgrade head` has not been run since the execution
    configuration table was added, so a `SELECT` against `execution_configs`
    raises `UndefinedTable`.

    This exists because the alternative is worse in both directions. Letting
    the driver error escape gives a bare 500 with no statement of what is
    wrong - which is exactly the symptom this class was written in response to.
    Catching it and returning defaults instead would be a lie: the screen would
    show a configuration that is not stored anywhere, and a later save would
    fail just as hard.

    So it is reported as 503 with the corrective command. 503 is the same code
    the execution endpoints already use for "a prerequisite of dispatching is
    not in place", and it is accurate: the request is well-formed and will
    succeed once the migration is applied.

    **Nothing about the connection is included.** `details` names the relation
    and the command to run, never the URL, the user or the host.
    """

    code = "execution_schema_missing"
    http_status = 503


def _schema_sqlstate(exc: BaseException) -> str | None:
    """The SQLSTATE of a DBAPI error, when it carries one.

    `sqlalchemy.exc.ProgrammingError` wraps the driver's exception in `orig`;
    psycopg exposes `sqlstate` there. Anything without one is not a schema
    problem and must not be treated as one.
    """
    original = getattr(exc, "orig", None)
    state = getattr(original, "sqlstate", None)
    return state if isinstance(state, str) else None


def _as_schema_error(exc: DatabaseError, *, relation: str) -> ExecutionSchemaMissing:
    """Turn an undefined-table error into an actionable one."""
    return ExecutionSchemaMissing(
        f"the {relation!r} table is missing from the database, so execution "
        "configuration cannot be read or written. Apply the migrations with "
        "`alembic upgrade head` and restart the backend.",
        details={
            "relation": relation,
            "sqlstate": _schema_sqlstate(exc),
            "remedy": "alembic upgrade head",
            "expected_revision": _EXPECTED_REVISION,
        },
    )


#: The revision that introduces `execution_configs`. Named so the diagnostic
#: can say which migration is missing rather than only that one is.
_EXPECTED_REVISION = "e8a3c0d41b77"

#: The table both functions below read and write.
_RELATION = ExecutionConfigRow.__tablename__


class InvalidExecutionConfig(AppError):
    """The settings offered cannot be saved, and why."""

    code = "invalid_execution_config"
    http_status = 422


class ExecutionSettings(ContractModel):
    """What an operator may decide about a run.

    Every field is optional, and absent means "use the API-side default". That
    is what makes "not configured yet" expressible: a screen that has never
    been saved reports no values rather than the defaults dressed up as
    choices.
    """

    #: The origin dispatched case URLs are rewritten onto. Scheme and host
    #: only - a path here would be silently dropped by the rewrite, so it is
    #: refused instead.
    base_url_override: str | None = None
    include_exploratory: bool = False
    timeout_seconds: float | None = Field(default=None, gt=0, le=MAX_TIMEOUT_SECONDS)
    max_concurrency: int | None = Field(default=None, ge=1, le=MAX_CONCURRENCY)
    environment_label: str | None = Field(default=None, max_length=120)
    updated_by: str | None = Field(default=None, max_length=120)
    #: This project's authentication declaration. Validated on the way in, so a
    #: policy naming a default profile it does not declare is refused at the
    #: endpoint rather than producing a confusing `NEEDS_AUTH` later.
    authentication: dict[str, Any] = Field(default_factory=dict)

    @field_validator("authentication")
    @classmethod
    def _policy_must_be_sound(cls, value: dict[str, Any]) -> dict[str, Any]:
        """Refuse a declaration that contradicts itself.

        **Before execution, by contract.** A policy that names an undeclared
        default profile, or requires a session with no profile to supply one,
        produces a `NEEDS_AUTH` nobody can satisfy - and the operator's mistake
        would look exactly like a correct classification. `problems()` is the
        same check the readiness screen reports, so the two cannot differ.
        """
        if not value:
            return value
        problems = policy_from_mapping(value).problems()
        if problems:
            raise ValueError(
                "this authentication declaration is not usable: " + "; ".join(problems)
            )
        return value

    @field_validator("base_url_override", "environment_label", "updated_by", mode="before")
    @classmethod
    def _blank_is_absent(cls, value: Any) -> Any:
        """An empty box in a form means "unset", not the empty string."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("base_url_override")
    @classmethod
    def _must_be_an_origin(cls, value: str | None) -> str | None:
        """An http(s) origin, with no path, query or fragment.

        Checked here rather than at dispatch because a bad origin discovered at
        dispatch has already cost a browser launch per case, and every one of
        those failures would look like the application being down.
        """
        if value is None:
            return None
        parts = urlsplit(value.strip())
        if parts.scheme.lower() not in ALLOWED_SCHEMES:
            raise ValueError(
                f"the base URL must be http or https, not {parts.scheme or 'a bare host'!r}; "
                "write it in full, e.g. https://staging.example.com"
            )
        if not parts.netloc:
            raise ValueError("the base URL names no host")
        if parts.username is not None or parts.password is not None:
            # Review R-07: a `user:pass@` origin was stored as-is, returned by
            # GET /execution/config and copied into every run summary.
            raise ValueError(
                "the base URL must not contain a user name or password; "
                "credentials are stored as secrets, never in a URL"
            )
        if parts.path.strip("/") or parts.query or parts.fragment:
            raise ValueError(
                "the base URL must be an origin only - scheme and host - because a path, "
                "query or fragment here would be dropped when a case's URL is rewritten"
            )
        return urlunsplit((parts.scheme.lower(), parts.netloc, "", "", ""))

    def to_dict(self) -> dict[str, Any]:
        return self.model_dump(mode="json")


@dataclass(frozen=True)
class ResolvedExecutionSettings:
    """A project's settings with the API-side defaults filled in.

    This is what the service runs on, and it keeps the two apart: `settings`
    reports what the operator chose, and these are the numbers actually used.
    A run records both, so "why did it time out at 120s" has an answer.
    """

    base_url_override: str | None
    include_exploratory: bool
    timeout_seconds: float
    max_concurrency: int
    environment_label: str | None
    #: True when the project has a saved row at all.
    configured: bool
    #: This project's authentication policy, already built and already
    #: attributed to this project. Carried on the resolved settings because
    #: every consumer that converts a suite needs it and none of them should
    #: read the column itself - one read, one policy, one project.
    authentication: AuthenticationPolicy = field(default_factory=AuthenticationPolicy)

    def to_dict(self) -> dict[str, Any]:
        return {
            "base_url_override": self.base_url_override,
            "include_exploratory": self.include_exploratory,
            "timeout_seconds": self.timeout_seconds,
            "max_concurrency": self.max_concurrency,
            "environment_label": self.environment_label,
            "configured": self.configured,
            "authentication": self.authentication.to_dict(),
        }


@dataclass(frozen=True)
class RunnerCapabilities:
    """What the runner does, and what about it is not negotiable."""

    contract_version: int
    browser: str
    headless: bool
    viewport: str
    actions: tuple[str, ...]
    assertions: tuple[str, ...]
    #: The subset Phase 2's conversion actually emits. Smaller than `actions`,
    #: and the difference is not a gap: the runner accepts synonyms.
    emitted_actions: tuple[str, ...]
    emitted_assertions: tuple[str, ...]
    #: Always-on evidence. Listed so the screen can show it rather than offer
    #: it as a choice that does nothing.
    always_captures: tuple[str, ...]
    #: Things an operator might expect to configure and cannot, each with the
    #: reason. Shown so the absence of a control is explained.
    not_configurable: tuple[dict[str, str], ...]
    #: Which engine `EXECUTION_MODE` selects, and what it can do. The two are
    #: different code with different capabilities, and reporting one engine's
    #: facts for both is how the screen came to say "Chromium only" about a
    #: service that drives three browsers. See `app.execution.parity`.
    engine: dict[str, Any] = field(default_factory=dict)
    #: What `http` can do that `local` cannot. Empty in `http` mode, because
    #: there is then nothing withheld.
    engine_gaps: tuple[dict[str, str], ...] = ()

    def to_dict(self) -> dict[str, Any]:
        return {
            "contract_version": self.contract_version,
            "browser": self.browser,
            "headless": self.headless,
            "viewport": self.viewport,
            "actions": list(self.actions),
            "assertions": list(self.assertions),
            "emitted_actions": list(self.emitted_actions),
            "emitted_assertions": list(self.emitted_assertions),
            "always_captures": list(self.always_captures),
            "not_configurable": [dict(entry) for entry in self.not_configurable],
            "engine": dict(self.engine),
            "engine_gaps": [dict(entry) for entry in self.engine_gaps],
        }


def runner_capabilities(mode: str | None = None) -> RunnerCapabilities:
    """The runner's fixed facts, from the contract and the conversion profile.

    Uses `app.execution.contract` rather than importing the runner module, so
    this is answerable on a machine with no `playwright` installed - the
    Execution Setup screen must load whether or not a browser is present. The
    contract is itself checked against the runner's source by
    `tests/test_execution_contract.py`, so it cannot drift silently.

    `mode` is `EXECUTION_MODE`, and it decides the facts that genuinely differ
    between the two engines. Omitted, it reads the configured mode. This used to
    report the *vendored* runner's facts unconditionally - "the runner launches
    headless Chromium. Firefox and WebKit are not wired up" - which is true of
    `local` and false of the service that `http`, the default, actually calls.
    The action and assertion vocabularies are mode-independent: they are the
    narrower set, which is what the conversion emits against for either
    transport, so a case behaves the same way through both.
    """
    if mode is None:
        mode = get_settings().execution_mode
    engine = engine_for_mode(mode)
    browsers = ", ".join(engine.browsers)
    return RunnerCapabilities(
        contract_version=RUNNER_CONTRACT_VERSION,
        browser="Chromium" if engine is LOCAL_ENGINE else "Chromium, Firefox or WebKit",
        headless=True,
        viewport="1440x900",
        actions=tuple(sorted(RUNNER_ACTIONS)),
        assertions=tuple(sorted(RUNNER_EXPECTED_TYPES)),
        emitted_actions=tuple(
            sorted({support.action for support in PLAYWRIGHT_RUNNER.operations.values()})
        ),
        emitted_assertions=tuple(
            sorted({support.assertion for support in PLAYWRIGHT_RUNNER.claims.values()})
        ),
        always_captures=(
            "a screenshot before and after every step, and on failure",
            "the full network request and response log",
            "any dialog the application opened, and that it was dismissed",
        ),
        not_configurable=(
            {
                "setting": "browser",
                "reason": (
                    f"this deployment dispatches to the {engine.name}, which runs "
                    f"{browsers}. Which browser a case uses is not a per-project "
                    "setting: a suite is approved against one application, not "
                    "against a browser matrix."
                ),
            },
            {
                "setting": "viewport",
                "reason": "fixed at 1440x900 by the runner, not a request parameter.",
            },
            {
                "setting": "screenshots and network capture",
                "reason": "always on. There is no way to ask the runner for less.",
            },
            {
                "setting": "video recording",
                "reason": (
                    "the runner records no video - it reports an empty video_url - so a "
                    "toggle for it would promise evidence that is never produced."
                ),
            },
            {
                "setting": "load and security scanning",
                "reason": (
                    "this integration dispatches one case at a time to /execute/functional. "
                    "k6 and ZAP live behind /execute/full, which is deliberately not used: "
                    "it would load-test and port-scan the application as a side effect of "
                    "running a functional suite."
                ),
            },
            {
                "setting": "where runs are dispatched",
                "reason": (
                    "EXECUTION_BASE_URL and EXECUTION_MODE are API-side configuration. A "
                    "per-project host would let a suite be sent wherever a user typed."
                ),
            },
        ),
        engine=engine.to_dict(),
        engine_gaps=local_mode_gaps() if engine is LOCAL_ENGINE else (),
    )


# --- the row ------------------------------------------------------------------


def load_settings(session: Session, *, project_id: uuid.UUID) -> ExecutionSettings | None:
    """The project's saved settings, or `None` when it has never saved any.

    `None` rather than a defaulted object, because "not configured" is a state
    the setup screen reports and must be able to tell from "configured to the
    same values as the defaults".

    Raises `ExecutionSchemaMissing` when the table is not there - an
    unmigrated database, which is a prerequisite failure and not the same
    answer as "this project has saved nothing".
    """
    try:
        row = session.get(ExecutionConfigRow, project_id)
    except DatabaseError as exc:
        if _schema_sqlstate(exc) in _SCHEMA_SQLSTATES:
            raise _as_schema_error(exc, relation=_RELATION) from exc
        raise
    if row is None:
        return None
    return ExecutionSettings(
        base_url_override=row.base_url_override,
        include_exploratory=row.include_exploratory,
        timeout_seconds=row.timeout_seconds,
        max_concurrency=row.max_concurrency,
        environment_label=row.environment_label,
        updated_by=row.updated_by,
        # Read as stored. A row written before the column existed reads `{}`
        # through the server default, which is the empty policy.
        authentication=dict(row.authentication or {}),
    )


def save_settings(
    session: Session, *, project_id: uuid.UUID, settings: ExecutionSettings
) -> ExecutionSettings:
    """Upsert the project's settings. Flushes; never commits.

    An upsert because a project has at most one configuration: saving twice is
    an edit, not a second row, and the screen has no version to send back.
    """
    from app.flow.scope import require_project

    require_project(session, project_id)

    values = {
        "project_id": project_id,
        "base_url_override": settings.base_url_override,
        "include_exploratory": settings.include_exploratory,
        "timeout_seconds": settings.timeout_seconds,
        "max_concurrency": settings.max_concurrency,
        "environment_label": settings.environment_label,
        "updated_by": settings.updated_by,
        "authentication": dict(settings.authentication or {}),
    }
    statement = pg_insert(ExecutionConfigRow).values(**values)
    try:
        session.execute(
            statement.on_conflict_do_update(
                index_elements=[ExecutionConfigRow.project_id],
                set_={key: statement.excluded[key] for key in values if key != "project_id"}
                | {"updated_at": sa.func.now()},
            )
        )
        session.flush()
    except DatabaseError as exc:
        # Same prerequisite, reported the same way on the write path: a save
        # that cannot be stored must say so rather than appear to succeed.
        if _schema_sqlstate(exc) in _SCHEMA_SQLSTATES:
            raise _as_schema_error(exc, relation=_RELATION) from exc
        raise
    session.expire_all()
    saved = load_settings(session, project_id=project_id)
    assert saved is not None  # just written
    return saved


def resolve_settings(
    session: Session, *, project_id: uuid.UUID, settings: Settings
) -> ResolvedExecutionSettings:
    """What a run of this project will actually use.

    The saved row where it has a value, the API-side default where it does not.
    """
    saved = load_settings(session, project_id=project_id)
    return ResolvedExecutionSettings(
        base_url_override=saved.base_url_override if saved else None,
        include_exploratory=bool(saved.include_exploratory) if saved else False,
        timeout_seconds=(
            saved.timeout_seconds
            if saved and saved.timeout_seconds is not None
            else settings.execution_timeout_seconds
        ),
        max_concurrency=(
            saved.max_concurrency
            if saved and saved.max_concurrency is not None
            else settings.execution_max_concurrency
        ),
        environment_label=saved.environment_label if saved else None,
        configured=saved is not None,
        # **Built once, here, attributed to this project.** Every consumer that
        # converts a suite needs the policy and none of them reads the column:
        # a policy carrying the wrong project's protected routes would produce
        # a `NEEDS_AUTH` indistinguishable from a correct one, which is why
        # `AuthenticationPolicy.for_project` refuses to answer about another.
        authentication=policy_from_mapping(
            saved.authentication if saved else None, project_id=str(project_id)
        ),
    )


# --- the one thing a setting changes about a case ----------------------------


def apply_base_url(payload: dict[str, Any], base_url: str | None) -> dict[str, Any]:
    """The case, with its URLs re-origined onto `base_url`.

    Rewrites the case's `url` and the value of every navigation step, keeping
    each path, query and fragment exactly as the approved suite cites it. The
    path is what the case is *about*; the origin is which deployment it is
    aimed at.

    A relative or unparseable URL is left alone rather than guessed at, and
    nothing else in the payload is touched - no step is added, no selector is
    changed, no value is substituted.

    Returns a new dict. The converted case is never mutated, because the same
    conversion is what the export endpoint serves.
    """
    if not base_url:
        return payload

    target = urlsplit(base_url)
    origin = (target.scheme, target.netloc)

    def rewritten(value: Any) -> Any:
        if not isinstance(value, str):
            return value
        parts = urlsplit(value)
        if not parts.scheme or not parts.netloc:
            return value
        return urlunsplit((origin[0], origin[1], parts.path, parts.query, parts.fragment))

    case = dict(payload)
    if "url" in case:
        case["url"] = rewritten(case["url"])

    steps = case.get("steps")
    if isinstance(steps, list):
        case["steps"] = [
            (
                {**step, "value": rewritten(step["value"])}
                if isinstance(step, dict)
                and "value" in step
                and str(step.get("action", "")).strip().lower() in _NAVIGATION_ACTIONS
                else step
            )
            for step in steps
        ]
    return case


#: The runner's navigation synonyms, whose value is a URL. Taken from the
#: contract so a renamed synonym cannot leave a step un-rewritten.
# Intersected with `RUNNER_ACTIONS` as it always was: a family name the
# contract publishes but this runner does not dispatch must not count here.
_NAVIGATION_ACTIONS = RUNNER_NAVIGATE_ACTIONS & RUNNER_ACTIONS
