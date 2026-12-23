"""Per-project execution configuration (M8, execution setup).

One row per project, holding the few things about a run an operator may
legitimately decide. It is deliberately small, and what is *absent* from it is
the point: the Phase 2 runner launches headless Chromium at 1440x900, always
takes per-step screenshots and always logs the network, and none of that is a
request parameter. A column for "browser" or "record video" would be a control
that changes nothing - a setting the UI could show and the runner would ignore
- so there is none.

What is here is what has an effect:

* `base_url_override` rewrites the origin of each converted case's URL before
  dispatch. The approved suite cites the origin it was recorded against; this
  is how the same signed-off suite is run against staging, or against a local
  fixture, without regenerating it. It is recorded on every run that used it,
  because a result obtained against a different origin must say so.
* `include_exploratory` chooses the export tier, which is the existing
  `?include_exploratory=` parameter made durable.
* `timeout_seconds` and `max_concurrency` override the API-side defaults per
  project. Both bound a real browser against someone's application.
* `environment_label` has no effect at all and is stored as a label only, so a
  reader of a run can tell which environment it was aimed at. Named here as a
  label rather than dressed up as a target.

**Where runs are dispatched is still not here.** `EXECUTION_BASE_URL` is API-side
configuration: pointing it per project would let a project's suite be sent at
whatever a user typed, which is a different trust decision from choosing which
of the operator's environments to aim at.
"""

from __future__ import annotations

import uuid
from typing import Any

import sqlalchemy as sa
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column

from app.db import Base
from app.models.mixins import TimestampMixin

__all__ = ["ExecutionConfig"]


class ExecutionConfig(TimestampMixin, Base):
    """The execution settings one project has saved.

    `project_id` is the primary key as well as the foreign key: a project has
    at most one configuration, so there is no version history to disambiguate
    and `INSERT ... ON CONFLICT DO UPDATE` is enough to save one.

    Every column is nullable or defaulted, so "no configuration yet" is a real
    state rather than a row full of invented values. A project without a row
    runs on the API-side defaults, which is what it did before this table
    existed.
    """

    __tablename__ = "execution_configs"

    project_id: Mapped[uuid.UUID] = mapped_column(
        sa.Uuid,
        sa.ForeignKey("projects.id", ondelete="CASCADE"),
        primary_key=True,
    )

    #: The origin every dispatched case's URL is rewritten onto, or `None` to
    #: execute the URLs the approved suite actually cites.
    base_url_override: Mapped[str | None] = mapped_column(sa.String(2048), nullable=True)

    #: Run the exploratory tier as well. Those cases assert nothing, so they
    #: can only ever be recorded `INCONCLUSIVE` - which is why it is off by
    #: default and asked for explicitly.
    include_exploratory: Mapped[bool] = mapped_column(
        sa.Boolean, nullable=False, default=False, server_default=sa.false()
    )

    #: Per-case ceiling in seconds. `None` uses `EXECUTION_TIMEOUT_SECONDS`.
    timeout_seconds: Mapped[float | None] = mapped_column(sa.Float, nullable=True)

    #: How many cases may be in flight. `None` uses `EXECUTION_MAX_CONCURRENCY`.
    max_concurrency: Mapped[int | None] = mapped_column(sa.Integer, nullable=True)

    #: A label recorded with each run. No behaviour depends on it.
    environment_label: Mapped[str | None] = mapped_column(sa.String(120), nullable=True)

    #: Who saved it last, for the same reason approvals carry a name.
    updated_by: Mapped[str | None] = mapped_column(sa.String(120), nullable=True)

    #: This project's authentication declaration, in the shape
    #: `app.contracts.authentication.policy_from_mapping` reads: which profiles
    #: exist, which routes each protects, and whether every case runs signed
    #: in.
    #:
    #: **A declaration, never a credential.** A profile names the profile; the
    #: secret is read from the environment at execution time. This column is
    #: returned by the configuration endpoint and copied into run summaries, so
    #: a password here would be a password in both.
    #:
    #: Defaulted to `{}` rather than nullable, so "declared nothing" and "has
    #: no row" read the same - both are the empty policy, which is what every
    #: project was before this column existed.
    authentication: Mapped[dict[str, Any]] = mapped_column(
        JSONB, nullable=False, default=dict, server_default=sa.text("'{}'::jsonb")
    )
