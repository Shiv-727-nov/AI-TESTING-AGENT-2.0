"""Database plumbing.

Owns the SQLAlchemy engine, the session factory, and the declarative `Base`
that ORM models will inherit from in Step 2.

Importing this module does not open a database connection: SQLAlchemy
`create_engine` is lazy, so the app can start (and `/health` can respond)
even if Postgres is unreachable. Failures surface only when a session
actually tries to talk to the database.
"""

from collections.abc import Iterator
from contextlib import contextmanager

import sqlalchemy as sa
from sqlalchemy import MetaData, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

_settings = get_settings()

# `pool_pre_ping=True` transparently retries a stale connection instead of
# raising, which matters for long-lived dev sessions where Postgres may have
# been restarted.
engine = create_engine(
    _settings.database_url,
    pool_pre_ping=True,
    future=True,
)

SessionLocal: sessionmaker[Session] = sessionmaker(
    bind=engine,
    autoflush=False,
    autocommit=False,
    expire_on_commit=False,
    future=True,
)


# Deterministic constraint/index names so Alembic migrations and autogenerate
# comparisons stay stable across environments.
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_N_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """Declarative base for all ORM models (see `app.models`)."""

    metadata = MetaData(naming_convention=NAMING_CONVENTION)


def get_db() -> Iterator[Session]:
    """FastAPI dependency that yields a scoped SQLAlchemy session.

    Usage (later steps):
        @router.get("/things")
        def list_things(db: Session = Depends(get_db)) -> ...:
            ...
    """
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def session_scope() -> Iterator[Session]:
    """Transactional session for work outside a FastAPI request.

    Commits on success, rolls back on any exception, and always closes.
    Use it from pipeline services and background jobs; request handlers keep
    using the `get_db` dependency.

    Because everything inside the block shares one transaction, it is also how
    multi-statement invariants are kept — notably promoting an artifact
    version, where the old `is_current` row must be cleared before the new one
    is set (see `docs/ARCHITECTURE.md` -> Version promotion).

        with session_scope() as db:
            db.add(row)
    """
    db = SessionLocal()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


def count_of(session: Session, query: sa.Select) -> int:
    """How many rows `query` would return, without loading them.

    Ordering is dropped first: it changes nothing about a count and only costs
    a sort. Shared by every paged list, whichever layer builds the query.
    """
    return session.execute(
        sa.select(sa.func.count()).select_from(query.order_by(None).subquery())
    ).scalar_one()
