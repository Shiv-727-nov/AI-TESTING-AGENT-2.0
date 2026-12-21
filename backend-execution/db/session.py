"""Database engine, transactional session scope, and schema initialization."""

from __future__ import annotations

import contextlib
import os
import threading
from typing import Iterator, Optional

from sqlalchemy import Engine, create_engine, event, text
from sqlalchemy.orm import Session, sessionmaker

from core.logging_config import get_logger
from core.settings import get_settings
from db.models import Base

logger = get_logger("db")

_lock = threading.Lock()
_engine: Optional[Engine] = None
_SessionLocal: Optional[sessionmaker[Session]] = None


def _configure_sqlite_pragmas(dbapi_connection, connection_record) -> None:  # type: ignore[no-untyped-def]
    cursor = dbapi_connection.cursor()
    cursor.execute("PRAGMA foreign_keys=ON")
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    cursor.close()


def get_engine() -> Engine:
    global _engine, _SessionLocal
    with _lock:
        if _engine is None:
            settings = get_settings()
            db_url = settings.database_url
            connect_args = {}
            if db_url.startswith("sqlite"):
                connect_args["check_same_thread"] = False
                # Ensure parent directory exists for SQLite file databases
                if db_url.startswith("sqlite:///"):
                    file_part = db_url.replace("sqlite:///", "", 1)
                    if file_part and file_part != ":memory:":
                        os.makedirs(os.path.dirname(os.path.abspath(file_part)), exist_ok=True)
            _engine = create_engine(
                db_url,
                connect_args=connect_args,
                pool_pre_ping=True,
                future=True,
            )
            if db_url.startswith("sqlite"):
                event.listen(_engine, "connect", _configure_sqlite_pragmas)
            _SessionLocal = sessionmaker(bind=_engine, autoflush=False, expire_on_commit=False)
        return _engine


def init_db() -> None:
    """Create tables if missing (paired with Alembic migrations for production)."""
    engine = get_engine()
    Base.metadata.create_all(bind=engine)


def reset_db_engine() -> None:
    global _engine, _SessionLocal
    with _lock:
        if _engine is not None:
            _engine.dispose()
        _engine = None
        _SessionLocal = None


@contextlib.contextmanager
def get_db_session() -> Iterator[Session]:
    """Provide a transactional SQLAlchemy session with automatic commit/rollback."""
    get_engine()
    assert _SessionLocal is not None
    session = _SessionLocal()
    try:
        yield session
        session.commit()
    except Exception:
        session.rollback()
        raise
    finally:
        session.close()


def check_db_health() -> bool:
    try:
        engine = get_engine()
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        return True
    except Exception as exc:
        logger.error("Database readiness probe failed", extra={"extra_data": {"error": str(exc)}})
        return False
