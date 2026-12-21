"""
Database connection and session management.

Engine creation is lazy so tests can set DATABASE_URL before first DB use.
"""
from contextlib import contextmanager
from typing import Generator

from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

from backend.config import get_settings
from backend.database.models import Base

_engine = None
_SessionFactory = None


def get_engine():
    global _engine
    if _engine is None:
        settings = get_settings()
        _engine = create_engine(
            settings.database_url,
            connect_args={"check_same_thread": False} if "sqlite" in settings.database_url else {},
            echo=False,
        )
        if _engine.dialect.name == "sqlite":
            event.listen(_engine, "connect", _enable_foreign_keys)
    return _engine


def _enable_foreign_keys(connection, _):
    connection.execute("PRAGMA foreign_keys=ON")


def _session_factory():
    global _SessionFactory
    if _SessionFactory is None:
        _SessionFactory = sessionmaker(autocommit=False, autoflush=False, bind=get_engine())
    return _SessionFactory


def init_db():
    Base.metadata.create_all(bind=get_engine())


def get_db() -> Generator[Session, None, None]:
    db = _session_factory()()
    try:
        yield db
    finally:
        db.close()


@contextmanager
def get_db_context():
    db = _session_factory()()
    try:
        yield db
        db.commit()
    except Exception:
        db.rollback()
        raise
    finally:
        db.close()


# Backwards compatibility: SessionLocal as callable factory
def SessionLocal():
    return _session_factory()()
