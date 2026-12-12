"""PostgreSQL engine and session management."""

from collections.abc import Generator
from functools import lru_cache

from sqlalchemy import Engine, create_engine, text
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session, sessionmaker

from app.core.config import get_settings


class DatabaseNotConfiguredError(RuntimeError):
    """Raised when a database operation is requested without DATABASE_URL set."""


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Create and cache the SQLAlchemy Engine from environment configuration."""
    settings = get_settings()
    database_url = settings.get_database_url()
    if not database_url:
        raise DatabaseNotConfiguredError("DATABASE_URL is not configured.")

    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=10,
        future=True,
    )


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Create and cache the SQLAlchemy session factory."""
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
        class_=Session,
    )


def clear_db_caches() -> None:
    """Dispose cached engine/session factory (useful for tests or config reloads)."""
    if get_engine.cache_info().currsize > 0:
        try:
            get_engine().dispose()
        except Exception:
            pass
    get_session_factory.cache_clear()
    get_engine.cache_clear()


def get_db_session() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a scoped SQLAlchemy Session."""
    session = get_session_factory()()
    try:
        yield session
    finally:
        session.close()


def check_database_connection() -> tuple[str, str]:
    """Check PostgreSQL connectivity safely without exposing credentials.

    Returns:
        Tuple of (status, safe_detail) where status is one of:
        'connected', 'not_configured', or 'unreachable'.
    """
    settings = get_settings()
    if not settings.get_database_url():
        return ("not_configured", "DATABASE_URL is not configured.")

    try:
        engine = get_engine()
        with engine.connect() as connection:
            connection.execute(text("SELECT 1"))
        return ("connected", "PostgreSQL connection succeeded.")
    except ModuleNotFoundError as exc:
        return ("unreachable", f"Database driver unavailable: {exc.name}.")
    except SQLAlchemyError:
        return ("unreachable", "PostgreSQL connection check failed.")
    except Exception:
        return ("unreachable", "Unexpected error during database health check.")
