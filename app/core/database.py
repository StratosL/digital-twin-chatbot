from datetime import datetime

import structlog
from sqlalchemy import String, Text, event, func, text
from sqlalchemy.ext.asyncio import (
    AsyncAttrs,
    async_sessionmaker,
    create_async_engine,
)
from sqlalchemy.orm import DeclarativeBase, Mapped, mapped_column

from app.core.config import settings

logger = structlog.stdlib.get_logger("database")


def _is_sqlite() -> bool:
    """Check whether the configured database is SQLite."""
    return settings.database_url.startswith("sqlite")


class Base(AsyncAttrs, DeclarativeBase):
    """Base class for all ORM models.

    The database holds the knowledge base only. Chats are never written to it: they live in
    memory while they last (`app/chat/memory.py`, D-3).
    """


class KnowledgeEntry(Base):
    __tablename__ = "knowledge_entries"

    id: Mapped[int] = mapped_column(primary_key=True)
    category: Mapped[str] = mapped_column(String)
    question: Mapped[str] = mapped_column(Text)
    answer: Mapped[str] = mapped_column(Text)


class EmbeddingMetadata(Base):
    """Single-row table tracking the current embedding state for change detection."""

    __tablename__ = "embedding_metadata"

    id: Mapped[int] = mapped_column(primary_key=True)  # always 1
    embedding_model: Mapped[str] = mapped_column(String)
    embedding_dimensions: Mapped[int] = mapped_column()
    content_hash: Mapped[str] = mapped_column(String)
    entry_count: Mapped[int] = mapped_column()
    created_at: Mapped[datetime] = mapped_column(server_default=func.now())


# Engine and session factory
engine = create_async_engine(settings.database_url, echo=False)


if _is_sqlite():
    import sqlite_vec  # pyright: ignore[reportMissingTypeStubs]

    @event.listens_for(engine.sync_engine, "connect")
    def _load_sqlite_extensions(dbapi_connection: object, _connection_record: object) -> None:
        # aiosqlite's AsyncAdapt_aiosqlite_connection wraps aiosqlite.Connection
        # which wraps sqlite3.Connection. We need the raw sqlite3 connection for
        # extension loading. Tested with SQLAlchemy 2.0+ / aiosqlite 0.21+.
        try:
            aiosqlite_conn = getattr(dbapi_connection, "_connection", None)
            raw_conn = aiosqlite_conn._conn if aiosqlite_conn is not None else dbapi_connection
        except AttributeError:
            msg = (
                "Failed to unwrap aiosqlite connection for sqlite-vec loading. "
                "Check SQLAlchemy/aiosqlite version compatibility."
            )
            raise RuntimeError(msg) from None
        raw_conn.enable_load_extension(True)  # type: ignore[union-attr]
        sqlite_vec.load(raw_conn)  # pyright: ignore[reportArgumentType]
        raw_conn.enable_load_extension(False)  # type: ignore[union-attr]
        raw_conn.execute("PRAGMA journal_mode=WAL")  # type: ignore[union-attr]
        raw_conn.execute("PRAGMA foreign_keys=ON")  # type: ignore[union-attr]


async_session_factory = async_sessionmaker(engine, expire_on_commit=False)


async def init_db() -> None:
    """Create all ORM tables and (for SQLite) the vec_knowledge virtual table."""
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)

        if _is_sqlite() and settings.vector_store == "sqlite-vec":
            # Safe: embedding_dimensions is validated as int by pydantic-settings;
            # DDL statements don't support parameterized placeholders.
            await conn.execute(
                text(f"""
                CREATE VIRTUAL TABLE IF NOT EXISTS vec_knowledge USING vec0(
                    entry_id INTEGER PRIMARY KEY,
                    embedding float[{settings.embedding_dimensions}] distance_metric=cosine
                )
            """)
            )
    logger.info("database.initialization_completed")


async def dispose_engine() -> None:
    """Dispose the engine on shutdown."""
    await engine.dispose()
