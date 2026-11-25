"""pgvector implementation of the VectorStore protocol."""

from __future__ import annotations

try:
    import pgvector  # noqa: F401  # type: ignore[import-not-found]
except ImportError as e:
    msg = (
        "pgvector is required for the pgvector store backend. "
        "Install it with: uv pip install 'website-chatbot[postgres]'"
    )
    raise ImportError(msg) from e

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.knowledge.vectorstore import SearchResult, VectorEntry

logger = structlog.stdlib.get_logger("knowledge.stores.pgvector")


class PgvectorStore:
    """VectorStore backed by PostgreSQL + pgvector extension."""

    def __init__(
        self,
        session_factory: async_sessionmaker[AsyncSession],
        embedding_dimensions: int,
    ) -> None:
        self._session_factory = session_factory
        self._dimensions = embedding_dimensions

    async def init_schema(self) -> None:
        """Create the pgvector extension and add embedding column if missing."""
        async with self._session_factory() as session:
            await session.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            # Safe: self._dimensions is validated as int by pydantic-settings;
            # DDL statements don't support parameterized placeholders.
            await session.execute(
                text(
                    f"ALTER TABLE knowledge_entries "
                    f"ADD COLUMN IF NOT EXISTS embedding vector({self._dimensions})"
                )
            )
            await session.commit()
        logger.info("knowledge.stores.pgvector.schema_initialized", dimensions=self._dimensions)

    async def add(self, entries: list[VectorEntry]) -> None:
        """Upsert knowledge entries with embeddings."""
        async with self._session_factory() as session:
            for entry in entries:
                await session.execute(
                    text(
                        "INSERT INTO knowledge_entries (id, category, question, answer, embedding) "
                        "VALUES (:id, :cat, :q, :a, :emb) "
                        "ON CONFLICT (id) DO UPDATE SET "
                        "category = EXCLUDED.category, question = EXCLUDED.question, "
                        "answer = EXCLUDED.answer, embedding = EXCLUDED.embedding"
                    ),
                    {
                        # knowledge_entries.id is an integer column, and asyncpg refuses "1"
                        "id": int(entry.id),
                        "cat": str(entry.metadata.get("category", "")),
                        "q": str(entry.metadata.get("question", "")),
                        "a": entry.text,
                        "emb": str(entry.embedding),
                    },
                )
            await session.commit()
        logger.info("knowledge.stores.pgvector.added", count=len(entries))

    async def search(self, embedding: list[float], *, top_k: int = 3) -> list[SearchResult]:
        """Cosine distance search using pgvector <=> operator."""
        async with self._session_factory() as session:
            result = await session.execute(
                text(
                    "SELECT id, category, question, answer, "
                    "embedding <=> :query_embedding AS distance "
                    "FROM knowledge_entries "
                    "WHERE embedding IS NOT NULL "
                    "ORDER BY distance LIMIT :k"
                ),
                {"query_embedding": str(embedding), "k": top_k},
            )
            rows = result.fetchall()

        return [
            SearchResult(
                entry=VectorEntry(
                    id=str(row[0]),
                    text=row[3],
                    embedding=[],
                    metadata={"category": row[1], "question": row[2]},
                ),
                score=float(row[4]),
            )
            for row in rows
        ]

    async def delete(self, ids: list[str]) -> None:
        """Delete entries by ID."""
        async with self._session_factory() as session:
            await session.execute(
                text("DELETE FROM knowledge_entries WHERE id = ANY(:ids)"),
                {"ids": [int(entry_id) for entry_id in ids]},
            )
            await session.commit()
        logger.info("knowledge.stores.pgvector.deleted", count=len(ids))

    async def delete_all(self) -> None:
        """Delete all entries (embeddings are a column, cleared automatically)."""
        async with self._session_factory() as session:
            await session.execute(text("DELETE FROM knowledge_entries"))
            await session.commit()
        logger.info("knowledge.stores.pgvector.deleted_all")

    async def count(self) -> int:
        """Return the number of knowledge entries."""
        async with self._session_factory() as session:
            result = await session.execute(text("SELECT COUNT(*) FROM knowledge_entries"))
            return int(result.scalar_one())
