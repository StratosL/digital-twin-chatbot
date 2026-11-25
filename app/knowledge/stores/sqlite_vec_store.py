"""sqlite-vec implementation of the VectorStore protocol."""

import json

import structlog
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.knowledge.vectorstore import SearchResult, VectorEntry

logger = structlog.stdlib.get_logger("knowledge.stores.sqlite_vec")


class SqliteVecStore:
    """VectorStore backed by SQLite + sqlite-vec extension.

    Note: sqlite-vec virtual tables require INTEGER PRIMARY KEY, so entry IDs
    must be numeric strings (e.g. "1", "42"). Non-numeric IDs will raise ValueError.
    """

    def __init__(self, session_factory: async_sessionmaker[AsyncSession]) -> None:
        self._session_factory = session_factory

    async def init_schema(self) -> None:
        """No-op — sqlite-vec schema is created in database.init_db."""

    @staticmethod
    def _int_id(entry_id: str) -> int:
        """Convert string ID to int, raising a clear error for non-numeric IDs."""
        try:
            return int(entry_id)
        except ValueError:
            msg = (
                f"SqliteVecStore requires numeric string IDs (sqlite-vec uses INTEGER PRIMARY KEY), "
                f"got {entry_id!r}"
            )
            raise ValueError(msg) from None

    async def add(self, entries: list[VectorEntry]) -> None:
        """Insert or replace knowledge entries and their embeddings."""
        # Validate all IDs upfront before any DB operations
        for entry in entries:
            self._int_id(entry.id)

        async with self._session_factory() as session:
            for entry in entries:
                await session.execute(
                    text(
                        "INSERT OR REPLACE INTO knowledge_entries (id, category, question, answer) "
                        "VALUES (:id, :cat, :q, :a)"
                    ),
                    {
                        "id": entry.id,
                        "cat": str(entry.metadata.get("category", "")),
                        "q": str(entry.metadata.get("question", "")),
                        "a": entry.text,
                    },
                )
                # vec0 virtual tables don't support INSERT OR REPLACE —
                # delete existing row first for upsert semantics.
                int_id = self._int_id(entry.id)
                await session.execute(
                    text("DELETE FROM vec_knowledge WHERE entry_id = :entry_id"),
                    {"entry_id": int_id},
                )
                await session.execute(
                    text(
                        "INSERT INTO vec_knowledge(entry_id, embedding) "
                        "VALUES (:entry_id, :embedding)"
                    ),
                    {"entry_id": int_id, "embedding": json.dumps(entry.embedding)},
                )
            await session.commit()
        logger.info("knowledge.stores.sqlite_vec.added", count=len(entries))

    async def search(self, embedding: list[float], *, top_k: int = 3) -> list[SearchResult]:
        """KNN search against vec_knowledge, joining knowledge_entries for metadata."""
        embedding_json = json.dumps(embedding)
        async with self._session_factory() as session:
            vec_results = await session.execute(
                text(
                    "SELECT entry_id, distance FROM vec_knowledge "
                    "WHERE embedding MATCH :embedding AND k = :k "
                    "ORDER BY distance"
                ),
                {"embedding": embedding_json, "k": top_k},
            )
            rows = vec_results.fetchall()
            if not rows:
                return []

            # Build {entry_id: distance} map preserving KNN order
            distance_by_id = {int(row[0]): float(row[1]) for row in rows}
            entry_ids = list(distance_by_id.keys())

            # Single query instead of N+1
            placeholders = ", ".join(f":id_{i}" for i in range(len(entry_ids)))
            params = {f"id_{i}": eid for i, eid in enumerate(entry_ids)}
            # Placeholders are bind-parameter names (:id_0, :id_1, ...), not user input
            entry_results = await session.execute(
                text(
                    f"SELECT id, category, question, answer "  # noqa: S608
                    f"FROM knowledge_entries WHERE id IN ({placeholders})"
                ),
                params,
            )
            entry_rows = {row[0]: row for row in entry_results.fetchall()}

            # Reassemble results in KNN distance order
            results: list[SearchResult] = []
            for eid in entry_ids:
                entry_row = entry_rows.get(eid)
                if entry_row:
                    results.append(
                        SearchResult(
                            entry=VectorEntry(
                                id=str(eid),
                                text=entry_row[3],
                                embedding=[],
                                metadata={
                                    "category": entry_row[1],
                                    "question": entry_row[2],
                                },
                            ),
                            score=distance_by_id[eid],
                        )
                    )
        return results

    async def delete(self, ids: list[str]) -> None:
        """Delete entries by ID from both tables."""
        async with self._session_factory() as session:
            for entry_id in ids:
                int_id = self._int_id(entry_id)
                await session.execute(
                    text("DELETE FROM vec_knowledge WHERE entry_id = :id"),
                    {"id": int_id},
                )
                await session.execute(
                    text("DELETE FROM knowledge_entries WHERE id = :id"),
                    {"id": int_id},
                )
            await session.commit()
        logger.info("knowledge.stores.sqlite_vec.deleted", count=len(ids))

    async def delete_all(self) -> None:
        """Delete all entries and embeddings."""
        async with self._session_factory() as session:
            await session.execute(text("DELETE FROM vec_knowledge"))
            await session.execute(text("DELETE FROM knowledge_entries"))
            await session.commit()
        logger.info("knowledge.stores.sqlite_vec.deleted_all")

    async def count(self) -> int:
        """Return the number of knowledge entries."""
        async with self._session_factory() as session:
            result = await session.execute(text("SELECT COUNT(*) FROM knowledge_entries"))
            return int(result.scalar_one())
