"""PgvectorStore against a real PostgreSQL with pgvector. Skipped without PGVECTOR_TEST_URL.

    docker run -d --rm -e POSTGRES_HOST_AUTH_METHOD=trust -p 127.0.0.1:55432:5432 \\
      pgvector/pgvector:0.8.7-pg18
    PGVECTOR_TEST_URL=postgresql+asyncpg://postgres@127.0.0.1:55432/postgres \\
      uv run --extra postgres pytest tests/integration/test_pgvector_store.py -v

The CI job `pgvector` runs it against the same image. Each test starts from empty tables, built
the way the app builds them on startup: `Base.metadata.create_all`, then `init_schema`.
"""

import json
import os
from collections.abc import AsyncIterator
from types import SimpleNamespace

import pytest

# Skipped only without the URL. With it set, as in the CI job, a missing package is an import
# error, not a skip that leaves the job green.
PGVECTOR_TEST_URL = os.environ.get("PGVECTOR_TEST_URL", "")
if not PGVECTOR_TEST_URL:
    pytest.skip("set PGVECTOR_TEST_URL to a PostgreSQL with pgvector", allow_module_level=True)

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine  # noqa: E402

from app.core.database import Base  # noqa: E402
from app.knowledge.loader import KNOWLEDGE_DATA_PATH, load_knowledge  # noqa: E402
from app.knowledge.stores.pgvector_store import PgvectorStore  # noqa: E402
from app.knowledge.vectorstore import VectorEntry  # noqa: E402

DIMENSIONS = 3


@pytest.fixture
async def session_factory() -> AsyncIterator[async_sessionmaker[AsyncSession]]:
    engine = create_async_engine(PGVECTOR_TEST_URL)
    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.drop_all)
        await conn.run_sync(Base.metadata.create_all)
    yield async_sessionmaker(engine, expire_on_commit=False)
    await engine.dispose()


@pytest.fixture
async def store(session_factory: async_sessionmaker[AsyncSession]) -> PgvectorStore:
    pg_store = PgvectorStore(session_factory, DIMENSIONS)
    await pg_store.init_schema()
    return pg_store


def _entry(entry_id: int, embedding: list[float], answer: str | None = None) -> VectorEntry:
    return VectorEntry(
        id=str(entry_id),
        text=answer or f"Answer {entry_id}",
        embedding=embedding,
        metadata={"category": "test", "question": f"Question {entry_id}?"},
    )


async def test_add_and_count(store: PgvectorStore):
    assert await store.count() == 0
    await store.add([_entry(1, [1.0, 0.0, 0.0]), _entry(2, [0.0, 1.0, 0.0])])
    assert await store.count() == 2


async def test_search_returns_the_nearest_first_with_its_metadata(store: PgvectorStore):
    await store.add(
        [
            _entry(1, [1.0, 0.0, 0.0]),
            _entry(2, [0.0, 1.0, 0.0]),
            _entry(3, [0.7, 0.7, 0.0]),
        ]
    )

    results = await store.search([0.9, 0.1, 0.0], top_k=2)

    assert [r.entry.id for r in results] == ["1", "3"]
    assert results[0].entry.text == "Answer 1"
    assert results[0].entry.metadata == {"category": "test", "question": "Question 1?"}
    assert 0.0 <= results[0].score < results[1].score


async def test_search_empty_store(store: PgvectorStore):
    assert await store.search([1.0, 0.0, 0.0], top_k=3) == []


async def test_add_replaces_an_entry_with_the_same_id(store: PgvectorStore):
    await store.add([_entry(1, [1.0, 0.0, 0.0])])
    await store.add([_entry(1, [0.0, 1.0, 0.0], answer="New answer")])

    assert await store.count() == 1
    [result] = await store.search([0.0, 1.0, 0.0], top_k=1)
    assert result.entry.text == "New answer"
    assert result.score == pytest.approx(0.0, abs=1e-6)


async def test_delete(store: PgvectorStore):
    await store.add([_entry(1, [1.0, 0.0, 0.0]), _entry(2, [0.0, 1.0, 0.0])])

    await store.delete(["1"])

    assert await store.count() == 1
    assert [r.entry.id for r in await store.search([1.0, 0.0, 0.0], top_k=5)] == ["2"]


async def test_delete_all(store: PgvectorStore):
    await store.add([_entry(1, [1.0, 0.0, 0.0]), _entry(2, [0.0, 1.0, 0.0])])

    await store.delete_all()

    assert await store.count() == 0


async def test_init_schema_runs_again_on_the_next_start(store: PgvectorStore):
    """Every start runs it on the tables the last start left."""
    await store.add([_entry(1, [1.0, 0.0, 0.0])])

    await store.init_schema()

    assert await store.count() == 1


class _FakeEmbedder:
    """Stands in for the embedding API: one distinct vector per text, and a count of calls."""

    def __init__(self) -> None:
        self.calls = 0

    async def embed_documents(self, texts: list[str]) -> SimpleNamespace:
        self.calls += 1
        return SimpleNamespace(embeddings=[[1.0, float(i), 0.0] for i in range(len(texts))])


async def test_the_startup_loader_fills_the_store_from_knowledge_json(
    store: PgvectorStore, session_factory: async_sessionmaker[AsyncSession]
):
    """What a start with VECTOR_STORE=pgvector runs: the shipped entries, then the fingerprint.
    The second start finds the fingerprint and embeds nothing."""
    embedder = _FakeEmbedder()

    for _ in range(2):
        await load_knowledge(
            embedder,  # type: ignore[arg-type]
            store,
            session_factory=session_factory,
            embedding_model="test:fake",
            embedding_dimensions=DIMENSIONS,
        )

    assert await store.count() == len(json.loads(KNOWLEDGE_DATA_PATH.read_text()))
    assert embedder.calls == 1
