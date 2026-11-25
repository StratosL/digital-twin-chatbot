"""Tests for SqliteVecStore using in-memory SQLite + sqlite-vec."""

import pytest
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.knowledge.stores.sqlite_vec_store import SqliteVecStore
from app.knowledge.vectorstore import VectorEntry


@pytest.fixture
async def store(test_engine):
    """Create a SqliteVecStore backed by the test in-memory engine."""
    session_factory = async_sessionmaker(test_engine, expire_on_commit=False)
    return SqliteVecStore(session_factory)


def _make_entry(entry_id: str, embedding: list[float] | None = None) -> VectorEntry:
    """Helper to build a VectorEntry with a 1536-dim embedding."""
    if embedding is None:
        embedding = [0.1] * 1536
    return VectorEntry(
        id=entry_id,
        text=f"Answer for {entry_id}",
        embedding=embedding,
        metadata={"category": "test", "question": f"Question {entry_id}?"},
    )


async def test_add_and_count(store):
    assert await store.count() == 0
    await store.add([_make_entry("1"), _make_entry("2")])
    assert await store.count() == 2


async def test_search_returns_results(store):
    entries = [_make_entry("1"), _make_entry("2"), _make_entry("3")]
    await store.add(entries)

    # Search with the same embedding — should return results sorted by distance
    results = await store.search([0.1] * 1536, top_k=2)
    assert len(results) == 2
    assert results[0].entry.text.startswith("Answer for")
    assert results[0].score >= 0.0


async def test_search_empty_store(store):
    results = await store.search([0.1] * 1536, top_k=3)
    assert results == []


async def test_delete(store):
    await store.add([_make_entry("1"), _make_entry("2")])
    assert await store.count() == 2

    await store.delete(["1"])
    assert await store.count() == 1


async def test_add_upsert(store):
    """Adding the same ID twice should upsert, not duplicate."""
    await store.add([_make_entry("1")])
    await store.add([_make_entry("1")])
    assert await store.count() == 1


async def test_add_non_numeric_id_raises(store):
    """Non-numeric string IDs should raise ValueError with a clear message."""
    entry = _make_entry("not-a-number")
    with pytest.raises(ValueError, match="SqliteVecStore requires numeric string IDs"):
        await store.add([entry])


async def test_delete_all(store):
    await store.add([_make_entry("1"), _make_entry("2"), _make_entry("3")])
    assert await store.count() == 3
    await store.delete_all()
    assert await store.count() == 0
