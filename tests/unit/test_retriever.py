"""Tests for the knowledge retriever — search_knowledge function."""

from unittest.mock import AsyncMock

from app.knowledge.retriever import search_knowledge
from app.knowledge.vectorstore import SearchResult, VectorEntry


def _make_result(entry_id: str, score: float, metadata: dict | None = None) -> SearchResult:
    if metadata is None:
        metadata = {"question": f"Question {entry_id}?", "category": "test"}
    return SearchResult(
        entry=VectorEntry(
            id=entry_id,
            text=f"Answer for {entry_id}",
            embedding=[0.1] * 1536,
            metadata=metadata,
        ),
        score=score,
    )


async def test_search_knowledge_returns_formatted_results(test_embedder):
    store = AsyncMock()
    store.search = AsyncMock(return_value=[_make_result("1", 0.1), _make_result("2", 0.2)])

    results = await search_knowledge("test query", embedder=test_embedder, store=store)

    assert len(results) == 2
    assert results[0]["question"] == "Question 1?"
    assert results[0]["answer"] == "Answer for 1"
    assert results[0]["category"] == "test"
    assert results[0]["distance"] == 0.1
    assert results[1]["distance"] == 0.2


async def test_search_knowledge_empty_results(test_embedder):
    store = AsyncMock()
    store.search = AsyncMock(return_value=[])

    results = await search_knowledge("test query", embedder=test_embedder, store=store)

    assert results == []


async def test_search_knowledge_respects_top_k(test_embedder):
    store = AsyncMock()
    store.search = AsyncMock(return_value=[])

    await search_knowledge("test query", embedder=test_embedder, store=store, top_k=5)

    store.search.assert_called_once()
    _, kwargs = store.search.call_args
    assert kwargs["top_k"] == 5


async def test_search_knowledge_handles_missing_metadata(test_embedder):
    store = AsyncMock()
    store.search = AsyncMock(return_value=[_make_result("1", 0.1, metadata={})])

    results = await search_knowledge("test query", embedder=test_embedder, store=store)

    assert len(results) == 1
    assert results[0]["question"] == ""
    assert results[0]["category"] == ""
