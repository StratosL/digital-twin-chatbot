"""Tests for the knowledge loader — metadata-aware load_knowledge function."""

import hashlib
import json
from unittest.mock import AsyncMock, MagicMock, patch

from app.core.database import EmbeddingMetadata
from app.knowledge.loader import load_knowledge

EMBEDDING_MODEL = "openai:text-embedding-3-small"
EMBEDDING_DIMENSIONS = 1536


def _make_knowledge_data(count: int = 2) -> list[dict]:
    return [
        {
            "id": i,
            "question": f"Question {i}?",
            "answer": f"Answer {i}",
            "category": "test",
        }
        for i in range(1, count + 1)
    ]


def _content_hash(data: list[dict]) -> str:
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def _make_metadata(
    data: list[dict], model: str = EMBEDDING_MODEL, dims: int = EMBEDDING_DIMENSIONS
) -> EmbeddingMetadata:
    return EmbeddingMetadata(
        id=1,
        embedding_model=model,
        embedding_dimensions=dims,
        content_hash=_content_hash(data),
        entry_count=len(data),
    )


def _mock_session_factory(metadata: EmbeddingMetadata | None = None):
    """Create a mock session_factory that returns a session with metadata query support."""
    session = AsyncMock()
    result = MagicMock()
    result.scalar_one_or_none.return_value = metadata
    session.execute = AsyncMock(return_value=result)
    session.merge = AsyncMock()
    session.commit = AsyncMock()

    factory = MagicMock()
    context = AsyncMock()
    context.__aenter__ = AsyncMock(return_value=session)
    context.__aexit__ = AsyncMock(return_value=False)
    factory.return_value = context

    return factory, session


async def test_load_knowledge_skips_when_file_missing():
    embedder = AsyncMock()
    store = AsyncMock()
    factory, _ = _mock_session_factory()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = False
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    store.add.assert_not_called()


async def test_load_knowledge_skips_when_metadata_matches():
    data = _make_knowledge_data(2)
    metadata = _make_metadata(data)
    factory, _ = _mock_session_factory(metadata)

    embedder = AsyncMock()
    store = AsyncMock()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    store.add.assert_not_called()
    store.delete_all.assert_not_called()


async def test_load_knowledge_reloads_when_model_changed():
    data = _make_knowledge_data(2)
    metadata = _make_metadata(data, model="openai:text-embedding-ada-002")
    factory, _session = _mock_session_factory(metadata)

    embedder = AsyncMock()
    embed_result = MagicMock()
    embed_result.embeddings = [[0.1] * 1536, [0.2] * 1536]
    embedder.embed_documents = AsyncMock(return_value=embed_result)

    store = AsyncMock()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    store.delete_all.assert_called_once()
    store.add.assert_called_once()
    _session.merge.assert_called_once()
    _session.commit.assert_called_once()


async def test_load_knowledge_reloads_when_dimensions_changed():
    data = _make_knowledge_data(2)
    metadata = _make_metadata(data, dims=768)
    factory, _session = _mock_session_factory(metadata)

    embedder = AsyncMock()
    embed_result = MagicMock()
    embed_result.embeddings = [[0.1] * 1536, [0.2] * 1536]
    embedder.embed_documents = AsyncMock(return_value=embed_result)

    store = AsyncMock()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    store.delete_all.assert_called_once()
    store.add.assert_called_once()


async def test_load_knowledge_reloads_when_content_changed():
    data = _make_knowledge_data(2)
    metadata = _make_metadata(data)
    metadata.content_hash = "stale_hash_that_no_longer_matches"
    factory, _session = _mock_session_factory(metadata)

    embedder = AsyncMock()
    embed_result = MagicMock()
    embed_result.embeddings = [[0.1] * 1536, [0.2] * 1536]
    embedder.embed_documents = AsyncMock(return_value=embed_result)

    store = AsyncMock()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    store.delete_all.assert_called_once()
    store.add.assert_called_once()


async def test_load_knowledge_loads_on_first_run():
    data = _make_knowledge_data(2)
    factory, session = _mock_session_factory(metadata=None)

    embedder = AsyncMock()
    embed_result = MagicMock()
    embed_result.embeddings = [[0.1] * 1536, [0.2] * 1536]
    embedder.embed_documents = AsyncMock(return_value=embed_result)

    store = AsyncMock()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    store.delete_all.assert_called_once()
    store.add.assert_called_once()
    entries = store.add.call_args[0][0]
    assert len(entries) == 2
    assert entries[0].id == "1"
    assert entries[1].id == "2"
    session.merge.assert_called_once()


async def test_load_knowledge_handles_embedding_failure():
    data = _make_knowledge_data(2)
    factory, session = _mock_session_factory(metadata=None)

    embedder = AsyncMock()
    embedder.embed_documents = AsyncMock(side_effect=Exception("API error"))

    store = AsyncMock()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    store.delete_all.assert_not_called()
    store.add.assert_not_called()
    session.merge.assert_not_called()


async def test_a_failed_reload_keeps_the_entries_already_loaded():
    """The content changed and the embedding call fails: the old knowledge base stays, and
    the old fingerprint with it, so the next start tries again."""
    data = _make_knowledge_data(2)
    metadata = _make_metadata(data)
    metadata.content_hash = "stale_hash_that_no_longer_matches"
    factory, session = _mock_session_factory(metadata)

    embedder = AsyncMock()
    embedder.embed_documents = AsyncMock(side_effect=Exception("API error"))
    store = AsyncMock()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    store.delete_all.assert_not_called()
    store.add.assert_not_called()
    session.merge.assert_not_called()


async def test_a_reload_deletes_the_old_entries_only_after_embedding_the_new_ones():
    data = _make_knowledge_data(2)
    metadata = _make_metadata(data, model="openai:text-embedding-ada-002")
    factory, _ = _mock_session_factory(metadata)

    calls: list[str] = []
    embed_result = MagicMock()
    embed_result.embeddings = [[0.1] * 1536, [0.2] * 1536]
    embedder = AsyncMock()
    embedder.embed_documents = AsyncMock(
        side_effect=lambda _: calls.append("embed") or embed_result
    )
    store = AsyncMock()
    store.delete_all = AsyncMock(side_effect=lambda: calls.append("delete_all"))
    store.add = AsyncMock(side_effect=lambda _: calls.append("add"))

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    assert calls == ["embed", "delete_all", "add"]


async def test_load_knowledge_metadata_has_correct_entry_count():
    data = _make_knowledge_data(3)
    factory, session = _mock_session_factory(metadata=None)

    embedder = AsyncMock()
    embed_result = MagicMock()
    embed_result.embeddings = [[0.1] * 1536] * 3
    embedder.embed_documents = AsyncMock(return_value=embed_result)

    store = AsyncMock()

    with patch("app.knowledge.loader.KNOWLEDGE_DATA_PATH") as mock_path:
        mock_path.exists.return_value = True
        mock_path.read_text.return_value = json.dumps(data)
        await load_knowledge(
            embedder,
            store,
            session_factory=factory,
            embedding_model=EMBEDDING_MODEL,
            embedding_dimensions=EMBEDDING_DIMENSIONS,
        )

    merged_obj = session.merge.call_args[0][0]
    assert merged_obj.entry_count == 3
    assert merged_obj.embedding_model == EMBEDDING_MODEL
    assert merged_obj.embedding_dimensions == EMBEDDING_DIMENSIONS
    assert merged_obj.content_hash == _content_hash(data)
