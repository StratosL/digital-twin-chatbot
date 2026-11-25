"""Tests for the vector store factory — create_vector_store function."""

from unittest.mock import MagicMock

import pytest

from app.knowledge.stores import create_vector_store
from app.knowledge.stores.sqlite_vec_store import SqliteVecStore


def test_create_sqlite_vec_store():
    mock_session_factory = MagicMock()
    store = create_vector_store("sqlite-vec", mock_session_factory, 1536)
    assert isinstance(store, SqliteVecStore)


def test_create_pgvector_store():
    pytest.importorskip("pgvector")
    from app.knowledge.stores.pgvector_store import PgvectorStore

    mock_session_factory = MagicMock()
    store = create_vector_store("pgvector", mock_session_factory, 1536)
    assert isinstance(store, PgvectorStore)


def test_create_unknown_store_raises():
    mock_session_factory = MagicMock()
    with pytest.raises(ValueError, match="Unknown vector store backend"):
        create_vector_store("redis", mock_session_factory, 1536)
