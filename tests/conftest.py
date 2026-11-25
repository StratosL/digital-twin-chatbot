import asyncio
from collections.abc import AsyncIterator
from unittest.mock import AsyncMock

import httpx
import pytest
import sqlite_vec
from httpx import ASGITransport, AsyncClient
from pydantic_ai import Embedder, models
from pydantic_ai.embeddings import TestEmbeddingModel
from pydantic_ai.models.test import TestModel
from sqlalchemy import event, text
from sqlalchemy.ext.asyncio import (
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)

from app.agent.agent import chatbot_agent
from app.agent.deps import ChatbotDeps
from app.chat.memory import ChatMemory
from app.core.config import settings
from app.core.database import Base
from app.core.rate_limit import limiter
from app.main import app

# Prevent real LLM API calls in tests
models.ALLOW_MODEL_REQUESTS = False


@pytest.fixture(autouse=True)
def turnstile_off(monkeypatch: pytest.MonkeyPatch):
    """Keep the Turnstile check off, whatever a local .env holds, so no test calls Cloudflare.

    A test that needs the check on sets its own key and mocks the verify call.
    """
    monkeypatch.setattr(settings, "turnstile_sitekey", "")
    monkeypatch.setattr(settings, "turnstile_secret_key", "")


def _setup_vec_extension(dbapi_connection, connection_record):
    """Load sqlite-vec extension — unwraps aiosqlite's adapted connection."""
    try:
        raw_conn = dbapi_connection._connection._conn
    except AttributeError:
        msg = (
            "Failed to unwrap aiosqlite connection for sqlite-vec loading. "
            "Check SQLAlchemy/aiosqlite version compatibility."
        )
        raise RuntimeError(msg) from None
    raw_conn.enable_load_extension(True)
    sqlite_vec.load(raw_conn)
    raw_conn.enable_load_extension(False)
    raw_conn.execute("PRAGMA foreign_keys=ON")


@pytest.fixture
async def test_engine():
    """Create an in-memory SQLite engine with sqlite-vec for testing."""
    engine = create_async_engine(
        "sqlite+aiosqlite://",
        echo=False,
        connect_args={"check_same_thread": False},
    )

    event.listen(engine.sync_engine, "connect", _setup_vec_extension)

    async with engine.begin() as conn:
        await conn.run_sync(Base.metadata.create_all)
        await conn.execute(
            text("""
            CREATE VIRTUAL TABLE IF NOT EXISTS vec_knowledge USING vec0(
                entry_id INTEGER PRIMARY KEY,
                embedding float[1536] distance_metric=cosine
            )
        """)
        )

    yield engine

    await engine.dispose()


@pytest.fixture
async def test_session(test_engine) -> AsyncIterator[AsyncSession]:
    """Provide an async session bound to the test engine."""
    session_factory = async_sessionmaker(test_engine, expire_on_commit=False)
    async with session_factory() as session:
        yield session


@pytest.fixture
def chat_memory() -> ChatMemory:
    """A fresh in-memory chat store: the live chats and today's counts, nothing else."""
    return ChatMemory(idle_minutes=settings.conversation_idle_minutes)


@pytest.fixture
async def test_client(chat_memory: ChatMemory) -> AsyncIterator[AsyncClient]:
    """Provide an async HTTP client for testing FastAPI endpoints."""
    app.state.memory = chat_memory

    # Set up mock embedder and store on app state for integration tests
    mock_store = AsyncMock()
    mock_store.init_schema = AsyncMock()
    mock_store.search = AsyncMock(return_value=[])
    mock_store.count = AsyncMock(return_value=0)
    mock_store.add = AsyncMock()
    mock_store.delete = AsyncMock()
    mock_store.delete_all = AsyncMock()

    embedder = Embedder("openai:text-embedding-3-small")

    app.state.embedder = embedder
    app.state.store = mock_store

    # Disable rate limiting for integration tests
    limiter.enabled = False

    # Override embedder with TestEmbeddingModel to prevent real API calls
    with embedder.override(model=TestEmbeddingModel()):
        async with httpx.AsyncClient(timeout=30.0) as http_client:
            app.state.http_client = http_client
            transport = ASGITransport(app=app)
            async with AsyncClient(transport=transport, base_url="http://test") as client:
                yield client

    limiter.enabled = True


@pytest.fixture
def mock_http_client():
    """Mock httpx.AsyncClient for tool tests."""
    return AsyncMock(spec=httpx.AsyncClient)


@pytest.fixture
def test_embedder():
    """Embedder backed by TestEmbeddingModel for deterministic unit tests."""
    embedder = Embedder("openai:text-embedding-3-small")
    with embedder.override(model=TestEmbeddingModel()):
        yield embedder


@pytest.fixture
def mock_store():
    """Mock VectorStore for unit tests."""
    store = AsyncMock()
    store.init_schema = AsyncMock()
    store.search = AsyncMock(return_value=[])
    store.count = AsyncMock(return_value=0)
    store.add = AsyncMock()
    store.delete = AsyncMock()
    store.delete_all = AsyncMock()
    return store


@pytest.fixture
async def chatbot_deps(mock_http_client, test_embedder, mock_store):
    """Standard ChatbotDeps for tool unit tests."""
    return ChatbotDeps(
        http_client=mock_http_client,
        embedder=test_embedder,
        store=mock_store,
        tool_events=asyncio.Queue(),
    )


@pytest.fixture
def override_agent():
    """Override chatbot_agent with TestModel for agent-level tests."""
    with chatbot_agent.override(model=TestModel()):
        yield
