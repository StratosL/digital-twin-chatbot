import asyncio
from dataclasses import dataclass, field

import httpx
from pydantic_ai import Embedder

from app.knowledge.vectorstore import VectorStore


@dataclass
class ChatbotDeps:
    """Dependency container injected into all agent tools via RunContext[ChatbotDeps]."""

    http_client: httpx.AsyncClient
    embedder: Embedder
    store: VectorStore
    conversation_id: str | None = None
    tool_events: asyncio.Queue[dict[str, str]] = field(
        default_factory=lambda: asyncio.Queue[dict[str, str]]()
    )
    # The question of each knowledge entry this run's searches returned, in order, repeats
    # included. The service lists them under the reply (SHOW-2).
    sources: list[str] = field(default_factory=lambda: list[str]())
