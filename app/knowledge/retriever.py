"""Knowledge retriever — semantic search using Embedder + VectorStore."""

from typing import Any

import structlog
from pydantic_ai import Embedder

from app.knowledge.vectorstore import VectorStore

logger = structlog.stdlib.get_logger("knowledge.retriever")


async def search_knowledge(
    query: str,
    *,
    embedder: Embedder,
    store: VectorStore,
    top_k: int = 3,
) -> list[dict[str, Any]]:
    """Embed a query and return the nearest knowledge entries via vector search.

    The query is not logged: the model writes it from the visitor's message (D-3).
    """
    logger.info("knowledge.retriever.search_started", top_k=top_k)

    result = await embedder.embed_query(query)
    query_embedding = list(result.embeddings[0])

    results = await store.search(query_embedding, top_k=top_k)

    formatted: list[dict[str, Any]] = [
        {
            "question": r.entry.metadata.get("question", ""),
            "answer": r.entry.text,
            "category": r.entry.metadata.get("category", ""),
            "distance": r.score,
        }
        for r in results
    ]

    logger.info(
        "knowledge.retriever.search_completed",
        results_count=len(formatted),
        top_distance=formatted[0]["distance"] if formatted else None,
    )
    return formatted
