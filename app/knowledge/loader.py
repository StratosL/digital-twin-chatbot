"""Knowledge loader — parses knowledge.json, generates embeddings, loads into DB at startup."""

import hashlib
import json
from pathlib import Path

import structlog
from pydantic_ai import Embedder
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.database import EmbeddingMetadata
from app.knowledge.vectorstore import VectorEntry, VectorStore

logger = structlog.stdlib.get_logger("knowledge.loader")

KNOWLEDGE_DATA_PATH = Path(__file__).parent / "data" / "knowledge.json"


async def load_knowledge(
    embedder: Embedder,
    store: VectorStore,
    *,
    session_factory: async_sessionmaker[AsyncSession],
    embedding_model: str,
    embedding_dimensions: int,
) -> None:
    """Load knowledge entries and embeddings into the vector store.

    Uses a metadata fingerprint (model, dimensions, content hash) to detect
    changes. Wipes and re-embeds when any component differs.
    """
    if not KNOWLEDGE_DATA_PATH.exists():
        logger.info("knowledge.loader.skipped", reason="knowledge.json not found")
        return

    file_content = KNOWLEDGE_DATA_PATH.read_text()
    content_hash = hashlib.sha256(file_content.encode()).hexdigest()
    data = json.loads(file_content)
    entry_count = len(data)

    # Check stored metadata fingerprint
    async with session_factory() as session:
        result = await session.execute(select(EmbeddingMetadata).where(EmbeddingMetadata.id == 1))
        metadata = result.scalar_one_or_none()

    if metadata is not None:
        if (
            metadata.embedding_model == embedding_model
            and metadata.embedding_dimensions == embedding_dimensions
            and metadata.content_hash == content_hash
            and metadata.entry_count == entry_count
        ):
            logger.info("knowledge.loader.already_loaded", entry_count=entry_count)
            return

        # Log specific reason for reload
        reasons: list[str] = []
        if metadata.embedding_model != embedding_model:
            reasons.append(f"model changed: {metadata.embedding_model} → {embedding_model}")
        if metadata.embedding_dimensions != embedding_dimensions:
            reasons.append(
                f"dimensions changed: {metadata.embedding_dimensions} → {embedding_dimensions}"
            )
        if metadata.content_hash != content_hash:
            reasons.append("knowledge content changed")
        if metadata.entry_count != entry_count:
            reasons.append(f"entry count changed: {metadata.entry_count} → {entry_count}")
        logger.info("knowledge.loader.reload_required", reasons=reasons)
    else:
        logger.info("knowledge.loader.first_run")

    logger.info("knowledge.loader.loading_started", entry_count=entry_count)

    # Generate embeddings
    texts = [f"{entry['question']} {entry['answer']}" for entry in data]
    try:
        embed_result = await embedder.embed_documents(texts)
    except Exception:
        logger.warning(
            "knowledge.loader.embedding_failed",
            hint=(
                "Check that the API key for your embedding provider is set. The knowledge "
                "base already loaded, if any, is kept, and the next start tries again."
            ),
            exc_info=True,
        )
        return

    logger.info("knowledge.loader.embedding_completed")

    # Build VectorEntry list
    entries = [
        VectorEntry(
            id=str(entry["id"]),
            text=entry["answer"],
            embedding=list(embed_result.embeddings[i]),
            metadata={"category": entry["category"], "question": entry["question"]},
        )
        for i, entry in enumerate(data)
    ]

    # The old entries go only now that the new ones are embedded: a failed embedding call
    # leaves the twin the knowledge base it had, not an empty one.
    await store.delete_all()
    await store.add(entries)

    # Upsert metadata fingerprint
    async with session_factory() as session:
        await session.merge(
            EmbeddingMetadata(
                id=1,
                embedding_model=embedding_model,
                embedding_dimensions=embedding_dimensions,
                content_hash=content_hash,
                entry_count=entry_count,
            )
        )
        await session.commit()

    logger.info("knowledge.loader.loading_completed", entry_count=entry_count)
