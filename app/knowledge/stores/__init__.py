"""Vector store factory — selects backend from config."""

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.knowledge.vectorstore import VectorStore


def create_vector_store(
    backend: str,
    session_factory: async_sessionmaker[AsyncSession],
    embedding_dimensions: int,
) -> VectorStore:
    """Create a VectorStore instance based on the backend name."""
    match backend:
        case "sqlite-vec":
            from app.knowledge.stores.sqlite_vec_store import SqliteVecStore

            return SqliteVecStore(session_factory)
        case "pgvector":
            from app.knowledge.stores.pgvector_store import PgvectorStore

            return PgvectorStore(session_factory, embedding_dimensions)
        case _:
            msg = f"Unknown vector store backend: {backend!r}. Use 'sqlite-vec' or 'pgvector'."
            raise ValueError(msg)
