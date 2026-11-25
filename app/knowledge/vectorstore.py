"""VectorStore protocol and data types for provider-agnostic vector storage."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Protocol, runtime_checkable


@dataclass(frozen=True, slots=True)
class VectorEntry:
    """A single entry to store in the vector database."""

    id: str
    text: str
    embedding: list[float]
    metadata: dict[str, str | int | float | bool] = field(default_factory=dict)  # pyright: ignore[reportUnknownVariableType]


@dataclass(frozen=True, slots=True)
class SearchResult:
    """A single result from a vector similarity search."""

    entry: VectorEntry
    score: float


@runtime_checkable
class VectorStore(Protocol):
    """Protocol for vector storage backends (sqlite-vec, pgvector, etc.)."""

    async def init_schema(self) -> None: ...

    async def add(self, entries: list[VectorEntry]) -> None: ...

    async def search(self, embedding: list[float], *, top_k: int = 3) -> list[SearchResult]: ...

    async def delete(self, ids: list[str]) -> None: ...

    async def delete_all(self) -> None: ...

    async def count(self) -> int: ...
