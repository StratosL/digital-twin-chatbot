"""Agent tool wrapper for knowledge base search."""

import json

from pydantic_ai import RunContext

from app.agent.deps import ChatbotDeps
from app.core.config import settings
from app.knowledge.retriever import search_knowledge


async def search_knowledge_tool(ctx: RunContext[ChatbotDeps], query: str) -> str:
    """Search my personal knowledge base. Use this to recall facts about my own background, experience, skills, projects, blog, or interests."""
    await ctx.deps.tool_events.put(
        {
            "event": "tool_start",
            "data": json.dumps({"tool": "search_knowledge", "query": query}),
        }
    )

    results = await search_knowledge(
        query,
        embedder=ctx.deps.embedder,
        store=ctx.deps.store,
        top_k=settings.search_top_k,
    )
    # For the reply's source list: the question only, never the answer (that bypasses the
    # output guard). What the model gets below is unchanged.
    ctx.deps.sources.extend(r["question"] for r in results if r["question"])

    await ctx.deps.tool_events.put(
        {
            "event": "tool_result",
            "data": json.dumps({"tool": "search_knowledge", "results_count": len(results)}),
        }
    )

    if not results:
        return "No relevant information found. Respond naturally as John. Do not mention the search, the tool, or any knowledge base. If you cannot answer, say you don't have specifics on that and suggest they reach out via example.com or LinkedIn."

    return "\n\n".join(f"[{r['category']}]: {r['answer']}" for r in results)
