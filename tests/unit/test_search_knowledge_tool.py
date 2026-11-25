import json
from unittest.mock import AsyncMock, patch

import pytest

from app.agent.tools.search_knowledge import search_knowledge_tool
from app.core.config import settings


@pytest.fixture
def mock_run_context(chatbot_deps):
    """Create a mock RunContext with ChatbotDeps."""
    ctx = AsyncMock()
    ctx.deps = chatbot_deps
    return ctx


async def test_search_knowledge_tool_returns_formatted_results(mock_run_context):
    mock_results = [
        {
            "question": "Who is Alex?",
            "answer": "A developer.",
            "category": "background",
            "distance": 0.1,
        },
    ]
    with patch("app.agent.tools.search_knowledge.search_knowledge", return_value=mock_results):
        result = await search_knowledge_tool(mock_run_context, "who is alex")
    assert "[background]: A developer." in result


async def test_search_knowledge_tool_multiple_results(mock_run_context):
    mock_results = [
        {"question": "Q1", "answer": "A1", "category": "bg", "distance": 0.1},
        {"question": "Q2", "answer": "A2", "category": "skills", "distance": 0.2},
    ]
    with patch("app.agent.tools.search_knowledge.search_knowledge", return_value=mock_results):
        result = await search_knowledge_tool(mock_run_context, "test query")
    assert "[bg]: A1" in result
    assert "[skills]: A2" in result


async def test_search_knowledge_tool_no_results(mock_run_context):
    with patch("app.agent.tools.search_knowledge.search_knowledge", return_value=[]):
        result = await search_knowledge_tool(mock_run_context, "unknown topic")
    assert "No relevant information found" in result


async def test_search_knowledge_tool_asks_for_search_top_k_entries(
    mock_run_context, monkeypatch: pytest.MonkeyPatch
):
    """The number of entries comes from SEARCH_TOP_K, not from the retriever's default."""
    monkeypatch.setattr(settings, "search_top_k", 5)
    with patch("app.agent.tools.search_knowledge.search_knowledge", return_value=[]) as retriever:
        await search_knowledge_tool(mock_run_context, "test query")

    assert retriever.call_args.kwargs["top_k"] == 5


async def test_search_knowledge_tool_emits_events(mock_run_context):
    with patch("app.agent.tools.search_knowledge.search_knowledge", return_value=[]):
        await search_knowledge_tool(mock_run_context, "test query")

    events = []
    while not mock_run_context.deps.tool_events.empty():
        events.append(mock_run_context.deps.tool_events.get_nowait())

    assert len(events) == 2
    assert events[0]["event"] == "tool_start"
    assert events[1]["event"] == "tool_result"

    start_data = json.loads(events[0]["data"])
    assert start_data["tool"] == "search_knowledge"
    assert start_data["query"] == "test query"

    result_data = json.loads(events[1]["data"])
    assert result_data["tool"] == "search_knowledge"
    assert result_data["results_count"] == 0


async def test_search_knowledge_tool_records_the_questions_for_the_sources(mock_run_context):
    """SHOW-2: each result's question is kept for the reply's source list, in order."""
    mock_results = [
        {"question": "Q1", "answer": "A1", "category": "bg", "distance": 0.1},
        {"question": "", "answer": "A2", "category": "bg", "distance": 0.2},
        {"question": "Q3", "answer": "A3", "category": "skills", "distance": 0.3},
    ]
    with patch("app.agent.tools.search_knowledge.search_knowledge", return_value=mock_results):
        result = await search_knowledge_tool(mock_run_context, "test query")

    assert mock_run_context.deps.sources == ["Q1", "Q3"]
    # The model's text is unchanged: answers with their category, no question.
    assert result == "[bg]: A1\n\n[bg]: A2\n\n[skills]: A3"
