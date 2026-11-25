"""Store nothing (D-3): no chat text and no visitor IP is written anywhere the app keeps data."""

import json
import logging
from collections.abc import AsyncIterator

from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from app.agent.agent import chatbot_agent
from app.core.config import settings
from app.core.database import Base

VISITOR_IP = "203.0.113.7"
USER_AGENT = "Zorblax-Browser/9.9"
MESSAGE = "My name is Zorblax and my favourite fruit is the plum."
QUERY = "Zorblax plum projects"
REPLY = "Plumtastic question, Zorblax. I build agentic systems."


def test_the_database_has_no_table_for_chats():
    """The database holds the knowledge base and its embedding fingerprint, nothing else."""
    assert set(Base.metadata.tables) == {"knowledge_entries", "embedding_metadata"}


async def test_a_whole_chat_leaves_no_ip_user_agent_or_text_in_the_logs(
    test_client, monkeypatch, caplog
):
    """A chat with a search, run through the API: the logs at INFO, the production level, hold
    none of the visitor's IP, user agent, message, the search query or the reply."""
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", True)
    headers = {"CF-Connecting-IP": VISITOR_IP, "User-Agent": USER_AGENT}

    async def reply(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        searched = any(
            isinstance(part, ToolReturnPart)
            for message in messages
            if isinstance(message, ModelRequest)
            for part in message.parts
        )
        if searched:
            yield REPLY
        else:
            yield {
                0: DeltaToolCall(
                    name="search_knowledge_tool",
                    json_args=json.dumps({"query": QUERY}),
                    tool_call_id="call_1",
                )
            }

    with (
        chatbot_agent.override(model=FunctionModel(stream_function=reply)),
        caplog.at_level(logging.INFO),
    ):
        created = await test_client.post("/api/conversations", headers=headers)
        response = await test_client.post(
            f"/api/conversations/{created.json()['id']}/messages/stream",
            json={"content": MESSAGE},
            headers=headers,
        )

    # The chat really ran, the search included (the real retriever, with the test embedder)
    assert response.status_code == 200
    assert REPLY in response.text
    assert "knowledge.retriever.search_completed" in caplog.text
    assert "request.http_completed" in caplog.text

    logged = caplog.text.lower()
    for kept_out in (VISITOR_IP, USER_AGENT, "zorblax", "plum"):
        assert kept_out.lower() not in logged, f"{kept_out!r} is in the log"


def test_a_rate_limit_hit_does_not_log_the_ip(caplog):
    """slowapi's own warning names its rate-limit key, the visitor IP. Only its errors pass."""
    with caplog.at_level(logging.INFO):
        logging.getLogger("slowapi").warning(
            "ratelimit %s (%s) exceeded at endpoint: %s", "6/minute", VISITOR_IP, "/api/x"
        )
    assert VISITOR_IP not in caplog.text
