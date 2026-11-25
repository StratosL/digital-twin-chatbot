"""LIVE-1: the model searches the knowledge base before it answers, on every turn.

The real pydantic-ai OpenRouter adapter and OpenAI SDK run through ChatService against a
mock transport that records each request body. Nothing leaves the process.
"""

import json
from collections.abc import Iterator
from typing import Any
from unittest.mock import patch

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic_ai import models
from pydantic_ai.messages import (
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.openrouter import OpenRouterProvider

from app.agent.agent import SEARCH_TOOL, chatbot_agent, searched_this_turn
from app.chat.service import ChatService

CONVERSATION = "conv-search-first"
# With one tool, the forced choice of that tool goes out as "required" (any tool, and there is one).
FORCED = "required"
USAGE = {"prompt_tokens": 100, "completion_tokens": 10, "total_tokens": 110}


def _stream(delta: dict[str, Any], finish_reason: str) -> bytes:
    chunk = {
        "id": "gen-1",
        "object": "chat.completion.chunk",
        "created": 0,
        "model": "anthropic/claude-haiku-5.5",
        "choices": [{"index": 0, "delta": {"role": "assistant", **delta}, "finish_reason": None}],
    }
    done = dict(
        chunk, choices=[{"index": 0, "delta": {}, "finish_reason": finish_reason}], usage=USAGE
    )
    return f"data: {json.dumps(chunk)}\n\ndata: {json.dumps(done)}\n\ndata: [DONE]\n\n".encode()


@pytest.fixture
def sent(monkeypatch: pytest.MonkeyPatch) -> Iterator[list[dict[str, Any]]]:
    """A model that searches when told to, and otherwise answers straight away."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body.get("tool_choice") == FORCED:
            call = {
                "index": 0,
                "id": f"call_{len(bodies)}",
                "type": "function",
                "function": {"name": SEARCH_TOOL, "arguments": '{"query": "projects"}'},
            }
            reply = _stream({"tool_calls": [call]}, "tool_calls")
        else:
            reply = _stream({"content": "I build agents."}, "stop")
        return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=reply)

    client = AsyncOpenAI(
        api_key="sk-or-not-a-real-key",
        base_url="https://openrouter.ai/api/v1",
        http_client=httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        max_retries=0,
    )
    model = OpenRouterModel(
        "anthropic/claude-haiku-5.5", provider=OpenRouterProvider(openai_client=client)
    )
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
    with (
        chatbot_agent.override(model=model),
        patch("app.agent.tools.search_knowledge.search_knowledge", return_value=[]),
    ):
        yield bodies


@pytest.fixture
def service(chat_memory, mock_http_client, test_embedder, mock_store) -> ChatService:
    chat_memory.create_conversation(CONVERSATION)
    return ChatService(chat_memory, mock_http_client, test_embedder, mock_store)


async def _turn(service: ChatService, text: str) -> list[dict[str, str]]:
    events = [event async for event in service.stream_response(CONVERSATION, text)]
    assert json.loads(events[-1]["data"]) == {"finish_reason": "stop"}
    return events


async def test_every_turn_searches_before_it_answers(
    service: ChatService, sent: list[dict[str, Any]]
):
    """Follow-ups too: the earlier turn's search in the history does not count."""
    first = await _turn(service, "What do you build?")
    second = await _turn(service, "And what's the stack behind it?")

    assert [body["tool_choice"] for body in sent] == [FORCED, "auto", FORCED, "auto"]
    for events in (first, second):
        assert [e["event"] for e in events][:2] == ["tool_start", "tool_result"]


async def test_no_forced_search_while_thinking_is_on(
    service: ChatService, sent: list[dict[str, Any]]
):
    """Claude cannot be forced to call a tool while it thinks, and the request would fail."""
    thinking = dict(chatbot_agent.model_settings or {}, thinking=True)

    with chatbot_agent.override(model_settings=thinking):  # type: ignore[arg-type]
        await _turn(service, "What do you build?")

    assert [body["tool_choice"] for body in sent] == ["auto"]


def _user(text: str) -> ModelRequest:
    return ModelRequest(parts=[UserPromptPart(content=text)])


def _searched(call_id: str) -> list[ModelRequest | ModelResponse]:
    return [
        ModelResponse(parts=[ToolCallPart(SEARCH_TOOL, {"query": "q"}, tool_call_id=call_id)]),
        ModelRequest(parts=[ToolReturnPart(SEARCH_TOOL, "results", tool_call_id=call_id)]),
    ]


@pytest.mark.parametrize(
    ("messages", "expected"),
    [
        ([], False),
        ([_user("hi")], False),
        ([_user("hi"), *_searched("a")], True),
        # A search from an earlier turn, then a new visitor message.
        (
            [_user("hi"), *_searched("a"), ModelResponse(parts=[TextPart("hey")]), _user("more")],
            False,
        ),
        (
            [
                _user("hi"),
                *_searched("a"),
                ModelResponse(parts=[TextPart("hey")]),
                _user("more"),
                *_searched("b"),
            ],
            True,
        ),
    ],
    ids=["empty", "new-turn", "searched", "earlier-turn-only", "searched-again"],
)
def test_searched_this_turn(messages: list[ModelRequest | ModelResponse], expected: bool):
    assert searched_this_turn(messages) is expected
