"""COST-1: prompt caching reaches the wire, on a prefix every request repeats byte for byte.

The real pydantic-ai adapters and SDKs run through ChatService against a mock transport
that records each request body and answers with a canned stream. Nothing leaves the
process. The default route (OpenRouter) is checked in full. The direct Anthropic and OpenAI
routes check that the same setting does the right thing there.
"""

import json
from collections.abc import Callable, Iterator
from typing import Any
from unittest.mock import MagicMock, patch

import httpx2
import pytest
from anthropic import AsyncAnthropic
from openai import AsyncOpenAI
from pydantic_ai import models
from pydantic_ai.models.anthropic import AnthropicModel
from pydantic_ai.models.openai import OpenAIChatModel
from pydantic_ai.models.openrouter import OpenRouterModel
from pydantic_ai.providers.anthropic import AnthropicProvider
from pydantic_ai.providers.openai import OpenAIProvider
from pydantic_ai.providers.openrouter import OpenRouterProvider

from app.agent.agent import chatbot_agent
from app.agent.prompts import SYSTEM_PROMPT
from app.chat.service import ChatService

CONVERSATIONS = ("conv-cache-a", "conv-cache-b")
CACHE_5M = {"type": "ephemeral", "ttl": "5m"}
# The usage of every canned OpenRouter reply. prompt_tokens counts the cached tokens too.
USAGE = {
    "prompt_tokens": 4420,
    "completion_tokens": 40,
    "total_tokens": 4460,
    "prompt_tokens_details": {"cached_tokens": 4000, "cache_write_tokens": 300},
}
TOOL_CALL = {
    "index": 0,
    "id": "call_1",
    "type": "function",
    "function": {"name": "search_knowledge_tool", "arguments": '{"query": "projects"}'},
}

Handler = Callable[[httpx2.Request], httpx2.Response]


def _client_kwargs(handler: Handler) -> dict[str, Any]:
    return {
        "http_client": httpx2.AsyncClient(transport=httpx2.MockTransport(handler)),
        "max_retries": 0,
    }


def _event_stream(body: bytes) -> httpx2.Response:
    return httpx2.Response(200, headers={"content-type": "text/event-stream"}, content=body)


def _chat_completion_stream(delta: dict[str, Any], finish_reason: str) -> bytes:
    """A Chat Completions stream: one delta, then the finish with the usage."""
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
    """The real OpenRouter adapter on a mock transport. Every turn searches, then answers."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content)
        bodies.append(body)
        if body["messages"][-1]["role"] == "tool":
            reply = _chat_completion_stream({"content": "I build agents."}, "stop")
        else:
            reply = _chat_completion_stream({"tool_calls": [TOOL_CALL]}, "tool_calls")
        return _event_stream(reply)

    client = AsyncOpenAI(
        api_key="sk-or-not-a-real-key",
        base_url="https://openrouter.ai/api/v1",
        **_client_kwargs(handler),
    )
    model = OpenRouterModel(
        "anthropic/claude-haiku-5.5", provider=OpenRouterProvider(openai_client=client)
    )
    # The only model in these tests talks to the mock transport.
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)
    with (
        chatbot_agent.override(model=model),
        patch("app.agent.tools.search_knowledge.search_knowledge", return_value=[]),
    ):
        yield bodies


@pytest.fixture
def service(chat_memory, mock_http_client, test_embedder, mock_store) -> ChatService:
    for conversation_id in CONVERSATIONS:
        chat_memory.create_conversation(conversation_id)
    return ChatService(chat_memory, mock_http_client, test_embedder, mock_store)


async def _turn(service: ChatService, conversation_id: str, text: str) -> None:
    events = [event async for event in service.stream_response(conversation_id, text)]
    assert json.loads(events[-1]["data"]) == {"finish_reason": "stop"}


def _without_cache_control(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _without_cache_control(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_without_cache_control(v) for v in value]
    return value


def _as_blocks(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """The messages without breakpoints, string content written as its one text block.

    A message goes out as a list of blocks while it carries the breakpoint, and as a plain
    string once it no longer does. Claude reads a string as one text block, so the two are
    the same prompt.
    """
    return [
        dict(m, content=[{"type": "text", "text": m["content"]}])
        if isinstance(m.get("content"), str)
        else m
        for m in _without_cache_control(messages)
    ]


def _cache_controls(value: Any) -> list[Any]:
    """Every cache_control in a request body, in order."""
    found: list[Any] = []
    if isinstance(value, dict):
        for k, v in value.items():
            found.extend([v] if k == "cache_control" else _cache_controls(v))
    elif isinstance(value, list):
        for v in value:
            found.extend(_cache_controls(v))
    return found


async def test_request_marks_the_tools_the_prompt_and_the_conversation_for_caching(
    service: ChatService, sent: list[dict[str, Any]]
):
    await _turn(service, CONVERSATIONS[0], "What do you build?")

    assert len(sent) == 2, "the search, then the answer"
    for body in sent:
        # The prompt goes out once, as the system message, with a breakpoint on it.
        assert body["messages"][0] == {
            "role": "system",
            "content": [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": CACHE_5M}],
        }
        # A breakpoint on the last (the only) tool definition.
        assert body["tools"][-1]["cache_control"] == CACHE_5M
        # And one on the latest message, so the next request reads the conversation so far.
        last = body["messages"][-1]["content"]
        assert isinstance(last, list)
        assert last[-1]["cache_control"] == CACHE_5M
        # Three in all: Anthropic takes at most four.
        assert _cache_controls(body) == [CACHE_5M] * 3


async def test_the_cached_prefix_is_the_same_bytes_on_every_request(
    service: ChatService, sent: list[dict[str, Any]]
):
    """Two turns of one conversation and a turn of another: a change anywhere in the prefix
    (a date, the visitor's name, a reordered tool schema) would make every request a miss."""
    await _turn(service, CONVERSATIONS[0], "What do you build?")
    await _turn(service, CONVERSATIONS[0], "I'm Aris. Tell me more.")
    await _turn(service, CONVERSATIONS[1], "Which project are you proudest of?")

    assert len(sent) == 6, "two requests a turn: the search, then the answer"
    prefixes = {
        json.dumps([body["model"], body["reasoning"], body["tools"]])
        + json.dumps(body["messages"][0])
        for body in sent
    }
    assert len(prefixes) == 1
    # The forced search (SearchFirst) makes tool_choice differ between a turn's two requests.
    # That only splits the cached conversation into two chains (the forced requests read each
    # other's, see the next test). The tools and the prompt above stay one prefix.
    assert len({json.dumps(body["tool_choice"]) for body in sent[0::2]}) == 1
    assert {json.dumps(body["tool_choice"]) for body in sent[1::2]} == {'"auto"'}
    # The prompt still goes out once per request (BUG-1), as the system message only.
    first_line = SYSTEM_PROMPT.splitlines()[0]
    for body in sent:
        assert json.dumps(body["messages"][1:]).count(first_line) == 0


async def test_each_request_starts_with_the_messages_of_the_one_it_reads_from(
    service: ChatService, sent: list[dict[str, Any]]
):
    """So a request reads the conversation from the cache: within a turn (the answer after
    the search), and from one turn's search to the next one's, until the history is cut.

    A past turn goes to the model as the question and the answer, without its search
    (LIVE-1). So the next turn's answer request no longer starts with this turn's, which
    ended on the search: it reads the tools and the prompt, and writes the conversation.
    """
    await _turn(service, CONVERSATIONS[0], "What do you build?")
    await _turn(service, CONVERSATIONS[0], "Tell me more.")

    search_1, answer_1, search_2, answer_2 = [_as_blocks(body["messages"]) for body in sent]
    assert [len(m) for m in (search_1, answer_1, search_2, answer_2)] == [2, 4, 4, 6]
    assert answer_1[:2] == search_1
    assert answer_2[:4] == search_2
    assert search_2[:2] == search_1
    assert search_2[2] == {
        "role": "assistant",
        "content": [{"type": "text", "text": "I build agents."}],
    }


async def test_caching_off_sends_no_cache_control(service: ChatService, sent: list[dict[str, Any]]):
    """LLM_PROMPT_CACHE=false gives a request without any breakpoint."""
    off = dict(chatbot_agent.model_settings or {}, cache=False)

    with chatbot_agent.override(model_settings=off):  # type: ignore[arg-type]
        await _turn(service, CONVERSATIONS[0], "What do you build?")

    assert sent
    assert all("cache_control" not in json.dumps(body) for body in sent)


async def test_usage_is_logged_with_the_cache_counts(
    service: ChatService, sent: list[dict[str, Any]], monkeypatch: pytest.MonkeyPatch
):
    """One line per run, the field to watch in production being cache_read_tokens."""
    logger = MagicMock()
    monkeypatch.setattr("app.chat.service.logger", logger)

    await _turn(service, CONVERSATIONS[0], "What do you build?")

    usage_lines = [c for c in logger.info.call_args_list if c.args == ("chat.service.model_usage",)]
    assert len(usage_lines) == 1
    # Two requests. input_tokens counts the cache reads and writes too.
    assert usage_lines[0].kwargs == {
        "conversation_id": CONVERSATIONS[0],
        "input_tokens": 2 * 4420,
        "output_tokens": 2 * 40,
        "cache_read_tokens": 2 * 4000,
        "cache_write_tokens": 2 * 300,
    }


def _anthropic_text_reply() -> bytes:
    """A Messages API stream with one text block."""
    message = {
        "id": "msg_1",
        "type": "message",
        "role": "assistant",
        "model": "claude-haiku-5-5",
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 120, "output_tokens": 1},
    }
    events = [
        {"type": "message_start", "message": message},
        {"type": "content_block_start", "index": 0, "content_block": {"type": "text", "text": ""}},
        {"type": "content_block_delta", "index": 0, "delta": {"type": "text_delta", "text": "Hi."}},
        {"type": "content_block_stop", "index": 0},
        {
            "type": "message_delta",
            "delta": {"stop_reason": "end_turn", "stop_sequence": None},
            "usage": {"output_tokens": 40},
        },
        {"type": "message_stop"},
    ]
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


async def test_the_same_setting_caches_on_the_direct_anthropic_route(
    service: ChatService, monkeypatch: pytest.MonkeyPatch
):
    """With LLM_MODEL=anthropic:..., the tools and the prompt get a breakpoint each, and the
    conversation gets the API's automatic one."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return _event_stream(_anthropic_text_reply())

    client = AsyncAnthropic(api_key="sk-ant-not-a-real-key", **_client_kwargs(handler))
    model = AnthropicModel("claude-haiku-5-5", provider=AnthropicProvider(anthropic_client=client))
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)

    with chatbot_agent.override(model=model):
        await _turn(service, CONVERSATIONS[0], "What do you build?")

    assert len(bodies) == 1
    body = bodies[0]
    assert body["system"] == [{"type": "text", "text": SYSTEM_PROMPT, "cache_control": CACHE_5M}]
    assert body["tools"][-1]["cache_control"] == CACHE_5M
    assert body["cache_control"] == CACHE_5M


async def test_openai_chat_requests_carry_no_cache_control(
    service: ChatService, monkeypatch: pytest.MonkeyPatch
):
    """With LLM_MODEL=openai-chat:..., the setting changes nothing on the wire (OpenAI
    caches long prompts on its own)."""
    bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        bodies.append(json.loads(request.content))
        return _event_stream(_chat_completion_stream({"content": "Hi."}, "stop"))

    client = AsyncOpenAI(api_key="sk-not-a-real-key", **_client_kwargs(handler))
    model = OpenAIChatModel("gpt-5.4-mini", provider=OpenAIProvider(openai_client=client))
    monkeypatch.setattr(models, "ALLOW_MODEL_REQUESTS", True)

    with chatbot_agent.override(model=model):
        await _turn(service, CONVERSATIONS[0], "What do you build?")

    assert len(bodies) == 1
    assert "cache_control" not in json.dumps(bodies[0])
    assert [key for key in bodies[0] if "cache" in key or key.startswith("anthropic")] == []
