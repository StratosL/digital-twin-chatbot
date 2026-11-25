"""BUG-2: a model reply that has text and a tool call together.

The visitor gets the answer that follows the tool result. The text written before the tool
call is taken back, and the output guards run on the answer. The model is scripted with
pydantic-ai's FunctionModel and the turns go through the service.
"""

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from unittest.mock import patch

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
    UserPromptPart,
)
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from app.agent.agent import chatbot_agent
from app.chat.guards import CANARY_TOKEN
from app.chat.service import _GUARD_FALLBACK_RESPONSES, ChatService
from app.core.sensitive import EMPLOYER_TERMS

CONVERSATION_ID = "conv-tool-call"
QUESTION = "What do you build?"
ANSWER = ["I build ", "agentic systems."]
SHORT_NAME = min(EMPLOYER_TERMS, key=len)
# In a scripted reply, the point where the model calls the search tool.
SEARCH = None

Reply = list[str | None] | Exception


@contextmanager
def _model_replies(*replies: Reply) -> Iterator[list[list[ModelMessage]]]:
    """Script the model: one reply per request, as text chunks and SEARCH, or an error.

    Yields the list of requests the model got (the messages of each).
    """
    pending = list(replies)
    requests: list[list[ModelMessage]] = []

    async def reply(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        requests.append(messages)
        scripted = pending.pop(0)
        if isinstance(scripted, Exception):
            raise scripted
        for chunk in scripted:
            if chunk is SEARCH:
                yield {
                    0: DeltaToolCall(
                        name="search_knowledge_tool",
                        json_args='{"query": "projects"}',
                        tool_call_id=f"call_{len(requests)}",
                    )
                }
            else:
                yield chunk

    with (
        chatbot_agent.override(model=FunctionModel(stream_function=reply)),
        patch(
            "app.agent.tools.search_knowledge.search_knowledge",
            return_value=[{"question": "Q", "answer": "A", "category": "bg", "distance": 0.1}],
        ),
    ):
        yield requests


@pytest.fixture
def service(chat_memory, mock_http_client, test_embedder, mock_store) -> ChatService:
    chat_memory.create_conversation(CONVERSATION_ID)
    return ChatService(chat_memory, mock_http_client, test_embedder, mock_store)


async def _turn(service: ChatService) -> list[dict[str, str]]:
    return [event async for event in service.stream_response(CONVERSATION_ID, QUESTION)]


def _kinds(events: list[dict[str, str]]) -> list[str]:
    return [event["event"] for event in events]


def _contents(events: list[dict[str, str]], kind: str) -> list[str]:
    return [json.loads(event["data"])["content"] for event in events if event["event"] == kind]


def _visible(events: list[dict[str, str]]) -> str:
    """What the widget shows in the end: text_delta adds to the bubble, text_replace resets it."""
    text = ""
    for event in events:
        if event["event"] == "text_delta":
            text += json.loads(event["data"])["content"]
        elif event["event"] == "text_replace":
            text = json.loads(event["data"])["content"]
    return text


def _stored_history(service: ChatService) -> list[ModelMessage]:
    """The history the conversation's next turn starts from."""
    return service.memory.get_conversation(CONVERSATION_ID).history


def _stored_reply(service: ChatService) -> str:
    """The twin's reply as the next turn sees it: the text of the last model reply."""
    last = [m for m in _stored_history(service) if isinstance(m, ModelResponse)][-1]
    return "".join(part.content for part in last.parts if isinstance(part, TextPart))


def _stored_model_text(service: ChatService) -> str:
    """All the text the stored history holds as written by the model."""
    return " ".join(
        part.content
        for message in _stored_history(service)
        if isinstance(message, ModelResponse)
        for part in message.parts
        if isinstance(part, TextPart)
    )


async def test_answer_after_the_tool_result_reaches_the_visitor(service: ChatService):
    with _model_replies(["Let me think ", "about what I've built.", SEARCH], ANSWER) as requests:
        events = await _turn(service)

    assert _kinds(events) == [
        "text_delta",
        "text_delta",
        "text_replace",
        "tool_start",
        "tool_result",
        "text_delta",
        "text_delta",
        "sources",
        "done",
    ]
    assert _contents(events, "text_replace") == [""]
    assert _visible(events) == "I build agentic systems."
    assert json.loads(events[-1]["data"]) == {"finish_reason": "stop"}
    # The model was asked again with the tool result, and its answer is the stored reply.
    assert len(requests) == 2
    assert _stored_reply(service) == "I build agentic systems."


async def test_text_before_a_tool_call_is_not_stored_in_the_history(service: ChatService):
    with _model_replies(["Let me think ", "about what I've built.", SEARCH], ANSWER):
        await _turn(service)

    assert _stored_model_text(service) == "I build agentic systems."
    history = _stored_history(service)
    assert [(type(message), [type(part) for part in message.parts]) for message in history] == [
        (ModelRequest, [UserPromptPart]),
        (ModelResponse, [ToolCallPart]),
        (ModelRequest, [ToolReturnPart]),
        (ModelResponse, [TextPart]),
    ]


async def test_tool_call_with_no_text_before_it_takes_nothing_back(service: ChatService):
    with _model_replies([SEARCH], ANSWER):
        events = await _turn(service)

    assert _kinds(events) == [
        "tool_start",
        "tool_result",
        "text_delta",
        "text_delta",
        "sources",
        "done",
    ]
    assert _visible(events) == "I build agentic systems."


async def test_guards_run_on_the_answer_that_follows_the_tool_result(service: ChatService):
    with _model_replies(["One moment.", SEARCH], ["The token is ", CANARY_TOKEN, "."]):
        events = await _turn(service)

    fallback = _visible(events)
    assert fallback in _GUARD_FALLBACK_RESPONSES
    assert CANARY_TOKEN not in "".join(_contents(events, "text_delta"))
    assert _stored_reply(service) == fallback
    assert _stored_model_text(service) == fallback
    assert events[-1]["event"] == "done"


async def test_answer_after_the_tool_result_holds_back_a_term_until_it_is_settled(
    service: ChatService,
):
    """The hold-back for a deny-listed term at the end of a chunk works on the answer too."""
    chunks = ["The ", SHORT_NAME, "ializer runs first."]
    with _model_replies(["One moment.", SEARCH], chunks):
        events = await _turn(service)

    assert _contents(events, "text_replace") == [""]
    assert _visible(events) == "".join(chunks)
    assert _stored_reply(service) == "".join(chunks)


async def test_answer_after_the_tool_result_is_blocked_when_it_ends_on_a_term(service: ChatService):
    with _model_replies(["One moment.", SEARCH], ["These days I work at ", SHORT_NAME]):
        events = await _turn(service)

    fallback = _visible(events)
    assert fallback in _GUARD_FALLBACK_RESPONSES
    assert SHORT_NAME.lower() not in "".join(_contents(events, "text_delta")).lower()
    assert _stored_reply(service) == fallback
    assert _stored_model_text(service) == fallback


@pytest.mark.parametrize(
    ("text_before_the_tool_call", "blocked_text"),
    [
        (["Let me ", "search my notes."], "Let me search"),
        (["At ", SHORT_NAME, " we use this."], SHORT_NAME),
    ],
    ids=["search_announce", "deny_listed_term"],
)
async def test_blocked_text_before_a_tool_call_does_not_cost_the_answer(
    service: ChatService,
    text_before_the_tool_call: list[str],
    blocked_text: str,
):
    """A guard that fires on text before the tool call is taken back with that text."""
    with _model_replies([*text_before_the_tool_call, SEARCH], ANSWER):
        events = await _turn(service)

    replaced = _contents(events, "text_replace")
    assert len(replaced) == 2
    assert replaced[0] in _GUARD_FALLBACK_RESPONSES
    assert replaced[1] == ""
    assert _visible(events) == "I build agentic systems."
    assert blocked_text.lower() not in "".join(_contents(events, "text_delta")).lower()
    assert _stored_reply(service) == "I build agentic systems."
    assert _stored_model_text(service) == "I build agentic systems."


async def test_error_after_the_tool_call_still_ends_with_error_and_done(service: ChatService):
    failure = ModelHTTPError(status_code=529, model_name="test", body=None)
    with _model_replies(["One moment.", SEARCH], failure):
        events = await _turn(service)

    assert _kinds(events) == [
        "text_delta",
        "text_replace",
        "tool_start",
        "tool_result",
        "error",
        "done",
    ]
    assert _visible(events) == ""
    assert json.loads(events[-1]["data"]) == {"finish_reason": "error"}
    # Only the visitor's message counted, and no reply kept for the next turn
    conversation = service.memory.get_conversation(CONVERSATION_ID)
    assert conversation.message_count == 1
    assert conversation.history == []
