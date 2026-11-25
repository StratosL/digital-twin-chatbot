"""BUG-4: the visitor leaves mid-reply (closes the tab, or the network drops).

sse-starlette then closes the service stream (`aclose()`, when a send fails) or cancels the
task that reads it (while it waits for the model). Either way nobody reads another event, and a
generator that yields while it is being closed raises "async generator ignored GeneratorExit".
So the stream stops at once, without the `done` event, and stores no reply. The model is
scripted with pydantic-ai's FunctionModel and the turns go through the service.
"""

import asyncio
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager

import pytest
from pydantic_ai.exceptions import ModelHTTPError
from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from app.agent.agent import chatbot_agent
from app.chat.service import ChatService

CONVERSATION_ID = "conv-disconnect"
QUESTION = "What do you build?"


@contextmanager
def _model(
    *, fail: Exception | None = None, wait: asyncio.Event | None = None
) -> Iterator[list[int]]:
    """A model that writes "I build ", then raises `fail` or waits for `wait`, then ends.

    Yields a list that grows by one for every request the model gets.
    """
    requests: list[int] = []

    async def reply(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        requests.append(1)
        yield "I build "
        if fail is not None:
            raise fail
        if wait is not None:
            await wait.wait()
        yield "agentic systems."

    with chatbot_agent.override(model=FunctionModel(stream_function=reply)):
        yield requests


@pytest.fixture
def service(chat_memory, mock_http_client, test_embedder, mock_store) -> ChatService:
    chat_memory.create_conversation(CONVERSATION_ID)
    return ChatService(chat_memory, mock_http_client, test_embedder, mock_store)


async def test_closing_the_stream_mid_reply_stops_it_cleanly(service: ChatService):
    with _model() as requests:
        stream = service.stream_response(CONVERSATION_ID, QUESTION)
        first = await anext(stream)
        await stream.aclose()

        assert first["event"] == "text_delta"
        assert await anext(stream, None) is None
        assert len(requests) == 1


async def test_closing_the_stream_while_an_error_goes_out_stops_it_cleanly(service: ChatService):
    failure = ModelHTTPError(status_code=529, model_name="test", body=None)
    with _model(fail=failure):
        stream = service.stream_response(CONVERSATION_ID, QUESTION)
        kinds = [(await anext(stream))["event"], (await anext(stream))["event"]]
        await stream.aclose()

    assert kinds == ["text_delta", "error"]


async def test_cancelling_the_stream_while_it_waits_for_the_model_yields_nothing_more(
    service: ChatService,
):
    events: list[dict[str, str]] = []
    first_event = asyncio.Event()

    async def read() -> None:
        async for event in service.stream_response(CONVERSATION_ID, QUESTION):
            events.append(event)
            first_event.set()

    with _model(wait=asyncio.Event()) as requests:
        reader = asyncio.create_task(read())
        await first_event.wait()
        reader.cancel()
        with pytest.raises(asyncio.CancelledError):
            await reader

    assert [event["event"] for event in events] == ["text_delta"]
    assert len(requests) == 1


async def test_a_reply_cut_off_by_a_disconnect_is_not_stored(service: ChatService):
    """The question counts toward the caps, the half reply goes nowhere."""
    conversation = service.memory.get_conversation(CONVERSATION_ID)
    with _model():
        stream = service.stream_response(CONVERSATION_ID, QUESTION)
        await anext(stream)
        await stream.aclose()

    assert conversation.message_count == 1
    assert conversation.history == []

    # The next message is answered as usual, and the unanswered turn is not in its history.
    with _model() as requests:
        events = [event async for event in service.stream_response(CONVERSATION_ID, QUESTION)]

    assert events[-1] == {"event": "done", "data": json.dumps({"finish_reason": "stop"})}
    assert conversation.message_count == 3
    assert len(requests) == 1
