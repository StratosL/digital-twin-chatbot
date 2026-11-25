"""BUG-4 over HTTP: the visitor disconnects while the reply streams.

httpx's ASGI transport reads the whole response before it returns, so this test drives the
app with its own ASGI `receive` and `send`: the client disconnects as soon as the first text
chunk arrives. sse-starlette then cancels the send in flight and closes the service stream.
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator
from typing import Any

from pydantic_ai.messages import ModelMessage
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from app.agent.agent import chatbot_agent
from app.main import app


async def _stream_and_disconnect(conversation_id: str) -> list[dict[str, Any]]:
    """POST a message to the stream route and drop the connection after the first text chunk.

    Returns the ASGI messages the app sent.
    """
    body = json.dumps({"content": "What do you build?"}).encode()
    scope = {
        "type": "http",
        "asgi": {"version": "3.0", "spec_version": "2.4"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": f"/api/conversations/{conversation_id}/messages/stream",
        "raw_path": f"/api/conversations/{conversation_id}/messages/stream".encode(),
        "query_string": b"",
        "root_path": "",
        "headers": [(b"content-type", b"application/json"), (b"host", b"test")],
        "client": ("127.0.0.1", 50000),
        "server": ("test", 80),
    }
    sent: list[dict[str, Any]] = []
    gone = asyncio.Event()
    request_read = False

    async def receive() -> dict[str, Any]:
        nonlocal request_read
        if not request_read:
            request_read = True
            return {"type": "http.request", "body": body, "more_body": False}
        await gone.wait()
        return {"type": "http.disconnect"}

    async def send(message: dict[str, Any]) -> None:
        sent.append(message)
        if b"event: text_delta" in message.get("body", b""):
            gone.set()
        # A real server writes to a socket here, so a cancellation can land in the send.
        await asyncio.sleep(0)

    await app(scope, receive, send)
    return sent


async def test_a_disconnect_mid_reply_closes_the_stream_cleanly(test_client, chat_memory, caplog):
    conversation_id = (await test_client.post("/api/conversations")).json()["id"]

    async def reply(
        _messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        yield "I build "
        await asyncio.sleep(10)
        yield "agentic systems."

    with (
        chatbot_agent.override(model=FunctionModel(stream_function=reply)),
        caplog.at_level(logging.WARNING),
    ):
        sent = await asyncio.wait_for(_stream_and_disconnect(conversation_id), timeout=5)

    bodies = b"".join(message.get("body", b"") for message in sent)
    assert b"event: text_delta" in bodies
    assert b"event: done" not in bodies
    # sse-starlette logs an error when closing the stream fails.
    assert [record for record in caplog.records if record.name.startswith("sse_starlette")] == []

    # The question counted toward the caps, the half reply is kept nowhere
    conversation = chat_memory.get_conversation(conversation_id)
    assert conversation.message_count == 1
    assert conversation.history == []
    # The agent run is a task of its own (pydantic-ai's `run_agent`). The disconnect ended it.
    assert [task for task in asyncio.all_tasks() if "run_agent" in repr(task.get_coro())] == []
