"""LIVE-1: the model gets the last MAX_HISTORY_MESSAGES messages the visitor and the twin
exchanged, each past turn as the visitor's message and the twin's reply.

Every turn searches (`SearchFirst`), and a turn with a search is four pydantic-ai messages.
While the cut counted those, 10 kept two past turns, and a name given in the first turn was
gone by the fourth. The model is scripted with pydantic-ai's FunctionModel and the turns go
through the service.
"""

import json
from collections.abc import AsyncIterator, Iterator
from unittest.mock import patch

import pytest
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart
from pydantic_ai.models.function import AgentInfo, DeltaToolCall, FunctionModel

from app.agent.agent import chatbot_agent
from app.chat.service import ChatService
from app.core.config import settings

CONVERSATION_ID = "conv-history"
NAME_TURN = "Hi, I'm Aris. What do you build?"


@pytest.fixture
def model_requests() -> Iterator[list[list[ModelMessage]]]:
    """A model that searches on every turn, then answers question N with "reply N"."""
    requests: list[list[ModelMessage]] = []

    async def search_then_answer(
        messages: list[ModelMessage], _info: AgentInfo
    ) -> AsyncIterator[str | dict[int, DeltaToolCall]]:
        requests.append(messages)
        last = messages[-1]
        if isinstance(last, ModelRequest) and any(
            isinstance(p, ToolReturnPart) for p in last.parts
        ):
            yield f"reply {len(requests) // 2}"
        else:
            yield {
                0: DeltaToolCall(
                    name="search_knowledge_tool",
                    json_args='{"query": "projects"}',
                    tool_call_id=f"call_{len(requests)}",
                )
            }

    with (
        chatbot_agent.override(model=FunctionModel(stream_function=search_then_answer)),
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


def _question(turn: int) -> str:
    return NAME_TURN if turn == 1 else f"question {turn}"


def _parts(messages: list[ModelMessage]) -> list[tuple[str, object]]:
    """Every part of the messages, as its kind and its content (None for a tool call)."""
    return [(type(p).__name__, getattr(p, "content", None)) for m in messages for p in m.parts]


@pytest.mark.parametrize("limit", [10, 9], ids=["default", "odd, cuts inside a turn"])
async def test_each_turn_gets_the_last_exchanged_messages_and_no_past_search(
    service: ChatService,
    model_requests: list[list[ModelMessage]],
    monkeypatch: pytest.MonkeyPatch,
    limit: int,
):
    monkeypatch.setattr(settings, "max_history_messages", limit)
    # Room for every turn, whatever a local .env sets the conversation cap to.
    monkeypatch.setattr(settings, "max_conversation_messages", 100)
    past_turns_kept = limit // 2

    for turn in range(1, past_turns_kept + 3):
        before = len(model_requests)
        events = [e async for e in service.stream_response(CONVERSATION_ID, _question(turn))]
        assert json.loads(events[-1]["data"]) == {"finish_reason": "stop"}
        search, answer = model_requests[before:]
        history = search[:-1]

        # The past turns, each as the question and the reply: the last `limit` messages,
        # cut back to a question where the cut falls inside a turn.
        kept = range(max(1, turn - past_turns_kept), turn)
        assert _parts(history) == [
            part
            for k in kept
            for part in (("UserPromptPart", _question(k)), ("TextPart", f"reply {k}"))
        ]
        assert len(history) == 2 * len(kept) <= limit
        # So the name from turn 1 is there until turn 1 falls out of that window.
        assert (NAME_TURN in json.dumps(_parts(history))) == (1 < turn <= past_turns_kept + 1)
        # This turn's search goes to the answer request, as the tool call and its result.
        assert _parts(answer[len(search) :]) == [
            ("ToolCallPart", None),
            ("ToolReturnPart", "[bg]: A"),
        ]
