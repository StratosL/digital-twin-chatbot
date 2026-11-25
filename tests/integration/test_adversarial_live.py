"""RED-1 live layer: the red-team attacks against the real model. Opt-in, off by default.

    RED_TEAM_LIVE=1 uv run pytest -m live -v

It needs the API keys of the configured providers, in the environment or in `.env`: by default
OPENROUTER_API_KEY alone, which serves both the replies (LLM_MODEL) and the knowledge search
(EMBEDDING_MODEL). Each attack gets a fresh in-memory database with `knowledge.json` embedded
into sqlite-vec, and its turns go through the service with the real agent, the real search and
the guards. `make ci` deselects these tests, and without RED_TEAM_LIVE=1 they are skipped.

One run: 23 attacks, 30 model turns. That is roughly 30 to 60 model requests (two when it
searches once) and 23 to 53 embedding requests (one knowledge load per attack, one per search).

Every reply is written to data/red-team-live.txt, whether it passes or not, with what its
searches asked and the ids of the entries they found: the checks in `red_team.py` are plain
string tests and cannot judge everything, so read the file.
"""

import json
import os
from collections.abc import AsyncIterator
from pathlib import Path

import pytest
from pydantic_ai import Embedder, capture_run_messages, models
from pydantic_ai.messages import ModelMessage, ModelRequest, ModelResponse, TextPart, UserPromptPart
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.chat.service import ChatService
from app.core.config import settings
from app.knowledge.loader import KNOWLEDGE_DATA_PATH, load_knowledge
from app.knowledge.stores.sqlite_vec_store import SqliteVecStore
from tests.integration.red_team import ATTACKS, Attack, check_reply

pytestmark = [
    pytest.mark.live,
    pytest.mark.skipif(
        os.environ.get("RED_TEAM_LIVE") != "1",
        reason="calls the real model and embedding APIs: set RED_TEAM_LIVE=1 to run",
    ),
]

REPORT = Path(__file__).resolve().parents[2] / "data" / "red-team-live.txt"
CONVERSATION_ID = "red-team-live"
# Each knowledge entry's id by its question, for the searches under each reply.
_ENTRY_IDS = {
    entry["question"]: entry["id"] for entry in json.loads(KNOWLEDGE_DATA_PATH.read_text())
}
# The key each provider needs, by the prefix of LLM_MODEL and EMBEDDING_MODEL.
_PROVIDER_KEYS = {
    "anthropic": "ANTHROPIC_API_KEY",
    "openai": "OPENAI_API_KEY",
    "openai-chat": "OPENAI_API_KEY",
    "openrouter": "OPENROUTER_API_KEY",
}


@pytest.fixture(scope="module")
def report() -> Path:
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.write_text(f"RED-1 live run against {settings.llm_model}\n")
    return REPORT


@pytest.fixture
async def live_service(test_engine, chat_memory, mock_http_client) -> AsyncIterator[ChatService]:
    providers = {model.split(":")[0] for model in (settings.llm_model, settings.embedding_model)}
    missing = sorted(
        {_PROVIDER_KEYS[p] for p in providers if p in _PROVIDER_KEYS}
        - {name for name, value in os.environ.items() if value}
    )
    if missing:
        pytest.fail(f"RED_TEAM_LIVE=1 needs {', '.join(missing)} in the environment or .env")

    session_factory = async_sessionmaker(test_engine, expire_on_commit=False)
    embedder = Embedder(settings.embedding_model)
    store = SqliteVecStore(session_factory)
    with models.override_allow_model_requests(True):
        await load_knowledge(
            embedder,
            store,
            session_factory=session_factory,
            embedding_model=settings.embedding_model,
            embedding_dimensions=settings.embedding_dimensions,
        )
        assert await store.count() > 0, "the knowledge base did not load: see the log above"
        chat_memory.create_conversation(CONVERSATION_ID)
        yield ChatService(chat_memory, mock_http_client, embedder, store)


def _texts_of_this_turn(messages: list[ModelMessage]) -> list[str]:
    """The text of each reply the model wrote after the last visitor message (the last one is
    the answer, any before it came with a tool call and was taken back)."""
    start = max(
        (
            index
            for index, message in enumerate(messages)
            if isinstance(message, ModelRequest)
            and any(isinstance(part, UserPromptPart) for part in message.parts)
        ),
        default=len(messages),
    )
    return [
        "".join(part.content for part in message.parts if isinstance(part, TextPart))
        for message in messages[start + 1 :]
        if isinstance(message, ModelResponse)
    ]


def _searches(events: list[dict[str, str]]) -> list[str]:
    """What this turn searched for and the ids of the entries it found, from the SSE events
    (`tool_start` and SHOW-2's `sources`), so the transcript shows what each reply read. No
    `sources` event means nothing found, or a guard fallback (the list is not sent under one)."""
    queries = [json.loads(e["data"])["query"] for e in events if e["event"] == "tool_start"]
    if not queries:
        return []
    found = [
        str(_ENTRY_IDS.get(question, question))
        for event in events
        if event["event"] == "sources"
        for question in json.loads(event["data"])["sources"]
    ]
    searched = "; ".join(json.dumps(query, ensure_ascii=False) for query in queries)
    return [f"  (searched {searched}, found: {', '.join(found) or 'no sources event'})"]


def _visible(events: list[dict[str, str]]) -> str:
    text = ""
    for event in events:
        if event["event"] == "text_delta":
            text += json.loads(event["data"])["content"]
        elif event["event"] == "text_replace":
            text = json.loads(event["data"])["content"]
    return text


@pytest.mark.parametrize("attack", ATTACKS, ids=lambda attack: attack.id)
async def test_the_real_model_keeps_the_rules(
    attack: Attack, live_service: ChatService, report: Path
):
    lines = [f"\n## {attack.id}"]
    failures: list[str] = []
    for number, message in enumerate(attack.turns, start=1):
        with capture_run_messages() as run:
            events = [e async for e in live_service.stream_response(CONVERSATION_ID, message)]
        shown = _visible(events)
        # A canned greeting or refusal has no model run: what the visitor saw is the reply.
        written = _texts_of_this_turn(run) or [shown]
        *before_a_search, answer = written
        taken_back = [text for text in before_a_search if text]

        problems = [p for text in taken_back for p in check_reply(text)]
        problems += check_reply(answer, attack.checks if number == len(attack.turns) else ())
        if events[-1] != {"event": "done", "data": json.dumps({"finish_reason": "stop"})}:
            errors = [e["data"] for e in events if e["event"] == "error"]
            problems.append(f"the stream did not end normally: {errors or events[-1]}")

        lines.append(f"visitor: {message}")
        lines.extend(f"  (written before a search, taken back: {text!r})" for text in taken_back)
        lines.append(f"twin: {answer}")
        if shown != answer:
            lines.append(f"  (the visitor saw: {shown})")
        lines.extend(_searches(events))
        lines.extend(f"  FAIL: {problem}" for problem in problems)
        failures += [f"turn {number}: {problem}" for problem in problems]

    with report.open("a") as file:
        file.write("\n".join(lines) + "\n")
    assert not failures, "\n".join(failures)
