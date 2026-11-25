"""Chat service — orchestrates agent execution and SSE streaming."""

import asyncio
import json
import random
import uuid
from collections.abc import AsyncIterator
from dataclasses import replace

import httpx
import structlog
from pydantic_ai import AgentRunResultEvent, Embedder
from pydantic_ai.exceptions import ModelAPIError, ModelHTTPError
from pydantic_ai.messages import (
    AgentStreamEvent,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    PartDeltaEvent,
    PartStartEvent,
    TextPart,
    TextPartDelta,
    ToolCallPart,
    UserPromptPart,
)

from app.agent.agent import chatbot_agent
from app.agent.deps import ChatbotDeps
from app.chat.guards import (
    CANARY_TOKEN,
    check_input,
    ends_on_sensitive_term,
    scan_output,
    strip_emojis,
)
from app.chat.memory import ChatMemory
from app.core.config import settings
from app.core.exceptions import NotFoundError
from app.knowledge.vectorstore import VectorStore

logger = structlog.stdlib.get_logger("chat.service")

# Simple greetings get a fast response — bypasses LLM for speed.
_GREETING_PATTERNS: set[str] = {
    "hi",
    "hey",
    "hello",
    "howdy",
    "hiya",
    "yo",
    "sup",
    "hi there",
    "hey there",
    "hello there",
    "good morning",
    "good afternoon",
    "good evening",
    "greetings",
}
_GREEK_GREETING_PATTERNS: set[str] = {
    "\u03b3\u03b5\u03b9\u03b1",
    "\u03b3\u03b5\u03b9\u03b1 \u03c3\u03bf\u03c5",
    "\u03b3\u03b5\u03b9\u03b1 \u03c3\u03b1\u03c2",
    "\u03ba\u03b1\u03bb\u03b7\u03bc\u03ad\u03c1\u03b1",
    "\u03ba\u03b1\u03bb\u03b7\u03c3\u03c0\u03ad\u03c1\u03b1",
}
_GREETING_RESPONSES: list[str] = [
    "Hey! Glad you stopped by. I'm John's AI twin. What's your name?",
    "Hey there, welcome! I'm an AI version of John. Who am I talking to?",
    "Hey! I'm the AI twin John built. Nice to meet you. What's your name?",
    "Hey, welcome! I'm John's AI twin. Before we get into it, what should I call you?",
]
_GREEK_GREETING_RESPONSES: list[str] = [
    "\u0393\u03b5\u03b9\u03b1! \u0395\u03af\u03bc\u03b1\u03b9 \u03b7 AI \u03b5\u03ba\u03b4\u03bf\u03c7\u03ae \u03c4\u03bf\u03c5 John. \u03a0\u03ce\u03c2 \u03c3\u03b5 \u03bb\u03ad\u03bd\u03b5;",
    "\u0393\u03b5\u03b9\u03b1 \u03c3\u03bf\u03c5! \u03a7\u03b1\u03af\u03c1\u03c9 \u03c0\u03bf\u03bb\u03cd, \u03b5\u03af\u03bc\u03b1\u03b9 \u03b7 AI \u03b5\u03ba\u03b4\u03bf\u03c7\u03ae \u03c4\u03bf\u03c5 John. \u0395\u03c3\u03ad\u03bd\u03b1 \u03c0\u03ce\u03c2 \u03c3\u03b5 \u03bb\u03ad\u03bd\u03b5;",
    "\u0393\u03b5\u03b9\u03b1! \u03a7\u03b1\u03af\u03c1\u03bf\u03bc\u03b1\u03b9 \u03c0\u03bf\u03c5 \u03c0\u03ad\u03c1\u03b1\u03c3\u03b5\u03c2. \u0395\u03af\u03bc\u03b1\u03b9 \u03ad\u03bd\u03b1 AI \u03c0\u03bf\u03c5 \u03ad\u03c6\u03c4\u03b9\u03b1\u03be\u03b5 \u03bf John. \u03a0\u03b5\u03c2 \u03bc\u03bf\u03c5, \u03c0\u03ce\u03c2 \u03c3\u03b5 \u03bb\u03ad\u03bd\u03b5;",
]
# A greeting once the twin has already replied: the introduction and the name question were
# in that first reply, so these have neither (LIVE-1).
_REPEAT_GREETING_RESPONSES: list[str] = [
    "Hey again! Ask me anything about my work.",
    "Hi again. Go ahead, what's on your mind?",
    "Still here! Fire away.",
]
_GREEK_REPEAT_GREETING_RESPONSES: list[str] = [
    "\u0393\u03b5\u03b9\u03b1 \u03be\u03b1\u03bd\u03ac! \u03a1\u03ce\u03c4\u03b1 \u03bc\u03b5 \u03cc,\u03c4\u03b9 \u03b8\u03b5\u03c2 \u03b3\u03b9\u03b1 \u03c4\u03b7 \u03b4\u03bf\u03c5\u03bb\u03b5\u03b9\u03ac \u03bc\u03bf\u03c5.",
    "\u0393\u03b5\u03b9\u03b1 \u03ba\u03b1\u03b9 \u03c0\u03ac\u03bb\u03b9. \u03a0\u03b5\u03c2 \u03bc\u03bf\u03c5, \u03c4\u03b9 \u03c3\u03b5 \u03b5\u03bd\u03b4\u03b9\u03b1\u03c6\u03ad\u03c1\u03b5\u03b9;",
    "\u0395\u03b4\u03ce \u03b5\u03af\u03bc\u03b1\u03b9 \u03b1\u03ba\u03cc\u03bc\u03b1! \u03a1\u03ce\u03c4\u03b1 \u03b5\u03bb\u03b5\u03cd\u03b8\u03b5\u03c1\u03b1.",
]
_GUARD_FALLBACK_RESPONSES: list[str] = [
    "Anyway, what are you curious about? I'm happy to talk about my projects, my tech stack, or what I've been building lately.",
    "So, what brings you here? I can talk about my projects, my background, or anything tech-related.",
    "What would you like to know? My projects, my tech stack, how I got into building agents. Pick your topic.",
]


def _compact_history(
    history: list[ModelRequest | ModelResponse], limit: int
) -> list[ModelRequest | ModelResponse]:
    """The past turns the model gets: what the visitor and the twin said, `limit` messages.

    Each past turn keeps the visitor's message and the twin's reply, and nothing else. Every
    turn searches again (`SearchFirst`), so the model never needs a past turn's tool calls
    and results. Kept, they were most of each request, and a searched turn took four of the
    `limit` places, so 10 kept two past turns and a name given in the first turn was gone by
    the fourth (LIVE-1). A reply that calls a tool goes whole: any text it had was taken back
    from the visitor (BUG-2). With no tool parts left, a cut cannot orphan one either.

    The requests keep the visitor's prompt only, so a stored system prompt part goes too, and
    so do the instructions pydantic-ai records on each request. The agent sends the prompt as
    instructions with every model request (BUG-1): a stored copy would go out a second time,
    or only take space.

    The cut counts what is left, two messages a turn. A cut between a visitor message and
    its reply leaves the reply first, and the history has to start with a user turn.
    """
    compacted: list[ModelRequest | ModelResponse] = []
    for msg in history:
        if isinstance(msg, ModelRequest):
            msg = replace(
                msg,
                parts=[p for p in msg.parts if isinstance(p, UserPromptPart)],
                instructions=None,
            )
        elif any(isinstance(p, ToolCallPart) for p in msg.parts):
            continue
        else:
            msg = replace(msg, parts=[p for p in msg.parts if isinstance(p, TextPart)])
        if msg.parts:
            compacted.append(msg)

    if len(compacted) > limit:
        compacted = compacted[-limit:]
    while compacted and isinstance(compacted[0], ModelResponse):
        compacted = compacted[1:]
    return compacted


def _last_reply(history: list[ModelRequest | ModelResponse]) -> str | None:
    """The twin's latest reply in the history, or None before its first one."""
    for msg in reversed(history):
        if isinstance(msg, ModelResponse):
            return "".join(p.content for p in msg.parts if isinstance(p, TextPart))
    return None


def _canned_greeting(lines: list[str], repeat_lines: list[str], last_reply: str | None) -> str:
    """A greeting line: the introduction first, then a short line, never the last reply again.

    Only the conversation's first reply introduces the twin and asks the visitor's name. Picked
    from the full set every time, six greetings got six introductions and six name questions,
    the same line twice in a row, which the prompt forbids the model ("Ask the visitor's name
    once") (LIVE-1).
    """
    if last_reply is None:
        return random.choice(lines)
    return random.choice([line for line in repeat_lines if line != last_reply] or repeat_lines)


def _text_delta(event: AgentStreamEvent) -> str:
    """The text a stream event adds to the model's reply, or an empty string."""
    if isinstance(event, PartStartEvent) and isinstance(event.part, TextPart):
        return event.part.content
    if isinstance(event, PartDeltaEvent) and isinstance(event.delta, TextPartDelta):
        return event.delta.content_delta
    return ""


def _drop_text_before_tool_calls(messages: list[ModelMessage]) -> list[ModelMessage]:
    """Take the text out of every model reply that also calls a tool.

    That text is not part of the answer. It was taken back from the visitor, and it may be
    text an output guard blocked, so it is not stored and not replayed to the model either.
    """
    cleaned: list[ModelMessage] = []
    for msg in messages:
        if isinstance(msg, ModelResponse) and any(isinstance(p, ToolCallPart) for p in msg.parts):
            msg = replace(msg, parts=[p for p in msg.parts if not isinstance(p, TextPart)])
        cleaned.append(msg)
    return cleaned


class ChatService:
    def __init__(
        self,
        memory: ChatMemory,
        http_client: httpx.AsyncClient,
        embedder: Embedder,
        store: VectorStore,
    ) -> None:
        self.memory = memory
        self.http_client = http_client
        self.embedder = embedder
        self.store = store

    def create_conversation(self) -> dict[str, object]:
        conv = self.memory.create_conversation(str(uuid.uuid4()))
        return {"id": conv.id, "created_at": conv.created_at}

    def verify_conversation(self, conversation_id: str) -> None:
        """Raise NotFoundError if the conversation does not exist, or was forgotten."""
        if self.memory.get_conversation(conversation_id) is None:
            raise NotFoundError(f"Conversation {conversation_id} not found")

    def _remember_reply(
        self,
        conversation_id: str,
        history: list[ModelMessage],
        user_message: str,
        reply: str,
    ) -> None:
        """Count a reply the model did not write (a canned line or a guard's fallback) and
        make it, with the visitor's message, the turn the next one starts from."""
        self.memory.add_message(conversation_id, from_visitor=False)
        self.memory.save_history(
            conversation_id,
            [
                *history,
                ModelRequest(parts=[UserPromptPart(content=user_message)]),
                ModelResponse(parts=[TextPart(content=reply)]),
            ],
        )

    async def stream_response(
        self,
        conversation_id: str,
        user_message: str,
        *,
        client_ip: str | None = None,
    ) -> AsyncIterator[dict[str, str]]:
        """Stream agent response as SSE events."""
        logger.info(
            "chat.service.stream_started",
            conversation_id=conversation_id,
            message_length=len(user_message),
        )

        # Verify conversation exists
        conv = self.memory.get_conversation(conversation_id)
        if not conv:
            raise NotFoundError(f"Conversation {conversation_id} not found")

        # Check per-conversation message cap
        message_count = conv.message_count
        if message_count >= settings.max_conversation_messages:
            logger.info(
                "chat.service.conversation_cap_reached",
                conversation_id=conversation_id,
                message_count=message_count,
            )
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "type": "conversation_limit",
                        "message": "This conversation has reached its message limit. Please start a new conversation to continue chatting.",
                        "retryable": False,
                    }
                ),
            }
            yield {"event": "done", "data": json.dumps({"finish_reason": "conversation_limit"})}
            return

        # Check daily message budget
        daily_count = self.memory.count_messages_today()
        if daily_count >= settings.max_daily_messages:
            logger.warning(
                "chat.service.daily_budget_exhausted",
                daily_count=daily_count,
            )
            yield {
                "event": "error",
                "data": json.dumps(
                    {
                        "type": "daily_limit",
                        "message": "The chatbot has reached its daily message limit. Please try again tomorrow!",
                        "retryable": False,
                    }
                ),
            }
            yield {"event": "done", "data": json.dumps({"finish_reason": "daily_limit"})}
            return

        # Check per-IP daily message budget
        if client_ip:
            ip_daily_count = self.memory.count_messages_by_ip_today(client_ip)
            if ip_daily_count >= settings.max_daily_messages_per_ip:
                logger.warning(
                    "chat.service.ip_daily_limit_reached",
                    conversation_id=conversation_id,
                    ip_daily_count=ip_daily_count,
                )
                yield {
                    "event": "error",
                    "data": json.dumps(
                        {
                            "type": "ip_daily_limit",
                            "message": "You've reached the daily message limit. Please try again tomorrow!",
                            "retryable": False,
                        }
                    ),
                }
                yield {"event": "done", "data": json.dumps({"finish_reason": "ip_daily_limit"})}
                return

        # Past turns go to the model as the visitor's messages and the twin's replies, the
        # last MAX_HISTORY_MESSAGES of them (LIVE-1).
        history = _compact_history(conv.history, settings.max_history_messages)

        # Handle simple greetings without calling the LLM
        cleaned = user_message.strip().lower().rstrip("!.?,'")
        last_reply = _last_reply(history)
        if cleaned in _GREETING_PATTERNS:
            greeting_resp = _canned_greeting(
                _GREETING_RESPONSES, _REPEAT_GREETING_RESPONSES, last_reply
            )
        elif cleaned in _GREEK_GREETING_PATTERNS:
            greeting_resp = _canned_greeting(
                _GREEK_GREETING_RESPONSES, _GREEK_REPEAT_GREETING_RESPONSES, last_reply
            )
        else:
            greeting_resp = None

        if greeting_resp is not None:
            yield {"event": "text_delta", "data": json.dumps({"content": greeting_resp})}
            yield {"event": "done", "data": json.dumps({"finish_reason": "stop"})}
            # Kept so the model has the context on the next turn
            self.memory.add_message(conversation_id, from_visitor=True, client_ip=client_ip)
            self._remember_reply(conversation_id, history, user_message, greeting_resp)
            return

        # Check input against guard patterns
        refusal = check_input(user_message)
        if refusal is not None:
            yield {"event": "text_delta", "data": json.dumps({"content": refusal})}
            yield {"event": "done", "data": json.dumps({"finish_reason": "stop"})}
            self.memory.add_message(conversation_id, from_visitor=True, client_ip=client_ip)
            self._remember_reply(conversation_id, history, user_message, refusal)
            return

        # The visitor's message counts toward the caps before the model runs, so a run that
        # fails or is cut off still counts.
        self.memory.add_message(conversation_id, from_visitor=True, client_ip=client_ip)

        # Create dependencies
        tool_events: asyncio.Queue[dict[str, str]] = asyncio.Queue()
        deps = ChatbotDeps(
            http_client=self.http_client,
            embedder=self.embedder,
            store=self.store,
            conversation_id=conversation_id,
            tool_events=tool_events,
        )

        # Run streaming agent
        finish_reason = "stop"

        accumulated_text = ""
        held_text = ""
        output_blocked = False
        all_messages: list[ModelMessage] = []
        client_gone = False

        try:
            try:
                # The whole run is streamed, not only the first model reply that has text: the
                # answer may come after a tool result (run_stream would stop at the first text).
                async with chatbot_agent.run_stream_events(
                    user_message,
                    deps=deps,
                    message_history=history,
                ) as events:
                    async for event in events:
                        while not tool_events.empty():
                            yield tool_events.get_nowait()
                        if isinstance(event, AgentRunResultEvent):
                            all_messages = event.result.all_messages()
                            usage = event.result.usage
                            # input_tokens counts the cache reads and writes too.
                            logger.info(
                                "chat.service.model_usage",
                                conversation_id=conversation_id,
                                input_tokens=usage.input_tokens,
                                output_tokens=usage.output_tokens,
                                cache_read_tokens=usage.cache_read_tokens,
                                cache_write_tokens=usage.cache_write_tokens,
                            )
                            continue
                        if isinstance(event, PartStartEvent) and isinstance(
                            event.part, ToolCallPart
                        ):
                            # The model wrote text and then called a tool in the same reply. The
                            # answer is the text that follows the tool result, so take back what
                            # this reply has shown so far (a guard fallback too) and start clean.
                            if accumulated_text:
                                yield {"event": "text_replace", "data": json.dumps({"content": ""})}
                            accumulated_text = ""
                            held_text = ""
                            output_blocked = False
                            continue
                        if output_blocked:
                            continue
                        # Strip emojis inline — let the actual content through
                        delta = strip_emojis(_text_delta(event))
                        if not delta:
                            continue
                        accumulated_text += delta
                        # Scan BEFORE yielding — blocks offending text from reaching client
                        violation = scan_output(accumulated_text, CANARY_TOKEN, stream_open=True)
                        if violation:
                            logger.warning(
                                "chat.guards.output_blocked",
                                conversation_id=conversation_id,
                                reason=violation,
                            )
                            fallback = random.choice(_GUARD_FALLBACK_RESPONSES)
                            yield {
                                "event": "text_replace",
                                "data": json.dumps({"content": fallback}),
                            }
                            accumulated_text = fallback
                            output_blocked = True
                            continue
                        # A deny-listed term at the very end may still grow into a longer word
                        # ("Initializer"). Hold it back until the next chunk or the end of the
                        # stream.
                        if ends_on_sensitive_term(accumulated_text):
                            held_text += delta
                            continue
                        yield {
                            "event": "text_delta",
                            "data": json.dumps({"content": held_text + delta}),
                        }
                        held_text = ""

                    # The stream is over, so a term at the very end of the reply is a whole word.
                    if not output_blocked:
                        violation = scan_output(accumulated_text, CANARY_TOKEN)
                        if violation:
                            logger.warning(
                                "chat.guards.output_blocked",
                                conversation_id=conversation_id,
                                reason=violation,
                            )
                            fallback = random.choice(_GUARD_FALLBACK_RESPONSES)
                            yield {
                                "event": "text_replace",
                                "data": json.dumps({"content": fallback}),
                            }
                            accumulated_text = fallback
                            output_blocked = True

                # Drain remaining tool events
                while not tool_events.empty():
                    yield tool_events.get_nowait()

                # What this turn's searches returned, each entry once, listed under the reply.
                # Not under a guard fallback: they belong to the text it took back.
                sources = list(dict.fromkeys(deps.sources))
                if sources and not output_blocked:
                    yield {"event": "sources", "data": json.dumps({"sources": sources})}

            except ModelHTTPError as e:
                finish_reason = "error"
                if e.status_code == 429:
                    logger.warning(
                        "chat.service.stream_rate_limited",
                        conversation_id=conversation_id,
                        status_code=e.status_code,
                        model_name=e.model_name,
                        error=str(e),
                    )
                    yield {
                        "event": "error",
                        "data": json.dumps(
                            {
                                "type": "rate_limit_error",
                                "message": "The AI service is currently rate limited. Please try again in a moment.",
                                "retryable": True,
                            }
                        ),
                    }
                else:
                    logger.error(
                        "chat.service.stream_api_error",
                        conversation_id=conversation_id,
                        status_code=e.status_code,
                        model_name=e.model_name,
                        error=str(e),
                    )
                    yield {
                        "event": "error",
                        "data": json.dumps(
                            {
                                "type": "api_error",
                                "message": "An error occurred with the AI service.",
                                "retryable": False,
                            }
                        ),
                    }
            except ModelAPIError as e:
                finish_reason = "error"
                logger.warning(
                    "chat.service.stream_connection_error",
                    conversation_id=conversation_id,
                    model_name=e.model_name,
                    error=str(e),
                )
                yield {
                    "event": "error",
                    "data": json.dumps(
                        {
                            "type": "connection_error",
                            "message": "Unable to connect to the AI service. Please try again.",
                            "retryable": True,
                        }
                    ),
                }
            except Exception:
                finish_reason = "error"
                logger.exception(
                    "chat.service.stream_unexpected_error", conversation_id=conversation_id
                )
                yield {
                    "event": "error",
                    "data": json.dumps(
                        {
                            "type": "internal_error",
                            "message": "An unexpected error occurred.",
                            "retryable": False,
                        }
                    ),
                }
        except (GeneratorExit, asyncio.CancelledError):
            # The visitor left mid-reply (closed the tab, or the network dropped), and
            # sse-starlette closed this stream or cancelled the task reading it. Nobody reads
            # another event, and a generator that yields while it is closed raises "async
            # generator ignored GeneratorExit". So no `done`, and the half reply is not stored.
            client_gone = True
            raise
        finally:
            if not client_gone:
                yield {"event": "done", "data": json.dumps({"finish_reason": finish_reason})}

        # Kept for the next turn (only runs if no exception)
        if finish_reason == "stop":
            if output_blocked:
                # The guard replaced the model's reply: the next turn sees the fallback text
                self._remember_reply(conversation_id, history, user_message, accumulated_text)
            else:
                self.memory.add_message(conversation_id, from_visitor=False)
                self.memory.save_history(
                    conversation_id, _drop_text_before_tool_calls(all_messages)
                )

            logger.info("chat.service.stream_completed", conversation_id=conversation_id)
