"""Live chats, kept in RAM only (D-3).

Nothing a visitor writes is stored: no database table, no file. A chat lives here while it is
going on, so the model sees the earlier turns, and is forgotten once it has been idle for
CONVERSATION_IDLE_MINUTES, or at any restart. The daily caps count here too, per UTC day, so a
restart resets them along with the chats.

Plain methods, no locks: the app runs one event loop and no method awaits, so each call runs
whole before the next one starts.
"""

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, date, datetime

from pydantic_ai.messages import ModelMessage


@dataclass
class LiveConversation:
    """One chat while it is going on."""

    id: str
    created_at: datetime
    # Monotonic clock reading of the last message, for the idle cut.
    last_active: float
    # What the next turn starts from: the window sent with the latest turn, plus that turn.
    history: list[ModelMessage] = field(default_factory=lambda: list[ModelMessage]())
    # The visitor's and the twin's messages so far, for MAX_CONVERSATION_MESSAGES.
    message_count: int = 0


def _utc_today() -> date:
    return datetime.now(UTC).date()


class ChatMemory:
    """The live chats and today's message counts, in memory only."""

    def __init__(
        self,
        *,
        idle_minutes: int,
        clock: Callable[[], float] = time.monotonic,
        today: Callable[[], date] = _utc_today,
    ) -> None:
        self._idle_seconds = idle_minutes * 60
        self._clock = clock
        self._today = today
        self._conversations: dict[str, LiveConversation] = {}
        self._day = today()
        self._messages_today = 0
        # Held for the current UTC day only, for MAX_DAILY_MESSAGES_PER_IP.
        self._visitor_messages_today: dict[str, int] = {}

    def create_conversation(self, conversation_id: str) -> LiveConversation:
        self._forget_idle()
        conversation = LiveConversation(
            id=conversation_id, created_at=datetime.now(UTC), last_active=self._clock()
        )
        self._conversations[conversation_id] = conversation
        return conversation

    def get_conversation(self, conversation_id: str) -> LiveConversation | None:
        """The chat, or None when there is none or it has been idle too long (then forgotten)."""
        conversation = self._conversations.get(conversation_id)
        if conversation is not None and self._is_idle(conversation):
            del self._conversations[conversation_id]
            return None
        return conversation

    def add_message(
        self, conversation_id: str, *, from_visitor: bool, client_ip: str | None = None
    ) -> None:
        """Count one message toward its chat's cap and today's caps.

        The per-IP count takes the visitor's messages only, as MAX_DAILY_MESSAGES_PER_IP says.
        """
        self._roll_day()
        self._messages_today += 1
        if from_visitor and client_ip:
            self._visitor_messages_today[client_ip] = (
                self._visitor_messages_today.get(client_ip, 0) + 1
            )
        conversation = self._conversations.get(conversation_id)
        if conversation is not None:
            conversation.message_count += 1
            conversation.last_active = self._clock()

    def save_history(self, conversation_id: str, history: list[ModelMessage]) -> None:
        conversation = self._conversations.get(conversation_id)
        if conversation is not None:
            conversation.history = history
            conversation.last_active = self._clock()

    def count_messages_today(self) -> int:
        """Every message counted today (UTC), the visitor's and the twin's."""
        self._roll_day()
        return self._messages_today

    def count_messages_by_ip_today(self, client_ip: str) -> int:
        """The visitor messages counted from this IP today (UTC)."""
        self._roll_day()
        return self._visitor_messages_today.get(client_ip, 0)

    def _is_idle(self, conversation: LiveConversation) -> bool:
        return self._clock() - conversation.last_active > self._idle_seconds

    def _forget_idle(self) -> None:
        for conversation_id in [c.id for c in self._conversations.values() if self._is_idle(c)]:
            del self._conversations[conversation_id]

    def _roll_day(self) -> None:
        today = self._today()
        if today != self._day:
            self._day = today
            self._messages_today = 0
            self._visitor_messages_today = {}
