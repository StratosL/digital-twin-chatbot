"""Live chats in RAM only (D-3): kept while they go on, forgotten when idle, counted per day."""

from datetime import date

from pydantic_ai.messages import ModelRequest, UserPromptPart

from app.chat.memory import ChatMemory


class FakeClock:
    """The monotonic clock and the UTC date, moved by hand."""

    def __init__(self) -> None:
        self.seconds = 1000.0
        self.day = date(2026, 11, 25)

    def now(self) -> float:
        return self.seconds

    def today(self) -> date:
        return self.day


def _memory(clock: FakeClock, idle_minutes: int = 30) -> ChatMemory:
    return ChatMemory(idle_minutes=idle_minutes, clock=clock.now, today=clock.today)


def test_a_new_conversation_starts_empty():
    memory = _memory(FakeClock())
    memory.create_conversation("c1")

    conversation = memory.get_conversation("c1")
    assert conversation is not None
    assert conversation.history == []
    assert conversation.message_count == 0
    assert conversation.created_at.tzinfo is not None


def test_an_unknown_conversation_is_none():
    assert _memory(FakeClock()).get_conversation("never-made") is None


def test_a_conversation_idle_past_the_limit_is_forgotten():
    clock = FakeClock()
    memory = _memory(clock, idle_minutes=30)
    memory.create_conversation("c1")

    clock.seconds += 30 * 60
    assert memory.get_conversation("c1") is not None  # at the limit, still kept
    clock.seconds += 1
    assert memory.get_conversation("c1") is None
    # Gone for good, not hidden: a clock moved back does not bring it back
    clock.seconds -= 60
    assert memory.get_conversation("c1") is None


def test_each_message_restarts_the_idle_time():
    clock = FakeClock()
    memory = _memory(clock, idle_minutes=30)
    memory.create_conversation("c1")

    for _ in range(3):
        clock.seconds += 20 * 60
        memory.add_message("c1", from_visitor=True)
    clock.seconds += 20 * 60
    memory.save_history("c1", [ModelRequest(parts=[UserPromptPart(content="hi")])])
    clock.seconds += 20 * 60

    assert memory.get_conversation("c1") is not None  # 100 minutes old, idle for 20


def test_reading_a_conversation_does_not_keep_it_alive():
    clock = FakeClock()
    memory = _memory(clock, idle_minutes=30)
    memory.create_conversation("c1")

    clock.seconds += 20 * 60
    memory.get_conversation("c1")
    clock.seconds += 20 * 60

    assert memory.get_conversation("c1") is None


def test_a_new_conversation_sweeps_out_the_idle_ones():
    """The sweep bounds the memory: a chat nobody comes back to is not kept until it is read."""
    clock = FakeClock()
    memory = _memory(clock, idle_minutes=30)
    memory.create_conversation("old")
    clock.seconds += 31 * 60
    memory.create_conversation("new")

    assert set(memory._conversations) == {"new"}


def test_the_history_is_kept_as_given():
    memory = _memory(FakeClock())
    memory.create_conversation("c1")
    history = [ModelRequest(parts=[UserPromptPart(content="What do you build?")])]

    memory.save_history("c1", history)

    assert memory.get_conversation("c1").history == history


def test_messages_count_toward_their_conversation_and_the_day():
    memory = _memory(FakeClock())
    memory.create_conversation("c1")
    memory.create_conversation("c2")

    memory.add_message("c1", from_visitor=True, client_ip="203.0.113.7")
    memory.add_message("c1", from_visitor=False)
    memory.add_message("c2", from_visitor=True, client_ip="198.51.100.1")

    assert memory.get_conversation("c1").message_count == 2
    assert memory.get_conversation("c2").message_count == 1
    assert memory.count_messages_today() == 3


def test_the_per_ip_count_takes_the_visitors_messages_only():
    memory = _memory(FakeClock())
    memory.create_conversation("c1")

    memory.add_message("c1", from_visitor=True, client_ip="203.0.113.7")
    memory.add_message("c1", from_visitor=False, client_ip="203.0.113.7")
    memory.add_message("c1", from_visitor=True, client_ip="203.0.113.7")
    memory.add_message("c1", from_visitor=True)  # no IP known: counts for the day only

    assert memory.count_messages_by_ip_today("203.0.113.7") == 2
    assert memory.count_messages_by_ip_today("198.51.100.1") == 0
    assert memory.count_messages_today() == 4


def test_the_daily_counts_start_again_on_a_new_utc_day():
    clock = FakeClock()
    memory = _memory(clock)
    memory.create_conversation("c1")
    memory.add_message("c1", from_visitor=True, client_ip="203.0.113.7")

    clock.day = date(2026, 11, 26)

    assert memory.count_messages_today() == 0
    assert memory.count_messages_by_ip_today("203.0.113.7") == 0
    # The conversation's own count is not a daily one
    assert memory.get_conversation("c1").message_count == 1


def test_a_message_to_a_forgotten_conversation_still_counts_for_the_day():
    """The caps are a cost ceiling: a message counts even when its chat has been forgotten."""
    clock = FakeClock()
    memory = _memory(clock, idle_minutes=30)
    memory.create_conversation("c1")
    clock.seconds += 31 * 60
    assert memory.get_conversation("c1") is None

    memory.add_message("c1", from_visitor=True, client_ip="203.0.113.7")

    assert memory.count_messages_today() == 1
    assert memory.count_messages_by_ip_today("203.0.113.7") == 1
