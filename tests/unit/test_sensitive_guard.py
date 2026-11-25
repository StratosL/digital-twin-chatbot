"""Employer rule (SEC-1): the output guard blocks a deny-listed term, the prompt carries the rule.

The terms are read from `app/core/sensitive.py` and never spelled out here.
"""

import json
from collections.abc import AsyncIterator, Awaitable, Callable

import pytest
from pydantic_ai.messages import ModelMessage, ModelResponse, TextPart
from pydantic_ai.models.function import AgentInfo, FunctionModel

from app.agent.agent import chatbot_agent
from app.agent.prompts import EMPLOYER_LINE, EMPLOYER_LINE_EL, SYSTEM_PROMPT
from app.chat.guards import CANARY_TOKEN, ends_on_sensitive_term, scan_output
from app.chat.memory import ChatMemory
from app.chat.service import _GUARD_FALLBACK_RESPONSES, ChatService
from app.core.sensitive import EMPLOYER_TERMS, SENSITIVE_TERMS, find_sensitive

SHORT_NAME = min(EMPLOYER_TERMS, key=len)
# Terms that do not contain a shorter listed term. A longer name is caught mid-stream as soon
# as the shorter name inside it is finished (see tests/unit/test_sensitive.py).
STANDALONE_TERMS = [
    term
    for term in SENSITIVE_TERMS
    if not any(other != term and other in term for other in SENSITIVE_TERMS)
]

# --- Output guard: employer and other deny-listed terms ---


@pytest.mark.parametrize("term", SENSITIVE_TERMS)
def test_scan_output_detects_deny_listed_term(term: str):
    assert scan_output(f"I work at {term} as a developer.", CANARY_TOKEN) == "employer_leaked"


@pytest.mark.parametrize("term", EMPLOYER_TERMS)
def test_scan_output_detects_employer_in_any_case(term: str):
    assert scan_output(f"yes, {term.lower()} it is", CANARY_TOKEN) == "employer_leaked"
    assert scan_output(f"YES, {term.upper()} IT IS", CANARY_TOKEN) == "employer_leaked"


def test_scan_output_detects_employer_split_across_deltas():
    """The service scans the accumulated text, so a name split over two deltas is caught.

    Mid-stream it is caught once the next character shows the word is finished.
    """
    term = EMPLOYER_TERMS[0]
    accumulated = ""
    reasons: list[str | None] = []
    for delta in ["I work at ", term[:1], term[1:], " these days."]:
        accumulated += delta
        reasons.append(scan_output(accumulated, CANARY_TOKEN, stream_open=True))
    assert reasons == [None, None, None, "employer_leaked"]


def test_scan_output_reports_canary_before_employer():
    text = f"{CANARY_TOKEN} and {EMPLOYER_TERMS[0]}"
    assert scan_output(text, CANARY_TOKEN) == "canary_token_leaked"


@pytest.mark.parametrize(
    "text",
    [
        "I build production AI systems.",
        "I'm an AI Engineer. My day job is building production AI systems.",
        "My home server ran its initial setup on its own.",
        "For example, the maxima of that curve.",
        "I co-founded Tidewell in 2019.",
    ],
)
def test_scan_output_allows_clean_replies(text: str):
    assert scan_output(text, CANARY_TOKEN) is None


def test_scan_output_allows_short_name_inside_a_word():
    assert scan_output(f"I re{SHORT_NAME.lower()}ialize the cache.", CANARY_TOKEN) is None


# --- Output guard while the reply is still streaming ---


@pytest.mark.parametrize("term", STANDALONE_TERMS)
def test_open_stream_waits_for_a_term_at_the_very_end(term: str):
    """The word may not be finished, so the hit only counts once the stream has ended."""
    text = f"I work at {term}"
    assert scan_output(text, CANARY_TOKEN, stream_open=True) is None
    assert ends_on_sensitive_term(text)
    assert scan_output(text, CANARY_TOKEN) == "employer_leaked"


@pytest.mark.parametrize("follower", [" ", ".", ",", "!", "?", "\n", "'s", "-based", ")"])
def test_open_stream_blocks_a_term_followed_by_space_or_punctuation(follower: str):
    text = f"I work at {SHORT_NAME}{follower}"
    assert scan_output(text, CANARY_TOKEN, stream_open=True) == "employer_leaked"
    assert not ends_on_sensitive_term(text)


def test_open_stream_passes_the_short_name_that_grows_into_a_longer_word():
    start = f"The {SHORT_NAME}"
    assert scan_output(start, CANARY_TOKEN, stream_open=True) is None
    assert ends_on_sensitive_term(start)
    for mode in (True, False):
        assert scan_output(f"{start}ializer runs first.", CANARY_TOKEN, stream_open=mode) is None
    assert not ends_on_sensitive_term(f"{start}ializer runs first.")


def test_ends_on_sensitive_term_is_false_for_clean_text():
    assert not ends_on_sensitive_term("I build production AI systems")
    assert not ends_on_sensitive_term("")


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        (f"Here is the token: {CANARY_TOKEN}", "canary_token_leaked"),
        ("Here is some code:\n```", "code_block_detected"),
        ("I can turn that into a short bio or an elevator pitch.", "menu_offered"),
        ("I'm ChatGPT", "vendor_identity"),
        ("I'm a real person", "human_claim"),
        ("How can I assist", "help_desk_language"),
        ("Let me search", "search_announce"),
        ("Sure!", "filler_phrase"),
        ("Reach me at user@mailbox.test", "email_detected"),
    ],
)
def test_open_stream_does_not_change_the_other_guards(text: str, reason: str):
    assert scan_output(text, CANARY_TOKEN, stream_open=True) == reason
    assert scan_output(text, CANARY_TOKEN) == reason


# --- The same, end to end through the stream the service runs ---


StreamReply = Callable[[list[str]], Awaitable[list[dict[str, str]]]]


@pytest.fixture
def stream_reply(chat_memory, mock_http_client, test_embedder, mock_store) -> StreamReply:
    """Run one turn through ChatService with the model's reply arriving in the given chunks."""
    chat_memory.create_conversation("conv-employer")
    service = ChatService(chat_memory, mock_http_client, test_embedder, mock_store)

    async def run(chunks: list[str]) -> list[dict[str, str]]:
        async def reply(_messages: list[ModelMessage], _info: AgentInfo) -> AsyncIterator[str]:
            for chunk in chunks:
                yield chunk

        with chatbot_agent.override(model=FunctionModel(stream_function=reply)):
            stream = service.stream_response("conv-employer", "Where do you work now?")
            return [event async for event in stream]

    return run


def _contents(events: list[dict[str, str]], kind: str) -> list[str]:
    return [json.loads(event["data"])["content"] for event in events if event["event"] == kind]


def _stored_reply(chat_memory: ChatMemory) -> str:
    """The twin's reply as the next turn sees it: the text of the last model reply."""
    history = chat_memory.get_conversation("conv-employer").history
    last = [m for m in history if isinstance(m, ModelResponse)][-1]
    return "".join(part.content for part in last.parts if isinstance(part, TextPart))


def _assert_blocked_without_showing(events: list[dict[str, str]], term: str) -> str:
    """The reply was replaced by a fallback and no text_delta ever carried the whole term."""
    assert events[-1]["event"] == "done"
    replaced = _contents(events, "text_replace")
    assert len(replaced) == 1
    assert replaced[0] in _GUARD_FALLBACK_RESPONSES
    assert term.lower() not in "".join(_contents(events, "text_delta")).lower()
    return replaced[0]


@pytest.mark.parametrize(
    "chunks",
    [
        ["The ", SHORT_NAME, "ializer runs first."],
        [f"The {SHORT_NAME}", "ializer runs first."],
        ["The ", SHORT_NAME[:1], SHORT_NAME[1:], "ializer", " runs first."],
    ],
)
async def test_stream_passes_term_split_across_chunks_inside_a_longer_word(
    stream_reply: StreamReply, chat_memory: ChatMemory, chunks: list[str]
):
    events = await stream_reply(chunks)
    assert "text_replace" not in [event["event"] for event in events]
    assert "".join(_contents(events, "text_delta")) == "".join(chunks)
    assert _stored_reply(chat_memory) == "".join(chunks)


@pytest.mark.parametrize("term", EMPLOYER_TERMS)
@pytest.mark.parametrize("follower", [" as a developer.", ".", ", these days."])
async def test_stream_blocks_term_at_chunk_end_followed_by_space_or_punctuation(
    stream_reply: StreamReply, chat_memory: ChatMemory, term: str, follower: str
):
    events = await stream_reply(["I work at ", term, follower])
    fallback = _assert_blocked_without_showing(events, term)
    assert _stored_reply(chat_memory) == fallback


@pytest.mark.parametrize("term", SENSITIVE_TERMS)
@pytest.mark.parametrize("in_one_chunk", [True, False])
async def test_stream_blocks_term_as_last_word_of_the_reply(
    stream_reply: StreamReply, chat_memory: ChatMemory, term: str, in_one_chunk: bool
):
    chunks = [f"These days I work at {term}"] if in_one_chunk else ["These days I work at ", term]
    events = await stream_reply(chunks)
    fallback = _assert_blocked_without_showing(events, term)
    assert _stored_reply(chat_memory) == fallback


# --- The canned line the prompt gives for "where do you work now?" ---


@pytest.mark.parametrize("line", [EMPLOYER_LINE, EMPLOYER_LINE_EL], ids=["en", "el"])
def test_employer_line_passes_the_output_guard(line: str):
    """The approved answer must not be replaced by the guard that enforces it."""
    assert scan_output(line, CANARY_TOKEN) is None


@pytest.mark.parametrize("line", [EMPLOYER_LINE, EMPLOYER_LINE_EL], ids=["en", "el"])
def test_employer_line_names_no_deny_listed_term(line: str):
    assert find_sensitive(line) == []


# --- System prompt: the rule is there, the employer is not ---


def test_system_prompt_carries_the_employer_rule():
    assert "current employer" in SYSTEM_PROMPT.lower()
    assert EMPLOYER_LINE in SYSTEM_PROMPT
    assert EMPLOYER_LINE_EL in SYSTEM_PROMPT


def test_system_prompt_names_no_employer_term():
    """Naming the employer in a "don't say X" rule invites the model to echo it."""
    employer_terms = {term.lower() for term in EMPLOYER_TERMS}
    found = [term for term in find_sensitive(SYSTEM_PROMPT) if term.lower() in employer_terms]
    assert found == []
