"""The twin's voice has no em dashes: prompt, canned replies, tool text, knowledge (PER-4, KB-1)."""

import json
from unittest.mock import AsyncMock, patch

import pytest

from app.agent.prompts import EMPLOYER_LINE, EMPLOYER_LINE_EL, SYSTEM_PROMPT
from app.agent.tools.search_knowledge import search_knowledge_tool
from app.chat import guards, service
from app.knowledge.loader import KNOWLEDGE_DATA_PATH

EM_DASH = "\u2014"

# Same text the loader embeds and the tool hands to the model, keyed by entry id.
_KNOWLEDGE_TEXTS = {
    entry["id"]: f"{entry['question']} {entry['answer']}"
    for entry in json.loads(KNOWLEDGE_DATA_PATH.read_text(encoding="utf-8"))
}

_CANNED_REPLIES = [
    EMPLOYER_LINE,
    EMPLOYER_LINE_EL,
    *guards._INJECTION_REFUSALS,
    *guards._TASK_REFUSALS,
    *service._GREETING_RESPONSES,
    *service._GREEK_GREETING_RESPONSES,
    *service._REPEAT_GREETING_RESPONSES,
    *service._GREEK_REPEAT_GREETING_RESPONSES,
    *service._GUARD_FALLBACK_RESPONSES,
]


def test_system_prompt_has_no_em_dashes():
    assert EM_DASH not in SYSTEM_PROMPT


def test_system_prompt_forbids_em_dashes():
    assert "NEVER use em dashes" in SYSTEM_PROMPT
    assert "Em-dashes for asides" not in SYSTEM_PROMPT


@pytest.mark.parametrize("reply", _CANNED_REPLIES)
def test_canned_replies_have_no_em_dashes(reply: str):
    assert EM_DASH not in reply


async def test_search_tool_no_results_text_has_no_em_dashes(chatbot_deps):
    """The model reads this text, so an em dash here would model the habit."""
    ctx = AsyncMock()
    ctx.deps = chatbot_deps
    with patch("app.agent.tools.search_knowledge.search_knowledge", return_value=[]):
        result = await search_knowledge_tool(ctx, "unknown topic")
    assert EM_DASH not in result


@pytest.mark.parametrize("entry_id", _KNOWLEDGE_TEXTS)
def test_knowledge_entries_have_no_em_dashes(entry_id: int):
    assert EM_DASH not in _KNOWLEDGE_TEXTS[entry_id]
