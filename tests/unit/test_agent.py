"""Tests for the agent definition (what it is built with)."""

from app.agent.agent import chatbot_agent
from app.core.config import settings


def test_agent_sends_the_response_cap_the_thinking_and_the_cache_settings():
    """All come from Settings. The cap only bounds the reply while thinking is off. The
    cache setting is pydantic-ai's provider-neutral one, so it holds on OpenRouter and on
    a direct provider alike (test_prompt_cache.py checks the wire)."""
    assert chatbot_agent.model_settings == {
        "max_tokens": settings.max_response_tokens,
        "thinking": settings.llm_thinking,
        "cache": settings.llm_prompt_cache,
    }
