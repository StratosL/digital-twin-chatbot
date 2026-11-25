"""Pydantic AI agent definition for the website chatbot."""

from collections.abc import Sequence

from pydantic_ai import Agent, RunContext
from pydantic_ai.agent import AgentModelSettings
from pydantic_ai.capabilities import AbstractCapability
from pydantic_ai.messages import ModelMessage, ModelRequest, ToolReturnPart, UserPromptPart
from pydantic_ai.settings import ModelSettings

from app.agent.deps import ChatbotDeps
from app.agent.prompts import SYSTEM_PROMPT
from app.agent.tools import search_knowledge_tool
from app.core.config import settings

SEARCH_TOOL = search_knowledge_tool.__name__


def searched_this_turn(messages: Sequence[ModelMessage]) -> bool:
    """Whether the search has returned since the visitor's latest message.

    Walks back from the end: a search result before the latest visitor message is from an
    earlier turn and does not count.
    """
    for message in reversed(messages):
        if not isinstance(message, ModelRequest):
            continue
        if any(isinstance(p, ToolReturnPart) and p.tool_name == SEARCH_TOOL for p in message.parts):
            return True
        if any(isinstance(p, UserPromptPart) for p in message.parts):
            return False
    return False


class SearchFirst(AbstractCapability[ChatbotDeps]):
    """Make the model search the knowledge base before it answers a visitor message.

    Left to the prompt, the model sometimes answered a follow-up from memory and said it had
    no specifics while the answer was the top search result (LIVE-1). So each request of a
    turn forces the search tool until the turn has a search result, and then leaves the model
    free to answer. Off while thinking is on: Claude cannot be made to call a tool while it
    thinks, and pydantic-ai would refuse the request.
    """

    def get_model_settings(self) -> AgentModelSettings[ChatbotDeps]:
        def per_request(ctx: RunContext[ChatbotDeps]) -> ModelSettings:
            if (ctx.model_settings or {}).get("thinking") or searched_this_turn(ctx.messages):
                return ModelSettings()
            return ModelSettings(tool_choice=[SEARCH_TOOL])

        return per_request


chatbot_agent = Agent(
    settings.llm_model,
    deps_type=ChatbotDeps,
    instructions=SYSTEM_PROMPT,
    tools=[search_knowledge_tool],
    capabilities=[SearchFirst()],
    model_settings=ModelSettings(
        max_tokens=settings.max_response_tokens,
        thinking=settings.llm_thinking,
        # Prompt caching, in pydantic-ai's provider-neutral form. It caches the tool
        # definitions and the system prompt (the same bytes on every request) and the
        # conversation so far, so the next request of the conversation reads it from the
        # cache. Each model places its own breakpoints: OpenRouter on the tools, the system
        # prompt and the latest message; Anthropic after the system prompt and with the
        # API's automatic breakpoint on the latest message.
        cache=settings.llm_prompt_cache,
    ),
    defer_model_check=True,
)
