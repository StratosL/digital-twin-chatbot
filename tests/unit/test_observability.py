"""LangFuse traces carry no chat text (D-3): checked at the span exporter, with a real run."""

import base64
import json

from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import SimpleSpanProcessor
from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter
from pydantic_ai import Agent
from pydantic_ai.messages import (
    ModelMessage,
    ModelRequest,
    ModelResponse,
    TextPart,
    ToolCallPart,
    ToolReturnPart,
)
from pydantic_ai.models.function import AgentInfo, FunctionModel
from pydantic_ai.models.instrumented import InstrumentationSettings

from app.agent.agent import chatbot_agent
from app.core.observability import instrumentation_settings, otlp_headers

MESSAGE = "My name is Zorblax and my favourite fruit is the plum."
QUERY = "Zorblax plum projects"
REPLY = "Plumtastic question, Zorblax. I build agentic systems."


def _answer(messages: list[ModelMessage], _info: AgentInfo) -> ModelResponse:
    """Search first, then reply: the run has a prompt, a tool call, a tool result and a reply."""
    searched = any(
        isinstance(part, ToolReturnPart)
        for message in messages
        if isinstance(message, ModelRequest)
        for part in message.parts
    )
    if searched:
        return ModelResponse(parts=[TextPart(content=REPLY)])
    return ModelResponse(parts=[ToolCallPart("search_knowledge_tool", {"query": QUERY})])


async def _traced_text(chatbot_deps, settings: InstrumentationSettings, exporter) -> str:
    """Every span's name, attributes and events from one run, as lower-case text."""
    Agent.instrument_all(settings)
    try:
        with chatbot_agent.override(model=FunctionModel(function=_answer)):
            result = await chatbot_agent.run(MESSAGE, deps=chatbot_deps)
    finally:
        Agent.instrument_all(False)
    assert result.output == REPLY
    spans = exporter.get_finished_spans()
    assert spans, "the run made no spans: the check below would prove nothing"
    return json.dumps(
        [
            {
                "name": span.name,
                "attributes": dict(span.attributes or {}),
                "events": [dict(event.attributes or {}) for event in span.events],
            }
            for span in spans
        ],
        default=str,
    ).lower()


def _provider() -> tuple[TracerProvider, InMemorySpanExporter]:
    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    return provider, exporter


async def test_the_traces_carry_no_chat_text(chatbot_deps):
    provider, exporter = _provider()
    traced = await _traced_text(chatbot_deps, instrumentation_settings(provider), exporter)

    for kept_out in ("zorblax", "plum"):
        assert kept_out not in traced, f"{kept_out!r} is in a span"
    # Still useful: the run and the tool call are there, by name
    assert "search_knowledge_tool" in traced


async def test_with_content_on_the_same_run_would_trace_the_chat(chatbot_deps):
    """The check above can fail: pydantic-ai's default puts the message into the spans."""
    provider, exporter = _provider()
    traced = await _traced_text(
        chatbot_deps, InstrumentationSettings(tracer_provider=provider), exporter
    )

    assert "zorblax" in traced


def test_otlp_headers_ask_for_v4_ingestion():
    """Without the version header LangFuse holds the spans back up to 10 minutes."""
    headers = otlp_headers("pk-lf-test", "sk-lf-test")

    assert headers["x-langfuse-ingestion-version"] == "4"
    assert (
        headers["Authorization"] == "Basic " + base64.b64encode(b"pk-lf-test:sk-lf-test").decode()
    )
