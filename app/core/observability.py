"""LangFuse observability via OpenTelemetry OTLP export."""

import base64

import structlog
from opentelemetry.trace import TracerProvider
from pydantic_ai import Agent
from pydantic_ai.models.instrumented import InstrumentationSettings

from app.core.config import settings

logger = structlog.stdlib.get_logger("observability")


def instrumentation_settings(
    tracer_provider: TracerProvider | None = None,
) -> InstrumentationSettings:
    """Traces without the chat text (D-3).

    No prompt, reply, tool argument or tool result goes into a span, so turning LangFuse on
    stores no chat there either. What is left: timings, tokens, the model and the tool names.
    """
    return InstrumentationSettings(tracer_provider=tracer_provider, include_content=False)


def otlp_headers(public_key: str, secret_key: str) -> dict[str, str]:
    """Headers for LangFuse's OTLP endpoint.

    `x-langfuse-ingestion-version: 4` puts the spans on LangFuse v4's real-time ingestion.
    Without it they take the legacy path and show up only after a delay of up to 10 minutes.
    """
    auth = base64.b64encode(f"{public_key}:{secret_key}".encode()).decode()
    return {"Authorization": f"Basic {auth}", "x-langfuse-ingestion-version": "4"}


def setup_observability() -> None:
    """Configure OpenTelemetry + LangFuse tracing. No-op if keys not configured."""
    if not settings.langfuse_public_key or not settings.langfuse_secret_key:
        logger.info("observability.setup_skipped", reason="LangFuse keys not configured")
        return

    try:
        from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
        from opentelemetry.sdk.trace import TracerProvider
        from opentelemetry.sdk.trace.export import BatchSpanProcessor
        from opentelemetry.trace import set_tracer_provider

        endpoint = f"{settings.langfuse_base_url}/api/public/otel"
        exporter = OTLPSpanExporter(
            endpoint=f"{endpoint}/v1/traces",
            headers=otlp_headers(settings.langfuse_public_key, settings.langfuse_secret_key),
        )

        provider = TracerProvider()
        provider.add_span_processor(BatchSpanProcessor(exporter))
        set_tracer_provider(provider)

        # Instrument all Pydantic AI agents, the chat text left out
        Agent.instrument_all(instrumentation_settings())

        logger.info("observability.setup_completed", endpoint=endpoint)

    except (ValueError, TypeError) as e:
        logger.error(
            "observability.setup_configuration_error",
            error=str(e),
            hint="Check LANGFUSE_PUBLIC_KEY, LANGFUSE_SECRET_KEY, and LANGFUSE_BASE_URL values",
        )
    except Exception:
        logger.warning("observability.setup_failed", exc_info=True)
