async def test_create_conversation(test_client):
    response = await test_client.post("/api/conversations")
    assert response.status_code == 201
    data = response.json()
    assert "id" in data
    assert "created_at" in data


async def test_the_per_ip_cap_counts_the_cloudflare_visitor_ip(
    test_client, chat_memory, monkeypatch
):
    """Behind the tunnel, the per-IP cap counts the visitor's IP, not a proxy hop's."""
    from app.core.config import settings

    monkeypatch.setattr(settings, "trust_cf_connecting_ip", True)
    headers = {"CF-Connecting-IP": "203.0.113.7", "X-Forwarded-For": "198.51.100.1"}

    conv_id = (await test_client.post("/api/conversations", headers=headers)).json()["id"]
    # A canned greeting counts like any other message, without a model call
    response = await test_client.post(
        f"/api/conversations/{conv_id}/messages/stream", json={"content": "hi"}, headers=headers
    )
    assert response.status_code == 200

    assert chat_memory.count_messages_by_ip_today("203.0.113.7") == 1
    assert chat_memory.count_messages_by_ip_today("198.51.100.1") == 0


async def test_no_endpoint_reads_a_chat_back(test_client):
    """Nothing is stored to read back (D-3): the old transcript endpoint is gone."""
    conv_id = (await test_client.post("/api/conversations")).json()["id"]
    await test_client.post(f"/api/conversations/{conv_id}/messages/stream", json={"content": "hi"})

    response = await test_client.get(f"/api/conversations/{conv_id}")
    assert response.status_code == 404


async def test_health_check(test_client):
    response = await test_client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"


async def test_health_check_under_the_api_prefix(test_client):
    """The widget asks {data-api-url}/health before it shows the chat."""
    response = await test_client.get("/api/health")
    assert response.status_code == 200
    assert response.json() == (await test_client.get("/health")).json()
    assert response.json()["database"] == "connected"


async def test_health_check_reports_a_database_error(test_client, monkeypatch):
    """The status stays "healthy" (the process is up), so the widget reads the database field."""
    import app.main as main

    class _BrokenEngine:
        def connect(self) -> None:
            raise RuntimeError("database unreachable")

    monkeypatch.setattr(main, "engine", _BrokenEngine())

    response = await test_client.get("/api/health")

    assert response.status_code == 200
    assert response.json()["database"] == "error"


async def test_http_requests_are_not_traced(test_client, monkeypatch):
    """With tracing set up (LangFuse on), a plain HTTP request sends no span.

    FastAPI traces every request once a tracer provider is set, health checks included.
    The traces are for the agent's runs only.
    """
    from opentelemetry.sdk.trace import TracerProvider
    from opentelemetry.sdk.trace.export import SimpleSpanProcessor
    from opentelemetry.sdk.trace.export.in_memory_span_exporter import InMemorySpanExporter

    exporter = InMemorySpanExporter()
    provider = TracerProvider()
    provider.add_span_processor(SimpleSpanProcessor(exporter))
    monkeypatch.setattr("opentelemetry.trace.get_tracer_provider", lambda: provider)

    response = await test_client.get("/health")

    assert response.status_code == 200
    assert exporter.get_finished_spans() == ()


async def test_cors_preflight(test_client):
    response = await test_client.options(
        "/api/conversations",
        headers={
            "Origin": "http://localhost:8888",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert response.status_code == 200
    assert "access-control-allow-origin" in response.headers


async def test_stream_message_returns_sse(test_client):
    from unittest.mock import patch

    from pydantic_ai.models.test import TestModel

    from app.agent.agent import chatbot_agent

    # Create a conversation first
    create_resp = await test_client.post("/api/conversations")
    conv_id = create_resp.json()["id"]

    with (
        chatbot_agent.override(model=TestModel()),
        patch(
            "app.agent.tools.search_knowledge.search_knowledge",
            return_value=[],
        ),
    ):
        response = await test_client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": "Hello"},
        )

    assert response.status_code == 200
    assert "text/event-stream" in response.headers.get("content-type", "")
    body = response.text
    assert "event: done" in body


async def test_stream_message_conversation_not_found(test_client):
    response = await test_client.post(
        "/api/conversations/nonexistent-id/messages/stream",
        json={"content": "Hello"},
    )
    assert response.status_code == 404


async def test_stream_message_rejects_long_input(test_client):
    """Messages exceeding max_input_length are rejected with 422."""
    create_resp = await test_client.post("/api/conversations")
    conv_id = create_resp.json()["id"]

    long_message = "a" * 1001
    response = await test_client.post(
        f"/api/conversations/{conv_id}/messages/stream",
        json={"content": long_message},
    )
    assert response.status_code == 422


async def test_stream_message_accepts_max_length_input(test_client):
    """Messages at exactly max_input_length are accepted."""
    from unittest.mock import patch

    from pydantic_ai.models.test import TestModel

    from app.agent.agent import chatbot_agent

    create_resp = await test_client.post("/api/conversations")
    conv_id = create_resp.json()["id"]

    max_message = "a" * 1000
    with (
        chatbot_agent.override(model=TestModel()),
        patch(
            "app.agent.tools.search_knowledge.search_knowledge",
            return_value=[],
        ),
    ):
        response = await test_client.post(
            f"/api/conversations/{conv_id}/messages/stream",
            json={"content": max_message},
        )
    assert response.status_code == 200


async def test_config_gives_the_widget_the_turnstile_site_key_only(test_client):
    """No retention period any more: nothing is kept long enough to need one (D-3)."""
    response = await test_client.get("/api/config")

    assert response.status_code == 200
    assert response.json() == {"turnstile_sitekey": None}
