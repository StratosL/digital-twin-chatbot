"""Tests for the visitor IP: get_client_ip (rate limits, caps, Turnstile), and the request log
that leaves it out (D-3)."""

import pytest
import structlog
from starlette.requests import Request

from app.core.config import settings
from app.core.middleware import RequestLoggingMiddleware
from app.core.rate_limit import get_client_ip

VISITOR_IP = "203.0.113.7"
FORWARDED_IP = "198.51.100.1"
SOCKET_IP = "10.0.0.9"


def _scope(headers: dict[str, str]) -> dict[str, object]:
    return {
        "type": "http",
        "method": "GET",
        "scheme": "http",
        "server": ("test", 80),
        "path": "/health",
        "query_string": b"",
        "headers": [(name.lower().encode(), value.encode()) for name, value in headers.items()],
        "client": (SOCKET_IP, 1234),
    }


def _request(headers: dict[str, str]) -> Request:
    return Request(_scope(headers))


def test_cf_header_is_ignored_by_default(monkeypatch: pytest.MonkeyPatch):
    """Off by default: a client that reaches the app directly cannot pick its own IP."""
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", False)

    assert get_client_ip(_request({"CF-Connecting-IP": VISITOR_IP})) == SOCKET_IP


def test_cf_header_is_ignored_by_default_with_forwarded_for(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", False)
    monkeypatch.setattr(settings, "trusted_proxy_count", 1)
    request = _request({"CF-Connecting-IP": VISITOR_IP, "X-Forwarded-For": FORWARDED_IP})

    assert get_client_ip(request) == FORWARDED_IP


def test_cf_header_wins_when_trusted(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", True)
    request = _request({"CF-Connecting-IP": f" {VISITOR_IP} ", "X-Forwarded-For": FORWARDED_IP})

    assert get_client_ip(request) == VISITOR_IP


@pytest.mark.parametrize("headers", [{}, {"CF-Connecting-IP": "  "}])
def test_missing_cf_header_falls_back_when_trusted(
    monkeypatch: pytest.MonkeyPatch, headers: dict[str, str]
):
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", True)
    monkeypatch.setattr(settings, "trusted_proxy_count", 1)

    assert get_client_ip(_request({**headers, "X-Forwarded-For": FORWARDED_IP})) == FORWARDED_IP
    assert get_client_ip(_request(headers)) == SOCKET_IP


def test_forwarded_for_is_ignored_without_a_proxy(monkeypatch: pytest.MonkeyPatch):
    """No proxy, the default: the header is the client's own, so it cannot pick its IP."""
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", False)
    monkeypatch.setattr(settings, "trusted_proxy_count", 0)

    for claimed in (FORWARDED_IP, VISITOR_IP):
        assert get_client_ip(_request({"X-Forwarded-For": claimed})) == SOCKET_IP


def test_forwarded_for_behind_two_proxies_takes_the_second_entry_from_the_right(
    monkeypatch: pytest.MonkeyPatch,
):
    """Each proxy appends the address it saw. What is left of those, the client wrote."""
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", False)
    monkeypatch.setattr(settings, "trusted_proxy_count", 2)
    forwarded = f"192.0.2.66, {VISITOR_IP}, {FORWARDED_IP}"

    assert get_client_ip(_request({"X-Forwarded-For": forwarded})) == VISITOR_IP


@pytest.mark.parametrize("trusted", [True, False])
async def test_the_request_log_context_carries_no_ip(
    monkeypatch: pytest.MonkeyPatch, trusted: bool
):
    """Every log line of a request gets this context, so no IP may be in it."""
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", trusted)
    bound: dict[str, object] = {}

    async def inner(scope, receive, send):
        bound.update(structlog.contextvars.get_contextvars())

    async def receive():
        return {"type": "http.request", "body": b"", "more_body": False}

    async def send(message):
        return None

    scope = _scope({"CF-Connecting-IP": VISITOR_IP, "X-Forwarded-For": FORWARDED_IP})
    await RequestLoggingMiddleware(inner)(scope, receive, send)

    assert set(bound) == {"request_id"}
    assert not {VISITOR_IP, FORWARDED_IP, SOCKET_IP} & {str(value) for value in bound.values()}
