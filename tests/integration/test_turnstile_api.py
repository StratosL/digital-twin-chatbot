"""The Turnstile gate on POST /api/conversations and the site key in GET /api/config.

Cloudflare is not called: verify_turnstile is patched where the route imports it, or the
shared HTTP client's post is a mock.
"""

from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.core.config import settings
from app.core.turnstile import SITEVERIFY_URL
from app.main import app

SECRET = "test-secret"  # noqa: S105
SITEKEY = "test-site-key"


@pytest.mark.parametrize("body", [None, {}, {"turnstile_token": "anything"}])
async def test_create_conversation_needs_no_token_while_the_check_is_off(test_client, body):
    response = await test_client.post("/api/conversations", json=body)

    assert response.status_code == 201


@pytest.mark.parametrize("body", [None, {}, {"turnstile_token": "rejected"}])
async def test_create_conversation_is_blocked_when_the_check_fails(test_client, body):
    with patch("app.chat.routes.verify_turnstile", AsyncMock(return_value=False)):
        response = await test_client.post("/api/conversations", json=body)

    assert response.status_code == 403
    assert response.json() == {"detail": "challenge_failed"}


async def test_create_conversation_hands_the_token_and_visitor_ip_to_the_check(
    test_client, monkeypatch
):
    monkeypatch.setattr(settings, "trust_cf_connecting_ip", True)
    verify = AsyncMock(return_value=True)

    with patch("app.chat.routes.verify_turnstile", verify):
        response = await test_client.post(
            "/api/conversations",
            json={"turnstile_token": "token-from-widget"},
            headers={"CF-Connecting-IP": "203.0.113.7"},
        )

    assert response.status_code == 201
    verify.assert_awaited_once()
    assert verify.await_args.args == ("token-from-widget",)
    assert verify.await_args.kwargs["remoteip"] == "203.0.113.7"


async def test_missing_token_is_blocked_without_a_call_to_cloudflare(test_client, monkeypatch):
    monkeypatch.setattr(settings, "turnstile_secret_key", SECRET)

    with patch.object(app.state.http_client, "post", AsyncMock()) as post:
        response = await test_client.post("/api/conversations")

    assert response.status_code == 403
    post.assert_not_called()


@pytest.mark.parametrize(("accepted", "status_code"), [(True, 201), (False, 403)])
async def test_token_is_checked_against_the_siteverify_reply(
    test_client, monkeypatch, accepted, status_code
):
    monkeypatch.setattr(settings, "turnstile_secret_key", SECRET)
    reply = httpx.Response(
        200, json={"success": accepted}, request=httpx.Request("POST", SITEVERIFY_URL)
    )

    with patch.object(app.state.http_client, "post", AsyncMock(return_value=reply)) as post:
        response = await test_client.post("/api/conversations", json={"turnstile_token": "token"})

    assert response.status_code == status_code
    post.assert_awaited_once()


async def test_oversized_token_is_rejected(test_client):
    response = await test_client.post("/api/conversations", json={"turnstile_token": "a" * 2049})

    assert response.status_code == 422


async def test_config_has_no_site_key_while_the_check_is_off(test_client, monkeypatch):
    """A site key alone does not turn the widget's challenge on: the secret key decides."""
    monkeypatch.setattr(settings, "turnstile_sitekey", SITEKEY)

    response = await test_client.get("/api/config")

    assert response.status_code == 200
    assert response.json()["turnstile_sitekey"] is None


async def test_config_gives_the_widget_the_site_key_while_the_check_is_on(test_client, monkeypatch):
    monkeypatch.setattr(settings, "turnstile_sitekey", SITEKEY)
    monkeypatch.setattr(settings, "turnstile_secret_key", SECRET)

    response = await test_client.get("/api/config")

    assert response.json()["turnstile_sitekey"] == SITEKEY
    assert SECRET not in response.text
