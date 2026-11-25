"""Tests for the Turnstile server-side check. The HTTP client is a mock: Cloudflare is not called."""

import httpx
import pytest

from app.core.config import settings
from app.core.turnstile import SITEVERIFY_URL, verify_turnstile

SECRET = "test-secret"  # noqa: S105
TOKEN = "test-token"  # noqa: S105
VISITOR_IP = "203.0.113.7"


def _reply(status_code: int = 200, **kwargs) -> httpx.Response:
    return httpx.Response(status_code, request=httpx.Request("POST", SITEVERIFY_URL), **kwargs)


@pytest.fixture
def check_on(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "turnstile_secret_key", SECRET)


@pytest.mark.parametrize("token", [None, "", TOKEN])
async def test_check_is_off_without_a_secret_key(mock_http_client, token):
    assert await verify_turnstile(token, remoteip=VISITOR_IP, http_client=mock_http_client)
    mock_http_client.post.assert_not_called()


async def test_accepted_token_passes(mock_http_client, check_on):
    mock_http_client.post.return_value = _reply(json={"success": True})

    assert await verify_turnstile(TOKEN, remoteip=VISITOR_IP, http_client=mock_http_client)

    mock_http_client.post.assert_awaited_once()
    call = mock_http_client.post.await_args
    assert call.args == (SITEVERIFY_URL,)
    assert call.kwargs["json"] == {"secret": SECRET, "response": TOKEN, "remoteip": VISITOR_IP}


async def test_unknown_visitor_ip_is_left_out_of_the_request(mock_http_client, check_on):
    mock_http_client.post.return_value = _reply(json={"success": True})

    assert await verify_turnstile(TOKEN, remoteip=None, http_client=mock_http_client)

    assert mock_http_client.post.await_args.kwargs["json"] == {"secret": SECRET, "response": TOKEN}


async def test_rejected_token_fails(mock_http_client, check_on):
    mock_http_client.post.return_value = _reply(
        json={"success": False, "error-codes": ["timeout-or-duplicate"]}
    )

    assert not await verify_turnstile(TOKEN, remoteip=VISITOR_IP, http_client=mock_http_client)


@pytest.mark.parametrize("token", [None, ""])
async def test_missing_token_fails_without_a_request(mock_http_client, check_on, token):
    assert not await verify_turnstile(token, remoteip=VISITOR_IP, http_client=mock_http_client)
    mock_http_client.post.assert_not_called()


async def test_network_error_fails_closed(mock_http_client, check_on):
    mock_http_client.post.side_effect = httpx.ConnectError("unreachable")

    assert not await verify_turnstile(TOKEN, remoteip=VISITOR_IP, http_client=mock_http_client)


@pytest.mark.parametrize(
    "reply",
    [
        _reply(500, json={"success": True}),
        _reply(text="<html>not json</html>"),
        _reply(json={}),
        _reply(json={"success": "true"}),
    ],
    ids=["http_500", "not_json", "no_success_field", "success_not_a_boolean"],
)
async def test_unusable_reply_fails_closed(mock_http_client, check_on, reply):
    mock_http_client.post.return_value = reply

    assert not await verify_turnstile(TOKEN, remoteip=VISITOR_IP, http_client=mock_http_client)
