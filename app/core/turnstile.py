"""Cloudflare Turnstile: server-side check of the token the widget sends."""

from typing import Any

import httpx
import structlog

from app.core.config import settings

logger = structlog.stdlib.get_logger("turnstile")

SITEVERIFY_URL = "https://challenges.cloudflare.com/turnstile/v0/siteverify"
SITEVERIFY_TIMEOUT_SECONDS = 10.0


async def verify_turnstile(
    token: str | None, *, remoteip: str | None, http_client: httpx.AsyncClient
) -> bool:
    """Return True when the visitor may pass the bot check.

    With no secret key configured the check is off and every request passes, so local
    dev, the demo page and the test suite need no Cloudflare account. With a secret key
    it fails closed: a missing token, a token Cloudflare rejects and a failed call to
    Cloudflare all return False.
    """
    if not settings.turnstile_secret_key:
        return True
    if not token:
        logger.warning("turnstile.token_missing")
        return False

    payload = {"secret": settings.turnstile_secret_key, "response": token}
    if remoteip:
        payload["remoteip"] = remoteip

    try:
        response = await http_client.post(
            SITEVERIFY_URL, json=payload, timeout=SITEVERIFY_TIMEOUT_SECONDS
        )
        response.raise_for_status()
        result: dict[str, Any] = response.json()
    except (httpx.HTTPError, ValueError) as exc:
        logger.error("turnstile.verify_failed", error=str(exc))
        return False

    if result.get("success") is not True:
        logger.warning("turnstile.token_rejected", error_codes=result.get("error-codes"))
        return False
    return True
