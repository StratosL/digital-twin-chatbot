"""Rate limiting configuration using SlowAPI."""

from slowapi import Limiter
from starlette.requests import Request

from app.core.config import settings


def get_client_ip(request: Request) -> str:
    """The visitor IP, for the rate limits, the per-IP cap and the Turnstile check.

    Behind the Cloudflare tunnel (trust_cf_connecting_ip=True) the visitor IP is the
    CF-Connecting-IP header, which Cloudflare sets on every request it forwards. It is
    read only when that setting is on, because any client that can reach the app
    directly can send the header itself.

    X-Forwarded-For is read only behind trusted_proxy_count reverse proxies. Each one
    appends the address it got the request from, so the visitor is the Nth entry from the
    right, and whatever is left of it the client wrote. With no proxy (0, the default) the
    whole header is the client's, and trusting it would give each request a new IP.
    """
    if settings.trust_cf_connecting_ip:
        cf_ip = request.headers.get("CF-Connecting-IP", "").strip()
        if cf_ip:
            return cf_ip
    forwarded = request.headers.get("X-Forwarded-For", "")
    if forwarded and settings.trusted_proxy_count > 0:
        ips = [ip.strip() for ip in forwarded.split(",")]
        idx = max(0, len(ips) - settings.trusted_proxy_count)
        return ips[idx]
    if request.client and request.client.host:
        return request.client.host
    return "127.0.0.1"


limiter = Limiter(
    key_func=get_client_ip,
    enabled=settings.rate_limit_enabled,
    default_limits=[settings.rate_limit_default],
)
