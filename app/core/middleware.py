import time
import uuid

import structlog
from starlette.types import ASGIApp, Message, Receive, Scope, Send

logger = structlog.stdlib.get_logger("request")


class RequestLoggingMiddleware:
    """Assign correlation ID and log HTTP request lifecycle.

    Implemented as a pure ASGI middleware (not BaseHTTPMiddleware) to avoid
    response body buffering that breaks SSE streaming.

    The log line has no visitor IP and no user agent (D-3): the method, the path, the status
    and the duration. The path holds a conversation id at most, a random one that nothing
    links to a visitor once the chat is forgotten.
    """

    def __init__(self, app: ASGIApp) -> None:
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        from starlette.requests import Request

        request = Request(scope, receive)
        structlog.contextvars.clear_contextvars()

        request_id = request.headers.get("X-Request-ID", str(uuid.uuid4()))
        structlog.contextvars.bind_contextvars(request_id=request_id)

        start = time.perf_counter_ns()
        status_code = 500

        async def send_wrapper(message: Message) -> None:
            nonlocal status_code
            if message["type"] == "http.response.start":
                status_code = message["status"]
                # Inject X-Request-ID header
                headers = list(message.get("headers", []))
                headers.append((b"x-request-id", request_id.encode()))
                message["headers"] = headers
            await send(message)

        try:
            await self.app(scope, receive, send_wrapper)
        except Exception:
            logger.exception("request.unhandled_exception")
            raise
        finally:
            duration_ms = (time.perf_counter_ns() - start) / 1_000_000
            logger.info(
                "request.http_completed",
                method=request.method,
                path=str(request.url.path),
                status_code=status_code,
                duration_ms=round(duration_ms, 2),
            )
