from fastapi import APIRouter, HTTPException, Request
from sse_starlette import EventSourceResponse

from app.chat.schemas import (
    ConversationCreateRequest,
    ConversationResponse,
    MessageRequest,
    WidgetConfigResponse,
)
from app.chat.service import ChatService
from app.core.config import settings
from app.core.rate_limit import get_client_ip, limiter
from app.core.turnstile import verify_turnstile

router = APIRouter(prefix="/api", tags=["chat"])


def _service(request: Request) -> ChatService:
    state = request.app.state
    return ChatService(state.memory, state.http_client, state.embedder, state.store)


@router.get("/config", response_model=WidgetConfigResponse)
async def get_widget_config() -> WidgetConfigResponse:
    """Public settings the widget needs: the Turnstile site key while the check is on."""
    sitekey = settings.turnstile_sitekey if settings.turnstile_secret_key else ""
    return WidgetConfigResponse(turnstile_sitekey=sitekey or None)


@router.post("/conversations", status_code=201, response_model=ConversationResponse)
@limiter.limit(settings.rate_limit_conversation_create)  # pyright: ignore[reportUnknownMemberType, reportUntypedFunctionDecorator]
async def create_conversation(
    request: Request,
    body: ConversationCreateRequest | None = None,
) -> ConversationResponse:
    """Create a new conversation."""
    token = body.turnstile_token if body else None
    if not await verify_turnstile(
        token, remoteip=get_client_ip(request), http_client=request.app.state.http_client
    ):
        raise HTTPException(status_code=403, detail="challenge_failed")
    data = _service(request).create_conversation()
    return ConversationResponse(**data)  # type: ignore[arg-type]


@router.post("/conversations/{conversation_id}/messages/stream")
@limiter.limit(settings.rate_limit_stream)  # pyright: ignore[reportUnknownMemberType, reportUntypedFunctionDecorator]
async def stream_message(
    conversation_id: str,
    body: MessageRequest,
    request: Request,
) -> EventSourceResponse:
    """Stream an agent response via SSE."""
    service = _service(request)
    service.verify_conversation(conversation_id)
    return EventSourceResponse(
        service.stream_response(conversation_id, body.content, client_ip=get_client_ip(request)),
        media_type="text/event-stream",
        send_timeout=30,
    )
