from datetime import datetime

from pydantic import BaseModel, Field


class MessageRequest(BaseModel):
    content: str = Field(..., min_length=1, max_length=1000)


class ConversationCreateRequest(BaseModel):
    # Cloudflare documents 2048 characters as the longest Turnstile token
    turnstile_token: str | None = Field(default=None, max_length=2048)


class WidgetConfigResponse(BaseModel):
    turnstile_sitekey: str | None


class ConversationResponse(BaseModel):
    id: str
    created_at: datetime
