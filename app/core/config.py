import os
from typing import Literal, Self

from pydantic import Field, model_validator
from pydantic_ai.settings import ThinkingLevel
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        case_sensitive=False,
        # A failed model-level check would otherwise print part of the loaded values,
        # API keys included, into the startup error.
        hide_input_in_errors=True,
    )

    # OpenRouter: the one key the defaults need. Both LLM_MODEL and EMBEDDING_MODEL go
    # through it, and any model it lists is one LLM_MODEL change away.
    openrouter_api_key: str = ""

    # Direct provider keys, only for an LLM_MODEL or EMBEDDING_MODEL that names the
    # provider itself ("anthropic:...", "openai:...") instead of "openrouter:...".
    anthropic_api_key: str = ""
    openai_api_key: str = ""

    # LLM Provider (Pydantic AI model string, e.g. "openrouter:anthropic/claude-haiku-5.5").
    # OpenRouter names a model "<vendor>/<model>" with a dot in the version. Direct
    # providers: "anthropic:claude-haiku-5-5", and for OpenAI "openai-chat:" (Chat
    # Completions; since pydantic-ai 2 a bare "openai:" means the Responses API).
    llm_model: str = "openrouter:anthropic/claude-haiku-5.5"
    # Thinking before the reply: false (off), true (the model's default effort), or an
    # effort level ("low", "medium", "high"). Off by default, because thinking tokens count
    # toward MAX_RESPONSE_TOKENS: a model that thinks can use up the cap before it writes
    # a word of the reply. Raise MAX_RESPONSE_TOKENS when turning this on.
    llm_thinking: ThinkingLevel = False
    # Prompt caching: false (off), true (on, 5 minute lifetime), or a lifetime ("5m",
    # "1h"). It caches the tool definitions and the system prompt, which every request
    # repeats, and the conversation up to the latest message. It takes effect on Claude
    # models, through OpenRouter or direct. OpenAI models cache long prompts on their own.
    llm_prompt_cache: bool | Literal["5m", "1h"] = True

    # Embedding Provider (Pydantic AI embedder string). OpenAI's text-embedding-3-small
    # through OpenRouter: the same vectors as "openai:text-embedding-3-small".
    embedding_model: str = "openrouter:openai/text-embedding-3-small"
    embedding_dimensions: int = 1536

    # Vector Store Backend: "sqlite-vec" | "pgvector"
    vector_store: str = "sqlite-vec"

    # LangFuse (optional)
    langfuse_public_key: str | None = None
    langfuse_secret_key: str | None = None
    langfuse_base_url: str = "https://cloud.langfuse.com"

    # Logging
    log_level: str = "INFO"
    log_json: bool = True

    # Database
    database_url: str = "sqlite+aiosqlite:///./data/chatbot.db"

    # App
    app_name: str = "Website Chatbot"
    app_version: str = "0.1.0"

    # Persona (real defaults, so a missing env value never falls back to a placeholder).
    # The widget's greeting is its data-greeting attribute.
    persona_name: str = "John Doe"
    persona_role: str = "AI Engineer"

    # CORS
    allowed_origins: list[str] = ["http://localhost:3000", "http://localhost:8888"]
    allow_origin_regex: str | None = None

    # Rate Limiting
    rate_limit_enabled: bool = True
    rate_limit_default: str = "200/hour"
    rate_limit_stream: str = "6/minute;40/hour;100/day"
    rate_limit_conversation_create: str = "3/hour;10/day"

    # Cloudflare Turnstile on conversation-create. The check is on when the secret key is
    # set and off when it is empty. The site key is public: the widget reads it from
    # GET /api/config.
    turnstile_sitekey: str = ""
    turnstile_secret_key: str = ""

    # Security — Conversation Limits
    max_conversation_messages: int = 30
    # All visitors together, per UTC day. Counts every stored message, the visitor's and
    # the bot's, so 200 is about 100 replies.
    max_daily_messages: int = 200
    # Past messages the model gets with each new one: the visitor's and the twin's, two a
    # turn, so 10 is the last five turns. A past turn's searches are left out (LIVE-1).
    max_history_messages: int = 10
    max_response_tokens: int = 500
    # Knowledge entries each search returns to the model (the nearest by embedding distance).
    # Each one also adds a line to the reply's source list (SHOW-2).
    search_top_k: int = Field(default=3, ge=1)

    # Input validation
    max_input_length: int = 1000

    # Per-IP limits. Counts the visitor's messages only, per UTC day, so 15 is one full
    # conversation (max_conversation_messages counts both sides).
    max_daily_messages_per_ip: int = 15

    # Chats are never written to disk (D-3). A chat is kept in memory while it goes on, and
    # forgotten this many minutes after its last message, or at any restart.
    conversation_idle_minutes: int = Field(default=30, ge=1)

    # The reverse proxies in front of the app, each of which appends to X-Forwarded-For.
    # 0, no proxy, ignores the header: without a proxy any client can write it.
    trusted_proxy_count: int = Field(default=0, ge=0)
    # Take the visitor IP from Cloudflare's CF-Connecting-IP header. Any client can send
    # that header, so turn this on only where requests reach the app through the
    # Cloudflare tunnel and no other way.
    trust_cf_connecting_ip: bool = False

    @model_validator(mode="after")
    def _turnstile_keys_come_as_a_pair(self) -> Self:
        """Refuse to start with one Turnstile key and not the other.

        Only the secret key would block every new chat (the widget gets no site key to
        run the challenge with). Only the site key would leave the check off without
        any error.
        """
        if bool(self.turnstile_sitekey) != bool(self.turnstile_secret_key):
            present, missing = (
                ("TURNSTILE_SITEKEY", "TURNSTILE_SECRET_KEY")
                if self.turnstile_sitekey
                else ("TURNSTILE_SECRET_KEY", "TURNSTILE_SITEKEY")
            )
            msg = f"{present} is set but {missing} is empty. Set both keys, or leave both empty."
            raise ValueError(msg)
        return self


def missing_api_keys(config: Settings) -> list[tuple[str, str]]:
    """The models that name a provider whose key is empty, as (setting, key) pairs.

    Only the providers whose key Settings holds are checked. Any other provider ("ollama:",
    for one) needs no key here and is skipped. pydantic-settings fills the key fields from
    the real environment as well as from .env, so a key set either way is not missing.
    """
    keys = {
        "openrouter": ("OPENROUTER_API_KEY", config.openrouter_api_key),
        "anthropic": ("ANTHROPIC_API_KEY", config.anthropic_api_key),
        "openai": ("OPENAI_API_KEY", config.openai_api_key),
        "openai-chat": ("OPENAI_API_KEY", config.openai_api_key),
        "openai-responses": ("OPENAI_API_KEY", config.openai_api_key),
    }
    missing: list[tuple[str, str]] = []
    for setting, model in (
        ("LLM_MODEL", config.llm_model),
        ("EMBEDDING_MODEL", config.embedding_model),
    ):
        provider = model.partition(":")[0]
        if provider in keys and not keys[provider][1]:
            missing.append((setting, keys[provider][0]))
    return missing


settings = Settings()

# Export the API keys to os.environ so third-party SDKs (Anthropic, OpenAI, Pydantic AI)
# can find them. pydantic-settings reads .env into the model but does not set env vars.
if settings.openrouter_api_key:
    os.environ.setdefault("OPENROUTER_API_KEY", settings.openrouter_api_key)
if settings.anthropic_api_key:
    os.environ.setdefault("ANTHROPIC_API_KEY", settings.anthropic_api_key)
if settings.openai_api_key:
    os.environ.setdefault("OPENAI_API_KEY", settings.openai_api_key)
