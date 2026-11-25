"""Tests for Settings defaults (what the app uses when an env value is missing)."""

from pathlib import Path

import pytest
from pydantic import ValidationError
from pydantic_ai.embeddings import infer_embedding_model
from pydantic_ai.embeddings.openai import OpenAIEmbeddingModel
from pydantic_ai.models import infer_model
from pydantic_ai.models.openrouter import OpenRouterModel

from app.core.config import Settings, missing_api_keys


def test_default_model_is_claude_haiku_5_5_through_openrouter(monkeypatch: pytest.MonkeyPatch):
    """The default model string, and what pydantic-ai makes of it.

    A provider prefix can change meaning between pydantic-ai versions ("openai:" did in
    2.0), so the string is resolved here, not only compared.
    """
    monkeypatch.delenv("LLM_MODEL", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")

    default = Settings(_env_file=None).llm_model
    model = infer_model(default)

    assert default == "openrouter:anthropic/claude-haiku-5.5"
    assert isinstance(model, OpenRouterModel)
    assert model.model_name == "anthropic/claude-haiku-5.5"


def test_env_example_starts_the_app_on_the_default_models(monkeypatch: pytest.MonkeyPatch):
    """A .env copied from .env.example loads (an unknown key in it is a startup error),
    names the same models as the code defaults, and carries no key."""
    for name in (
        "LLM_MODEL",
        "LLM_THINKING",
        "LLM_PROMPT_CACHE",
        "EMBEDDING_MODEL",
        "OPENROUTER_API_KEY",
        "ANTHROPIC_API_KEY",
        "OPENAI_API_KEY",
    ):
        monkeypatch.delenv(name, raising=False)

    example = Settings(_env_file=Path(__file__).parents[2] / ".env.example")
    defaults = Settings(_env_file=None)

    assert example.llm_model == defaults.llm_model
    assert example.embedding_model == defaults.embedding_model
    assert example.llm_thinking is defaults.llm_thinking
    assert example.llm_prompt_cache is defaults.llm_prompt_cache
    assert example.openrouter_api_key == ""
    assert example.anthropic_api_key == ""
    assert example.openai_api_key == ""


def test_embeddings_are_openais_small_model_through_openrouter(monkeypatch: pytest.MonkeyPatch):
    """The stored vectors come from this model. Another one would need a re-embed."""
    monkeypatch.delenv("EMBEDDING_MODEL", raising=False)
    monkeypatch.delenv("EMBEDDING_DIMENSIONS", raising=False)
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")

    defaults = Settings(_env_file=None)
    model = infer_embedding_model(defaults.embedding_model)

    assert defaults.embedding_model == "openrouter:openai/text-embedding-3-small"
    assert defaults.embedding_dimensions == 1536
    assert isinstance(model, OpenAIEmbeddingModel)
    assert model.model_name == "openai/text-embedding-3-small"
    assert model.system == "openrouter"


def test_thinking_is_off_by_default(monkeypatch: pytest.MonkeyPatch):
    """Thinking tokens count toward the response cap, so the default keeps thinking off."""
    monkeypatch.delenv("LLM_THINKING", raising=False)

    assert Settings(_env_file=None).llm_thinking is False


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("false", False), ("true", True), ("low", "low"), ("high", "high")],
)
def test_thinking_takes_on_off_or_an_effort_level(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool | str
):
    monkeypatch.setenv("LLM_THINKING", raw)

    value = Settings(_env_file=None).llm_thinking

    assert value == expected
    assert type(value) is type(expected)


def test_an_unknown_thinking_value_is_rejected(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("LLM_THINKING", "sometimes")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_prompt_caching_is_on_by_default(monkeypatch: pytest.MonkeyPatch):
    """On means the 5 minute cache: every request repeats the same tools and prompt."""
    monkeypatch.delenv("LLM_PROMPT_CACHE", raising=False)

    assert Settings(_env_file=None).llm_prompt_cache is True


@pytest.mark.parametrize(
    ("raw", "expected"),
    [("false", False), ("true", True), ("5m", "5m"), ("1h", "1h")],
)
def test_prompt_caching_takes_on_off_or_a_lifetime(
    monkeypatch: pytest.MonkeyPatch, raw: str, expected: bool | str
):
    monkeypatch.setenv("LLM_PROMPT_CACHE", raw)

    value = Settings(_env_file=None).llm_prompt_cache

    assert value == expected
    assert type(value) is type(expected)


def test_an_unknown_cache_lifetime_is_rejected(monkeypatch: pytest.MonkeyPatch):
    """The API takes 5m and 1h only."""
    monkeypatch.setenv("LLM_PROMPT_CACHE", "10m")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_persona_defaults_are_the_real_persona(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("PERSONA_NAME", raising=False)
    monkeypatch.delenv("PERSONA_ROLE", raising=False)

    defaults = Settings(_env_file=None)

    assert defaults.persona_name == "John Doe"
    assert defaults.persona_role == "AI Engineer"


def test_cf_connecting_ip_is_not_trusted_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TRUST_CF_CONNECTING_IP", raising=False)

    assert Settings(_env_file=None).trust_cf_connecting_ip is False


def test_no_reverse_proxy_is_trusted_by_default(monkeypatch: pytest.MonkeyPatch):
    """X-Forwarded-For is ignored unless proxies are configured (`make dev`, docker compose)."""
    monkeypatch.delenv("TRUSTED_PROXY_COUNT", raising=False)

    assert Settings(_env_file=None).trusted_proxy_count == 0


def test_a_negative_proxy_count_is_rejected(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TRUSTED_PROXY_COUNT", "-1")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_turnstile_check_is_off_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("TURNSTILE_SITEKEY", raising=False)
    monkeypatch.delenv("TURNSTILE_SECRET_KEY", raising=False)

    defaults = Settings(_env_file=None)

    assert defaults.turnstile_sitekey == ""
    assert defaults.turnstile_secret_key == ""


def test_both_turnstile_keys_are_accepted(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("TURNSTILE_SITEKEY", "site-key")
    monkeypatch.setenv("TURNSTILE_SECRET_KEY", "secret-key")

    configured = Settings(_env_file=None)

    assert configured.turnstile_sitekey == "site-key"
    assert configured.turnstile_secret_key == "secret-key"  # noqa: S105


@pytest.mark.parametrize(
    ("present", "missing"),
    [
        ("TURNSTILE_SITEKEY", "TURNSTILE_SECRET_KEY"),
        ("TURNSTILE_SECRET_KEY", "TURNSTILE_SITEKEY"),
    ],
)
def test_one_turnstile_key_without_the_other_is_rejected(
    monkeypatch: pytest.MonkeyPatch, present: str, missing: str
):
    monkeypatch.setenv(present, "the-key-value")
    monkeypatch.setenv(missing, "")

    with pytest.raises(ValidationError) as excinfo:
        Settings(_env_file=None)

    message = str(excinfo.value)
    assert f"{present} is set but {missing} is empty" in message
    # The startup error must name the variables, never print what they hold.
    assert "the-key-value" not in message


def test_an_idle_chat_is_forgotten_after_30_minutes_by_default(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("CONVERSATION_IDLE_MINUTES", raising=False)

    assert Settings(_env_file=None).conversation_idle_minutes == 30


@pytest.mark.parametrize("minutes", ["0", "-1"])
def test_an_idle_time_under_one_minute_is_rejected(monkeypatch: pytest.MonkeyPatch, minutes: str):
    """Zero or less would forget every chat before its second message."""
    monkeypatch.setenv("CONVERSATION_IDLE_MINUTES", minutes)

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


def test_the_old_retention_setting_in_a_dotenv_file_stops_the_start(tmp_path):
    """Settings refuse unknown keys in .env, so a deploy .env still carrying the removed
    CONVERSATION_RETENTION_DAYS fails loudly instead of starting with a stale setting."""
    env_file = tmp_path / ".env"
    env_file.write_text("CONVERSATION_RETENTION_DAYS=30\n")

    with pytest.raises(ValidationError, match="conversation_retention_days"):
        Settings(_env_file=env_file)


def test_daily_caps_are_the_owners_numbers(monkeypatch: pytest.MonkeyPatch):
    """200 messages a day in all, 15 visitor messages a day per IP (SEC-5), in the code
    defaults and in .env.example alike."""
    monkeypatch.delenv("MAX_DAILY_MESSAGES", raising=False)
    monkeypatch.delenv("MAX_DAILY_MESSAGES_PER_IP", raising=False)

    defaults = Settings(_env_file=None)
    example = Settings(_env_file=Path(__file__).parents[2] / ".env.example")

    assert defaults.max_daily_messages == example.max_daily_messages == 200
    assert defaults.max_daily_messages_per_ip == example.max_daily_messages_per_ip == 15


def test_a_search_returns_three_entries_by_default(monkeypatch: pytest.MonkeyPatch):
    """The number every search used before it was a setting, in the code and .env.example."""
    monkeypatch.delenv("SEARCH_TOP_K", raising=False)

    defaults = Settings(_env_file=None)
    example = Settings(_env_file=Path(__file__).parents[2] / ".env.example")

    assert defaults.search_top_k == example.search_top_k == 3


def test_a_search_for_no_entries_is_rejected(monkeypatch: pytest.MonkeyPatch):
    """Zero would leave the model nothing to answer from on every turn."""
    monkeypatch.setenv("SEARCH_TOP_K", "0")

    with pytest.raises(ValidationError):
        Settings(_env_file=None)


_MODEL_ENV = (
    "LLM_MODEL",
    "EMBEDDING_MODEL",
    "OPENROUTER_API_KEY",
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
)


@pytest.fixture
def no_model_env(monkeypatch: pytest.MonkeyPatch):
    """No model and no key in the environment (importing app.core.config exports a local
    .env's keys into it)."""
    for name in _MODEL_ENV:
        monkeypatch.delenv(name, raising=False)


def test_the_default_models_without_the_openrouter_key_are_reported(no_model_env):
    """The startup warning's input: both default models need the one OpenRouter key."""
    assert missing_api_keys(Settings(_env_file=None)) == [
        ("LLM_MODEL", "OPENROUTER_API_KEY"),
        ("EMBEDDING_MODEL", "OPENROUTER_API_KEY"),
    ]


def test_a_key_set_only_in_the_environment_is_not_missing(
    no_model_env, monkeypatch: pytest.MonkeyPatch
):
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")

    assert missing_api_keys(Settings(_env_file=None)) == []


def test_a_key_set_only_in_the_env_file_is_not_missing(no_model_env, tmp_path: Path):
    env_file = tmp_path / ".env"
    env_file.write_text("OPENROUTER_API_KEY=not-a-real-key\n")

    assert missing_api_keys(Settings(_env_file=env_file)) == []


@pytest.mark.parametrize(
    ("model", "key"),
    [
        ("anthropic:claude-haiku-5-5", "ANTHROPIC_API_KEY"),
        ("openai:gpt-5.4-mini", "OPENAI_API_KEY"),
        ("openai-chat:gpt-5.4-mini", "OPENAI_API_KEY"),
        ("openai-responses:gpt-5.4-mini", "OPENAI_API_KEY"),
    ],
)
def test_a_direct_provider_is_checked_against_its_own_key(
    no_model_env, monkeypatch: pytest.MonkeyPatch, model: str, key: str
):
    """The OpenRouter key does not cover a model that names the provider itself."""
    monkeypatch.setenv("LLM_MODEL", model)
    monkeypatch.setenv("OPENROUTER_API_KEY", "not-a-real-key")

    assert missing_api_keys(Settings(_env_file=None)) == [("LLM_MODEL", key)]

    monkeypatch.setenv(key, "not-a-real-key")

    assert missing_api_keys(Settings(_env_file=None)) == []


def test_a_provider_without_a_key_in_settings_is_not_reported(
    no_model_env, monkeypatch: pytest.MonkeyPatch
):
    """Ollama runs locally and takes no key, and Settings holds none for it."""
    monkeypatch.setenv("LLM_MODEL", "ollama:llama3")
    monkeypatch.setenv("EMBEDDING_MODEL", "ollama:nomic-embed-text")

    assert missing_api_keys(Settings(_env_file=None)) == []
