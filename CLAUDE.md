# Digital Twin Chatbot

AI twin for a personal website, the open-source code behind the twin on stratoslouvaris.gr with a made-up sample persona, John Doe. Visitors chat with an agent that is openly the owner's AI twin and speaks in his first person (D-1), grounded in a small knowledge base. It never names or discusses his current employer (D-2). It stores nothing a visitor writes: live chats in RAM only, no IP or chat text in the logs (D-3). FastAPI + Pydantic AI + SSE streaming, embedded on a site as a floating chat bubble. The decision IDs cited in the code: `DECISIONS.md`.

## Commands

```bash
make dev          # Dev server with hot reload (localhost:8888)
make test         # pytest -x -v -m "not live"
make ci           # lint + format-check + type-check + scrub-corpus + test (gate for PRs)
make scrub-corpus # fail on a deny-listed term or a bad id in knowledge.json
make format       # ruff format + fix
make lint         # ruff check
make type-check   # mypy + pyright strict
```

## Architecture

```
POST /api/conversations/{id}/messages/stream
  → routes.py → ChatService.stream_response()
    → Pydantic AI Agent (run_stream_events, the whole run, tool calls included)
      → search_knowledge tool → Embedder → VectorStore KNN
    → SSE: tool_start | tool_result | text_delta | text_replace | sources | error | done
```

**Layers** (enforce strict boundaries):
- **Routes** (`chat/routes.py`) — HTTP concerns + rate limits only
- **Service** (`chat/service.py`) - Orchestration: deps, input/output guards, agent run, error handling, the live chat's history and counts
- **Memory** (`chat/memory.py`) - `ChatMemory`: live chats and today's caps in RAM only, forgotten after `CONVERSATION_IDLE_MINUTES` idle or a restart (D-3). Never write a chat to the database, a file, a log line or a span
- **Agent** (`agent/`) — Agent definition, `ChatbotDeps` dataclass, system prompt, tools
- **Core** (`core/`) — Config, DB/ORM, exceptions, logging, middleware, rate limiting, observability

**Key files:**
- `agent/prompts.py` — System prompt: the sample persona, tone, language handling (Greek/English), scope boundaries, exclusion rules
- `knowledge/data/knowledge.json` - the sample persona's Q&A entries (background, skills, experience, projects, education, blog, contact, personal, approach), all made up
- `chat/guards.py` - input guard (injection, task requests) and `scan_output` (canary token, deny list, code blocks, menus, vendor identity), run on the streamed text before it is sent
- `core/sensitive.py` - employer deny list (D-2), the one place the terms are spelled out; tests and `scripts/scrub_corpus.py` import them from it
- `core/turnstile.py` - Turnstile check on conversation-create, on only when both keys are set
- `core/config.py` — All settings via pydantic-settings from env vars / `.env`
- `core/database.py` - ORM models (`KnowledgeEntry`, `EmbeddingMetadata`: the knowledge base only, no chat table), engine, conditional sqlite-vec loading
- `agent/deps.py` — `ChatbotDeps` injected into tools via `RunContext[ChatbotDeps]` (carries `Embedder` + `VectorStore`)
- `knowledge/vectorstore.py` — `VectorStore` Protocol, `VectorEntry`, `SearchResult` data types
- `knowledge/stores/` — Store implementations: `SqliteVecStore`, `PgvectorStore`, factory function
- `knowledge/loader.py` - Startup loader: idempotent (re-embeds all only when the fingerprint changes: embedding model, dimensions, content hash, entry count)
- `knowledge/retriever.py` — Embed query → VectorStore KNN → results
- `static/chat-widget.js` — Web Component (Shadow DOM, zero deps)

## Conventions

- Python 3.12+, async-first — all I/O is async
- ruff: line-length 100, double quotes, isort with `app` first-party
- mypy strict + pyright strict — zero errors required
- Structured logging: `structlog.stdlib.get_logger("module.name")`, JSON output with correlation IDs
- All config via `Settings` class — never hardcode values
- Custom exception hierarchy: `AppError` → `NotFoundError` | `ValidationError` | `ExternalServiceError`
- SSE: always emit `done` in `finally` block, even on error
- SSE `text_replace` swaps the whole reply shown so far: a guard fallback, or empty when a tool call follows text (BUG-2)
- SSE `sources` (SHOW-2): once before `done`, the questions of the entries the turn's searches returned (`ChatbotDeps.sources`), deduped; never after a guard fallback, a canned reply or an error. The widget ignores it (not shown to visitors since 2026-11-25); the live red-team transcript reads it

## Testing

- `asyncio_mode = "auto"` — no `@pytest.mark.asyncio` needed
- In-memory SQLite per fixture — no file DB in tests
- `ALLOW_MODEL_REQUESTS = False` blocks real API calls; use `TestModel` for agent tests
- `override_agent` fixture swaps agent to `TestModel`
- To script replies (chunks, tool calls), use `chatbot_agent.override(model=FunctionModel(stream_function=...))` rather than patching `run_stream_events`, so the real stream path runs (see `tests/unit/test_reply_with_tool_call.py`)
- Mock `search_knowledge` retriever when testing service/tools (it hits the embedding API)
- `chat_memory` fixture: a fresh `ChatMemory`; build `ChatService(chat_memory, ...)` and read what a chat keeps from `chat_memory.get_conversation(id)`. `test_client` sets the same instance on `app.state.memory`
- The suite needs no API key and no `.env`; the autouse `turnstile_off` fixture empties both Turnstile keys whatever `.env` holds
- `live` marker = real model and embedding calls (red-team live layer); `make test`/`make ci` deselect it. Run: `RED_TEAM_LIVE=1 uv run pytest -m live -v`
- `tests/unit/` = mocked deps, `tests/integration/` = HTTP via ASGI transport
- `tests/integration/test_pgvector_store.py` runs only with `PGVECTOR_TEST_URL` set: a real PostgreSQL with pgvector, the drivers from `uv run --extra postgres` (CI job `pgvector`)

## Gotchas

- sqlite-vec requires raw connection unwrapping to load (see `database.py:_load_sqlite_extensions`) — only loaded when `DATABASE_URL` starts with `sqlite`
- sqlite-vec virtual tables don't support `INSERT OR REPLACE` — delete-then-insert for upserts
- Request logging middleware is pure ASGI (not `BaseHTTPMiddleware`) — required for SSE streaming
- Knowledge loader is idempotent — safe to restart without data duplication
- `vec_knowledge` is created once (`IF NOT EXISTS`) with `float[EMBEDDING_DIMENSIONS]`: a new dimension needs that table dropped; a new embedding model at the same size re-embeds by itself
- The system prompt goes as `instructions=` (`agent/agent.py`), sent with every request. `system_prompt=` is built only on a run with an empty history and then replayed from it, so a canned greeting and the history cut lost it (BUG-1)
- Every turn searches before it answers: the `SearchFirst` capability (`agent/agent.py`) forces `search_knowledge_tool` on each request until the current turn has a search result (earlier turns' searches don't count), and steps aside while `LLM_THINKING` is on (Claude can't be forced to call a tool while thinking). With one tool it goes out as `tool_choice: "required"`
- `MAX_HISTORY_MESSAGES` counts the messages the visitor and the twin exchanged (10 is five past turns): `_compact_history` (`chat/service.py`) sends each past turn as its prompt and final reply, its tool calls and results left out, when it loads the history (LIVE-1). The kept history (`LiveConversation.history`) is the window that was sent plus the latest turn in full
- Models go through OpenRouter by default (one key, `OPENROUTER_API_KEY`): `openrouter:<vendor>/<model>`, with a dot in the version (`anthropic/claude-haiku-5.5`, not `claude-haiku-5-5`). Caching is the provider-neutral `cache=` model setting, not `anthropic_cache*`/`openrouter_cache*`
- pydantic-ai 2 model strings: `openai:` is the Responses API, `openai-chat:` is Chat Completions, `google-gla:` is now `google:`
- `LLM_THINKING` tokens count toward `MAX_RESPONSE_TOKENS` (500): keep it off unless the cap is raised
- `TRUST_CF_CONNECTING_IP=true` only where nothing but cloudflared reaches the port; anyone else can fake the header
- Store nothing (D-3): the request log context carries the request id only (no IP, no user agent), the retriever logs no query, slowapi's logger is at ERROR (its warning names the IP), and LangFuse traces use `include_content=False`. `tests/integration/test_store_nothing.py` checks the logs; keep it passing when adding a log line
- `Settings` refuse unknown `.env` keys (`extra=forbid`): removing a setting breaks every `.env` that still sets it, the local one and the suite included
- ruff per-file ignores: tests skip `ANN`/`S101`/`ARG001`/`D`/`E731`; routes skip `B008`
