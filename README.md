# Digital Twin Chatbot

An AI twin for a personal website: visitors chat with an agent that says openly it is your AI
twin, speaks about your work in your first person, and answers from a knowledge base you write.
FastAPI, Pydantic AI, retrieval over sqlite-vec, replies streamed over SSE, and a chat widget
you embed with one script tag.

This is the code behind the twin on [stratoslouvaris.gr](https://stratoslouvaris.gr). It ships
with a sample persona instead of the real one: **John Doe is made up**, and so is everything in
`app/knowledge/data/knowledge.json`, the deny list and the prompt. The engine is the same.

## What's worth reading

- **Guarding a reply while it streams.** Every chunk is checked against the text so far
  before it is sent (`app/chat/service.py`, `app/chat/guards.py`). A blocked term split
  across two chunks is still caught. A blocked term at the very end of a chunk is held back
  until the next chunk shows whether it is a whole word or the start of a harmless longer one
  ("Init" vs "Initializer", `app/core/sensitive.py`). On a hit, the reply shown so far is
  swapped for a fallback line with a `text_replace` event.
- **Search on every turn.** Asked in the prompt to search first, the model sometimes answered
  follow-ups from memory. `SearchFirst` (`app/agent/agent.py`) forces the search tool on each
  request until the current turn has a result, then leaves the model free to answer.
- **A history of what was said.** Past turns go to the model as the visitor's message and the
  twin's reply only, without their tool calls and results (`_compact_history` in
  `app/chat/service.py`), so ten messages of history are five real turns.
- **Stores nothing.** Live chats are kept in memory and forgotten after 30 idle minutes or a
  restart (`app/chat/memory.py`). No IP, user agent or chat text reaches the logs, and
  `tests/integration/test_store_nothing.py` checks it.
- **A red-team suite in two layers.** 23 attacks (identity, the employer, prompt extraction,
  escalation past the history cut). Offline they run in CI against a scripted model; live,
  on demand, against the real one (`tests/integration/red_team.py`).
- **A widget that never hurts the host page.** A Web Component in Shadow DOM with no
  dependencies (`app/static/chat-widget.js`). It loads `async`, makes no request until the
  page has loaded and the browser is idle, and stays hidden when the backend is down.

Why each of these exists, and what broke before it did: [DECISIONS.md](DECISIONS.md).

## Quick start

Requires Python 3.12+ and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
cp .env.example .env    # set OPENROUTER_API_KEY
make dev                # http://localhost:8888
```

One OpenRouter key serves both the replies (Claude Haiku 5.5 by default) and the embeddings
(`text-embedding-3-small`). Any model OpenRouter lists is one setting away, and Pydantic AI can
call a provider directly too (`anthropic:`, `openai-chat:`, `google:`, `ollama:`). See
`.env.example` for every setting.

## Make it yours

The persona lives in a few files. Every place it shows up is a `John` you can grep for
(`grep -rn John app tests`).

| File | What to change |
|------|----------------|
| `app/knowledge/data/knowledge.json` | Your facts, as Q&A entries in the first person |
| `app/agent/prompts.py` | The system prompt, the employer line (English and Greek) and the canary token |
| `app/core/sensitive.py` | The terms the twin must never write: your employer, its group, your team |
| `app/chat/service.py`, `app/chat/guards.py` | The canned greetings, refusals and fallback lines |
| `.env` | `PERSONA_NAME`, `PERSONA_ROLE`, `ALLOWED_ORIGINS` |

Then run `make ci`: the corpus scrubber fails if a knowledge entry contains a deny-listed term,
the tests fail on an em dash in any canned line or entry, and the employer lines must pass the
output guard they are there to satisfy. The second language is
Greek because the original twin is bilingual; the Greek greetings and the Greek employer line
show where to put yours.

## Architecture

```
POST /api/conversations/{id}/messages/stream
  → routes.py → ChatService.stream_response()
    → Pydantic AI Agent (run_stream_events, the whole run, tool calls included)
      → search_knowledge tool → Embedder → VectorStore KNN
    → SSE: tool_start | tool_result | text_delta | text_replace | sources | error | done
```

```
app/
  agent/          # Agent, system prompt, tools, dependencies
  chat/           # Routes, service, live chats in memory, input and output guards
  core/           # Config, database, logging, middleware, rate limits, Turnstile, deny list
  knowledge/      # Loader, retriever, vector stores (sqlite-vec, pgvector), knowledge.json
  static/         # Chat widget and demo page
scripts/          # Corpus scrubber (make ci)
tests/            # unit/ (mocked), integration/ (HTTP via ASGI), e2e/ (browser)
```

`done` always comes last, even after an error. `text_replace` replaces the whole reply shown so
far: with a guard's fallback line, or with nothing when the model calls the search after it has
started to write. `sources` lists the questions of the entries the turn's searches returned; the
widget ignores it.

On startup the loader embeds `knowledge.json` into the vector store, and only re-embeds when the
content, the embedding model or the dimensions change.

## API

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/config` | Public widget settings (the Turnstile site key while the bot check is on) |
| `POST` | `/api/conversations` | Create a conversation (body `{"turnstile_token": "..."}` while the check is on) |
| `POST` | `/api/conversations/{id}/messages/stream` | Stream a reply (SSE) |
| `GET` | `/health`, `/api/health` | Health check with database status |

## Embedding the widget

```html
<script async src="https://chat.example.com/static/chat-widget.js"
  data-api-url="https://chat.example.com/api"
  data-persona-name="John"
  data-accent-color="#1e3a8a"></script>
```

Keep `async`, not `defer`: a deferred script holds up `DOMContentLoaded` until it arrives, so a
slow backend would hold up the whole page. Optional attributes: `data-greeting`,
`data-privacy-url` and `data-case-study-url` (links in the notice under the input).

Any element with `data-chat-open` opens the chat on click. Give it the `hidden` attribute: the
widget removes it once `/api/health` answers, so the button stays hidden while the backend is
down. If your theme sets `display` on the element, add
`[data-chat-open][hidden] { display: none !important; }`.

## Deploying

`docker compose up -d` builds and runs it on port 8888, with the SQLite file (the knowledge base
and its embeddings, never a chat) in a volume. The container log is capped at three 10 MB files.

For a public deploy:

- **CORS:** set `ALLOWED_ORIGINS` to your site's origins.
- **Behind a reverse proxy:** set `TRUSTED_PROXY_COUNT` to the number of proxies in front of
  the app, so the rate limits and caps key on the visitor IP in `X-Forwarded-For`. The
  default, 0, ignores that header, since without a proxy any client can write it.
- **Bot check:** set `TURNSTILE_SITEKEY` and `TURNSTILE_SECRET_KEY` (Cloudflare Turnstile on
  conversation-create). Set both or neither: with only one, the app refuses to start.
- **Behind Cloudflare:** `TRUST_CF_CONNECTING_IP=true` takes the visitor IP from Cloudflare's
  header, which the rate limits and caps key on. Turn it on only where nothing but Cloudflare
  can reach the port, for example by publishing it on loopback (`127.0.0.1:8888:8000`) for a
  tunnel on the same host. Anyone who reaches the port directly can fake the header and get a
  fresh allowance with every request.
- **Caching:** make sure your CDN caches neither `/static/chat-widget.js` nor `/api/*`.

## Tests

```bash
make ci     # lint, format check, mypy and pyright strict, corpus scrub, tests
```

The suite needs no API key: real model calls are blocked, and the agent runs against scripted
models. The live red-team layer is off by default:

```bash
RED_TEAM_LIVE=1 uv run pytest -m live -v
```

It needs `OPENROUTER_API_KEY`, makes roughly 30 to 60 model requests, and writes every reply to
`data/red-team-live.txt`. Read that file: the checks cannot judge everything.

The pgvector store is tested against a real PostgreSQL in CI's `pgvector` job. To run it
locally, start the `pgvector/pgvector` image and set `PGVECTOR_TEST_URL`: the commands are at
the top of `tests/integration/test_pgvector_store.py`.

## License

MIT
