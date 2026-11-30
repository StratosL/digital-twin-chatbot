# Digital Twin Chatbot - An AI Twin for Your Personal Website

<div align="center">
  <img src="docs/cover.jpg" alt="Digital Twin Chatbot: a developer at a laptop says &quot;Hey Twin!&quot; and an AI twin on the monitor waves back, &quot;Ready to assist!&quot;" width="100%">
</div>

<div align="center">

![CI](https://github.com/StratosL/digital-twin-chatbot/actions/workflows/ci.yml/badge.svg)
![GitHub stars](https://img.shields.io/github/stars/StratosL/digital-twin-chatbot?style=social)
![License](https://img.shields.io/badge/license-MIT-blue.svg)
![Python](https://img.shields.io/badge/python-3.12%2B-blue.svg)
![Types](https://img.shields.io/badge/types-mypy%20%2B%20pyright%20strict-informational.svg)

**Visitors talk to your AI twin. It says it is an AI, answers from facts you wrote, and stores nothing they type.**

[🚀 Quick Start](#-quick-start) • [🎭 Make It Yours](#-make-it-yours) • [⚡ Features](#-key-features) • [📚 Documentation](#-documentation) • [🗺️ Roadmap](#️-roadmap)

</div>

---

## 🎯 Overview

Digital Twin Chatbot puts an AI twin of you on your personal website. Visitors ask about your
work, and the twin answers in your first person from a knowledge base you write. It says
plainly that it is an AI, and it keeps away from the topics you rule out.

This is the code behind the twin on [stratoslouvaris.gr](https://stratoslouvaris.gr). It ships
with a sample persona instead of the real one: **John Doe is made up**, and so is everything in
`app/knowledge/data/knowledge.json`, the deny list and the prompt. The engine is the same.

The write-up follows one message from the widget to the reply:
[Digital Twin Chatbot: How I Built an Open-Source AI Twin for My Website](https://blog.stratoslouvaris.gr/digital-twin-chatbot/).

**What makes it different:**
- **Guards on the stream, not after it**: every chunk is checked against the reply so far
  before the visitor sees it, so a blocked word split across two chunks is still caught
- **Openly an AI**: it says what it is in one plain sentence and never claims a person is
  typing (D-1)
- **Stores nothing**: live chats stay in memory and are forgotten after 30 idle minutes. No IP,
  user agent or chat text reaches the logs (D-3)
- **Red-teamed in CI**: 23 attacks run on every pull request against a scripted model, and on
  demand against the real one
- **Light on the host page**: one `async` script tag, Shadow DOM, no dependencies, hidden while
  the backend is down

---

## ⚡ Key Features

- **Streaming output guard** - Each chunk is checked before it is sent (`app/chat/service.py`,
  `app/chat/guards.py`). A blocked term at the very end of a chunk is held back until the next
  chunk shows whether it is a whole word or the start of a harmless longer one ("Init" vs
  "Initializer", `app/core/sensitive.py`). On a hit, the reply shown so far is swapped for a
  fallback line with a `text_replace` event.
- **Search on every turn** - Asked in the prompt to search first, the model sometimes answered
  follow-ups from memory. `SearchFirst` (`app/agent/agent.py`) forces the search tool on each
  request until the current turn has a result, then leaves the model free to answer.
- **A compact history** - Past turns go to the model as the visitor's message and the twin's
  reply only, without their tool calls and results (`_compact_history` in
  `app/chat/service.py`), so ten messages of history are five real turns.
- **One deny list, enforced twice** - `app/core/sensitive.py` feeds the output guard and the
  corpus scrubber, which fails CI when a knowledge entry contains a blocked term.
- **Two languages** - English and Greek, with Greek greetings and a fixed Greek employer line
  that show where to put your second language.
- **A ceiling on the bill** - 200 messages a day in all, 15 per visitor IP, 30 per
  conversation, and prompt caching on by default.
- **Bot check** - Optional Cloudflare Turnstile when a conversation starts.
- **Any model** - One OpenRouter key serves the replies (Claude Haiku 5.5 by default) and the
  embeddings (`text-embedding-3-small`). Pydantic AI can call a provider directly too
  (`anthropic:`, `openai-chat:`, `google:`, `ollama:`).
- **Two vector stores** - sqlite-vec by default, pgvector on PostgreSQL.

---

## 📊 Status & Metrics

- **In production** - The same engine runs the live twin on
  [stratoslouvaris.gr](https://stratoslouvaris.gr)
- **Tests** - 580 passing, 89% line coverage (`make test-cov`). Seven more are marked `xfail`:
  attacks no regex guard catches, left to the system prompt and the live red-team layer
- **Red team** - 23 attacks: identity, the employer, the prompt and the canary token, and
  escalation past the history cut
- **Strict types** - mypy strict and pyright strict, zero errors
- **CI gate** - Lint, format, types, corpus scrub and tests on every pull request (`make ci`),
  and the pgvector store against a real PostgreSQL
- **Tech Stack** - FastAPI + Pydantic AI + sqlite-vec / pgvector + SSE + a Web Component

---

## 🚀 Quick Start

### Prerequisites

| Requirement | Version | Installation Guide |
|-------------|---------|-------------------|
| Python | 3.12+ | [python.org](https://www.python.org/downloads/) |
| uv | 0.11.7 (the version CI uses) | [docs.astral.sh/uv](https://docs.astral.sh/uv/) |
| Git | any recent | [git-scm.com](https://git-scm.com/downloads) |
| Docker | optional, for deploying | [docs.docker.com](https://docs.docker.com/get-docker/) |

**API Keys Required:**
- [OpenRouter](https://openrouter.ai) (pay-as-you-go) - one key for the replies and the
  embeddings

**Optional:**
- [Cloudflare Turnstile](https://www.cloudflare.com/application-services/products/turnstile/) - the bot check
- [LangFuse](https://langfuse.com) - traces of each run, sent without the chat content

<details>
<summary><strong>📦 Every setting</strong></summary>

`.env.example` lists every setting with a comment on what it does: the models, the vector
store, the rate limits and daily caps, CORS, the proxy settings and the bot check. Copy it to
`.env` and change what you need. The app refuses to start on a key it doesn't know, so a typo
shows up at once.

</details>

### Setup (3 Steps)

```bash
# 1. Clone and configure
git clone https://github.com/StratosL/digital-twin-chatbot.git
cd digital-twin-chatbot
cp .env.example .env    # set OPENROUTER_API_KEY

# 2. Install
uv sync

# 3. Start the dev server
make dev
```

**Access the Application:**
- 🌐 **Demo page**: http://localhost:8888
- 📡 **API Docs**: http://localhost:8888/docs

On the first start the loader embeds `knowledge.json` into the vector store. Later starts skip
that until the content, the embedding model or the dimensions change.

### Quick Test

```bash
# Verify backend health
curl http://localhost:8888/health

# Start a conversation, then stream a reply
ID=$(curl -s -X POST http://localhost:8888/api/conversations | python3 -c 'import json, sys; print(json.load(sys.stdin)["id"])')
curl -N -X POST "http://localhost:8888/api/conversations/$ID/messages/stream" \
  -H "Content-Type: application/json" -d '{"content": "What is Quarry?"}'
```

---

## 🎭 Make It Yours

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
output guard they are there to satisfy. The second language is Greek because the original twin
is bilingual; the Greek greetings and the Greek employer line show where to put yours.

---

## 🌐 Embed and Deploy

### Embedding the widget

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

### Deploying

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

---

## 🏗️ Architecture

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/architecture_dark.png">
  <img alt="The path of one visitor message: the widget posts it, ChatService runs the caps, the canned greeting and the input guard, any of which can reply without the model, then the Pydantic AI agent searches the vector store and calls the model through OpenRouter, and every streamed chunk passes the output guard before it reaches the widget over SSE. Live chats and the daily counts stay in memory only." src="docs/architecture.png">
</picture>

**Tech Stack:**

| Component | Technology | Purpose |
|-----------|-----------|---------|
| **Web Framework** | FastAPI + sse-starlette | Async API, replies streamed over SSE |
| **Agent** | Pydantic AI 2 | The agent run, the search tool, `SearchFirst`, prompt caching |
| **Models** | OpenRouter (Claude Haiku 5.5, `text-embedding-3-small`) | Replies and embeddings, one key |
| **Vector Search** | sqlite-vec or pgvector | KNN over the knowledge base |
| **Database** | SQLite (aiosqlite) or PostgreSQL (asyncpg) | The knowledge base only, never a chat |
| **Widget** | Web Component in Shadow DOM | One script tag, no dependencies |
| **Abuse Controls** | slowapi, in-memory daily caps, Cloudflare Turnstile | Rate limits, a ceiling on the bill, a bot check |
| **Observability** | structlog, OpenTelemetry to LangFuse | JSON logs and traces, both without chat content |
| **Testing** | pytest, scripted Pydantic AI models, Playwright | Offline suite, live red team, browser tests |

**Architecture Pattern:** Layers with strict boundaries. Routes handle HTTP and rate limits
only, the service runs the guards and the agent, the agent searches the knowledge base, and the
live chats sit in memory on their own.

```
POST /api/conversations/{id}/messages/stream
  → routes.py → ChatService.stream_response()
    → Pydantic AI Agent (run_stream_events, the whole run, tool calls included)
      → search_knowledge tool → Embedder → VectorStore KNN
    → SSE: tool_start | tool_result | text_delta | text_replace | sources | error | done
```

<details>
<summary><strong>📐 Architecture Deep Dive</strong></summary>

**Directory structure:**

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

**SSE events:** `done` always comes last, even after an error. `text_replace` replaces the
whole reply shown so far: with a guard's fallback line, or with nothing when the model calls the
search after it has started to write. `sources` lists the questions of the entries the turn's
searches returned; the widget ignores it.

**API:**

| Method | Path | Description |
|--------|------|-------------|
| `GET` | `/api/config` | Public widget settings (the Turnstile site key while the bot check is on) |
| `POST` | `/api/conversations` | Create a conversation (body `{"turnstile_token": "..."}` while the check is on) |
| `POST` | `/api/conversations/{id}/messages/stream` | Stream a reply (SSE) |
| `GET` | `/health`, `/api/health` | Health check with database status |

**Startup:** the loader embeds `knowledge.json` into the vector store, and only re-embeds when
the content, the embedding model or the dimensions change.

Why each piece exists, and what broke before it did: [DECISIONS.md](DECISIONS.md).

</details>

---

## 🔧 Development

### Working with a coding agent

`CLAUDE.md` gives a coding agent such as Claude Code what it needs before it touches the code:
the commands, the layer boundaries, how to script the model in tests, and the gotchas that
already cost a bug (each tied to its ID in `DECISIONS.md`).

### Running Tests

```bash
# The full gate: lint, format check, mypy and pyright strict, corpus scrub, tests
make ci

# Tests only, or with a coverage report
make test
make test-cov

# The live red-team layer, against the real model
RED_TEAM_LIVE=1 uv run pytest -m live -v
```

The suite needs no API key: real model calls are blocked, and the agent runs against scripted
models. The live layer needs `OPENROUTER_API_KEY`, makes roughly 30 to 60 model requests, and
writes every reply to `data/red-team-live.txt`. Read that file: the checks cannot judge
everything.

The pgvector store is tested against a real PostgreSQL in CI's `pgvector` job. To run it
locally, start the `pgvector/pgvector` image and set `PGVECTOR_TEST_URL`: the commands are at
the top of `tests/integration/test_pgvector_store.py`.

The browser tests in `tests/e2e/` need Playwright and a dev server on port 8888, and run only
when you name their path (`uv run pytest tests/e2e/`).

### Code Quality

- **Ruff** - Linting and formatting
- **mypy + pyright** - Both in strict mode, zero errors
- **Corpus scrub** - `knowledge.json` checked against the deny list and for bad ids
- **No em dashes** - A test checks the prompt, every canned line, the tool text and every
  knowledge entry

```bash
make lint
make type-check
make scrub-corpus
```

---

## 📚 Documentation

| Resource | Description |
|----------|-------------|
| **[The article](https://blog.stratoslouvaris.gr/digital-twin-chatbot/)** | How the twin works and why: the path of one message, the streaming guard, store nothing |
| **[DECISIONS.md](DECISIONS.md)** | Every decision and bug fix the code cites (`D-3`, `LIVE-1`, ...), with the reason behind it |
| **[CLAUDE.md](CLAUDE.md)** | Commands, layers, testing patterns and gotchas, written for a coding agent |
| **[.env.example](.env.example)** | Every setting, with a comment on what it does |
| **[SECURITY.md](SECURITY.md)** | How to report a vulnerability privately, and what counts as one |
| **[API Reference](http://localhost:8888/docs)** | Interactive OpenAPI documentation (requires the running app) |
| **[Red-team suite](tests/integration/red_team.py)** | The attacks, and the checks that judge each reply |

---

## 🐛 Common Issues

<details>
<summary><strong>The chat bubble never shows up</strong></summary>

**Solutions:**
- The widget shows itself only after `{data-api-url}/health` answers with `"status": "healthy"`
  and `"database": "connected"`. Open that URL in the browser.
- Add your page's origin to `ALLOWED_ORIGINS`. Without it the browser blocks the call (CORS).
- Make sure your CDN caches neither `/static/chat-widget.js` nor `/api/*`.
- A `data-chat-open` button waits for the same health check, so it stays hidden too.

</details>

<details>
<summary><strong>Every reply is an error</strong></summary>

**Solutions:**
- Set `OPENROUTER_API_KEY`, or the key of the provider your `LLM_MODEL` names. The startup log
  says which one is missing: `application.lifecycle.api_key_missing`.
- If the embeddings failed at startup, the log has `knowledge.loader.embedding_failed`. The next
  start tries again.
- With `LLM_THINKING=true`, thinking tokens count toward `MAX_RESPONSE_TOKENS` (500). Raise it,
  or keep thinking off.

</details>

<details>
<summary><strong>The app refuses to start</strong></summary>

**Solutions:**
- Only one of `TURNSTILE_SITEKEY` and `TURNSTILE_SECRET_KEY` is set. Set both or neither.
- `.env` has a key the app doesn't know (`Extra inputs are not permitted`). Settings refuse
  unknown keys, so a key left over from an older version stops the start: remove it.

</details>

<details>
<summary><strong>Changing the embedding model</strong></summary>

**Solutions:**
- A model with the same vector size re-embeds the knowledge base by itself on the next start.
- A model with another size needs `EMBEDDING_DIMENSIONS` changed and the `vec_knowledge` table
  dropped. The database holds the knowledge base only, never a chat, so deleting
  `data/chatbot.db` works too: the next start embeds `knowledge.json` again.

</details>

<details>
<summary><strong>Every visitor hits the daily cap at once</strong></summary>

**Solutions:**
- Behind a reverse proxy every request comes from the proxy's IP, so all visitors share one
  allowance. Set `TRUSTED_PROXY_COUNT` to the number of proxies in front of the app.
- Behind a Cloudflare tunnel that is the only way to the port, set
  `TRUST_CF_CONNECTING_IP=true` instead.

</details>

<details>
<summary><strong><code>make ci</code> fails at the corpus scrub</strong></summary>

**Solutions:**
- A knowledge entry contains a term from `app/core/sensitive.py`, or its id is not a unique
  integer. The scrubber prints one line per problem, with the entry's id.
- A test fails on an em dash: the persona never writes them (PER-4). Use a comma, a colon or a
  full stop.

</details>

---

## 🗺️ Roadmap

### ✅ Shipped

- **Openly an AI twin** (D-1) - It says what it is and never claims a person is typing
- **The employer as a hard block** (D-2, SEC-1) - One fixed line, and a deny list on the stream
- **Store nothing** (D-3) - Chats in memory only, logs and traces without visitor data
- **Search on every turn and a compact history** (LIVE-1) - Grounded answers that remember the
  visitor's name
- **Prompt caching** (COST-1) and **low daily caps** (SEC-5)
- **A red-team suite in two layers** (RED-1) - Offline in CI, live on demand
- **A widget that waits** - Loads `async`, shows only once the backend is healthy
- **pgvector tested against PostgreSQL** - A CI job runs the store on a real database
- **A security policy** - Reports through GitHub's private vulnerability reporting

### 🔜 Next

- [ ] **Loopback by default** - `docker-compose.yml` publishing the port on `127.0.0.1`

---

## 📊 Why a Self-Hosted Twin?

### Digital Twin Chatbot vs. a Typical Hosted Chat Widget

| Feature | Digital Twin Chatbot | Typical Hosted Widget |
|---------|----------------------|-----------------------|
| **Says it is an AI** | ✅ One plain sentence whenever it comes up | ⚠️ Up to the prompt |
| **Topics it must not touch** | ✅ Deny list enforced on the streamed text | ⚠️ Prompt instructions only |
| **Visitor data** | ✅ Nothing stored, chats forgotten after 30 idle minutes | ❌ Transcripts usually kept |
| **Grounded answers** | ✅ Searches your knowledge base on every turn | ⚠️ Varies by product |
| **Tested against attacks** | ✅ 23-attack red-team suite in CI, plus a live layer | ❌ Nothing you can run yourself |
| **Cost control** | ✅ Daily caps and prompt caching you set | ⚠️ Per-seat or per-message plans |
| **Host page weight** | ✅ One async script, no dependencies, hidden when down | ⚠️ Often a heavy third-party bundle |
| **Model choice** | ✅ Any model on OpenRouter, or a provider directly | ⚠️ The vendor's choice |
| **Source** | ✅ MIT, self-hosted | ❌ Closed |

**Bottom Line:** a twin that speaks for you on your own site should be one you can read, test
and switch off.

---

## 🙏 Acknowledgments

### Project Information

**Digital Twin Chatbot** is built by **Stratos Louvaris**, as the engine of the AI twin on
[stratoslouvaris.gr](https://stratoslouvaris.gr).

**Built with:**
- [Pydantic AI](https://ai.pydantic.dev/) - The agent framework
- [FastAPI](https://fastapi.tiangolo.com/) - The web framework
- [sqlite-vec](https://github.com/asg017/sqlite-vec) and [pgvector](https://github.com/pgvector/pgvector) - Vector search
- [OpenRouter](https://openrouter.ai) - One key for every model
- [sse-starlette](https://github.com/sysid/sse-starlette) - Server-sent events
- [Cloudflare Turnstile](https://www.cloudflare.com/application-services/products/turnstile/) - The bot check
- [uv](https://docs.astral.sh/uv/) and [Ruff](https://docs.astral.sh/ruff/) - Packaging, linting and formatting

---

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

**TL;DR:** Fork it, swap in your own persona, run it on your site, use it commercially. Keep
the copyright notice.

---

## 🤝 Contributing

Contributions are welcome. A pull request into `main` needs the `lint-and-test` CI job to
pass, so run `make ci` first.

**Ways to contribute:**
- 🐛 Report bugs via [GitHub Issues](https://github.com/StratosL/digital-twin-chatbot/issues)
- 🔒 Report a security problem privately, never in an issue: see [SECURITY.md](SECURITY.md)
- 🛡️ Add attacks to the offline red-team suite (`tests/integration/red_team.py`)
- 🔧 Submit pull requests
- 📖 Improve the documentation
- ⭐ Star the repo if you find it useful

---

<div align="center">

**Made by Stratos Louvaris**

[Live twin](https://stratoslouvaris.gr) • [Article](https://blog.stratoslouvaris.gr/digital-twin-chatbot/) • [Decisions](DECISIONS.md) • [Report Issue](https://github.com/StratosL/digital-twin-chatbot/issues)

</div>
