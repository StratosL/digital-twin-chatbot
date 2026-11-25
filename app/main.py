from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
import structlog
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse, RedirectResponse
from fastapi.staticfiles import StaticFiles
from pydantic_ai import Embedder
from slowapi import _rate_limit_exceeded_handler
from slowapi.errors import RateLimitExceeded
from sqlalchemy import text

from app.chat.memory import ChatMemory
from app.chat.routes import router as chat_router
from app.core.config import missing_api_keys, settings
from app.core.database import async_session_factory, dispose_engine, engine, init_db
from app.core.exceptions import NotFoundError
from app.core.logging import setup_logging
from app.core.middleware import RequestLoggingMiddleware
from app.core.observability import setup_observability
from app.core.rate_limit import limiter
from app.knowledge.loader import load_knowledge
from app.knowledge.stores import create_vector_store

# Configure logging before anything else
setup_logging(json_logs=settings.log_json, log_level=settings.log_level)

logger = structlog.stdlib.get_logger("application.lifecycle")


# Ensure data directory exists for SQLite
if settings.database_url.startswith("sqlite"):
    Path("data").mkdir(exist_ok=True)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncGenerator[None]:
    """Application startup and shutdown lifecycle."""
    logger.info("application.lifecycle.startup_started")

    # A missing model key does not stop the start: /health still answers, so say it here.
    for setting, key in missing_api_keys(settings):
        logger.warning(
            "application.lifecycle.api_key_missing",
            setting=setting,
            key=key,
            hint=f"Set {key}. Until then every call to the {setting} model fails.",
        )

    # Initialize database tables
    await init_db()

    # Configure LangFuse observability (no-op if keys not set)
    setup_observability()

    # Create Embedder and VectorStore
    embedder = Embedder(settings.embedding_model)
    store = create_vector_store(
        settings.vector_store, async_session_factory, settings.embedding_dimensions
    )

    # Initialize store schema (pgvector creates extension + column; sqlite-vec is a no-op)
    await store.init_schema()

    _app.state.embedder = embedder
    _app.state.store = store
    # The live chats, in memory only: a restart forgets them (D-3)
    _app.state.memory = ChatMemory(idle_minutes=settings.conversation_idle_minutes)

    # Load knowledge base embeddings (idempotent — skips if metadata fingerprint matches)
    await load_knowledge(
        embedder,
        store,
        session_factory=async_session_factory,
        embedding_model=settings.embedding_model,
        embedding_dimensions=settings.embedding_dimensions,
    )

    # Create shared httpx client for external API calls
    async with httpx.AsyncClient(timeout=30.0) as http_client:
        _app.state.http_client = http_client
        logger.info("application.lifecycle.startup_completed")
        yield

    # Shutdown
    logger.info("application.lifecycle.shutdown_started")
    await dispose_engine()
    logger.info("application.lifecycle.shutdown_completed")


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    lifespan=lifespan,
    # FastAPI traces every HTTP request once a tracer provider is set, and
    # setup_observability() sets one for LangFuse. Those traces are for the agent's
    # runs, not for one trace per health check and static file.
    telemetry={"tracing": False},
)

app.state.limiter = limiter


# Exception handlers
@app.exception_handler(NotFoundError)
async def not_found_handler(_request: Request, exc: NotFoundError) -> JSONResponse:
    return JSONResponse(status_code=404, content={"detail": exc.message})


app.add_exception_handler(RateLimitExceeded, _rate_limit_exceeded_handler)  # type: ignore[arg-type]


# Root redirect to UI
@app.get("/", include_in_schema=False)
async def root() -> RedirectResponse:
    return RedirectResponse(url="/static/index.html")


# Middleware (order matters: last added = outermost = runs first)
# 1. Request logging (innermost)
app.add_middleware(RequestLoggingMiddleware)
# 2. CORS (outermost — must wrap everything including error responses)
app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins,
    allow_origin_regex=settings.allow_origin_regex,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["Content-Type", "Authorization", "X-Request-ID"],
    expose_headers=["X-Request-ID", "Retry-After", "X-RateLimit-Remaining", "X-RateLimit-Reset"],
    allow_credentials=True,
    max_age=3600,
)

# API routers
app.include_router(chat_router)

# Static files (frontend UI)
static_dir = Path(__file__).parent / "static"
static_dir.mkdir(exist_ok=True)
app.mount("/static", StaticFiles(directory=str(static_dir)), name="static")


@app.get("/health")
@app.get("/api/health")
async def health_check() -> dict[str, str]:
    """Health check endpoint with database connectivity verification.

    Also under /api, where the widget makes all its calls: it shows the chat only once this
    answers with a connected database.
    """
    db_status = "connected"
    try:
        async with engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
    except Exception:
        logger.warning("health.database.check_failed", exc_info=True)
        db_status = "error"

    return {
        "status": "healthy",
        "version": settings.app_version,
        "database": db_status,
    }
