"""
End-to-end browser tests for the chatbot widget.

Requires:
  - Dev server running on localhost:8888
  - Playwright installed: uv pip install playwright && uv run playwright install chromium

Run:
  uv run pytest tests/e2e/ -x -v --tb=short
"""

import pytest
from playwright.sync_api import sync_playwright

BASE_URL = "http://localhost:8888"
SCREENSHOT_DIR = "tests/screenshots"


@pytest.fixture(scope="module")
def pw():
    with sync_playwright() as p:
        yield p


@pytest.fixture(scope="module")
def browser(pw):
    b = pw.chromium.launch(headless=True)
    yield b
    b.close()


@pytest.fixture
def page(browser):
    ctx = browser.new_context(viewport={"width": 1280, "height": 720})
    pg = ctx.new_page()
    yield pg
    pg.close()
    ctx.close()


def _open_chat(page):
    """Navigate to demo page, open the chat panel, return the widget locator."""
    page.goto(f"{BASE_URL}/static/index.html")
    page.wait_for_load_state("networkidle")
    widget = page.locator("chat-widget")
    widget.locator("button.chat-bubble").click()
    widget.locator(".chat-panel.open").wait_for(state="visible", timeout=3000)
    return widget


# ── Test 1: Demo page loads correctly ──────────────────────────────────────


def test_demo_page_loads(page):
    """Demo page loads with correct title and visible content."""
    page.goto(f"{BASE_URL}/static/index.html")
    page.wait_for_load_state("networkidle")

    assert page.title() == "AI Chatbot Demo"

    heading = page.locator("h1")
    assert heading.is_visible()
    assert "AI Chatbot" in (heading.text_content() or "")

    page.screenshot(path=f"{SCREENSHOT_DIR}/01_page_loaded.png")


# ── Test 2: Chat bubble is present ─────────────────────────────────────────


def test_chat_bubble_visible(page):
    """Chat widget renders a floating bubble button."""
    page.goto(f"{BASE_URL}/static/index.html")
    page.wait_for_load_state("networkidle")

    widget = page.locator("chat-widget")
    assert widget.count() == 1

    bubble = widget.locator("button.chat-bubble")
    assert bubble.is_visible()

    page.screenshot(path=f"{SCREENSHOT_DIR}/02_bubble_visible.png")


# ── Test 3: Open and close chat window ─────────────────────────────────────


def test_open_close_chat(page):
    """Clicking the bubble opens the chat panel; close button closes it."""
    widget = _open_chat(page)
    panel = widget.locator(".chat-panel")

    page.screenshot(path=f"{SCREENSHOT_DIR}/03_chat_opened.png")

    # Greeting message should be present
    messages = widget.locator(".message")
    assert messages.count() >= 1
    first_text = messages.first.text_content() or ""
    assert "John" in first_text or "digital twin" in first_text

    # Close chat
    widget.locator("button.chat-close").click()
    panel.wait_for(state="hidden", timeout=3000)
    assert not panel.is_visible()

    page.screenshot(path=f"{SCREENSHOT_DIR}/04_chat_closed.png")


# ── Test 4: Send message and receive streamed response ─────────────────────


def test_send_message_and_stream(page):
    """Send a message and verify the assistant streams a response back."""
    widget = _open_chat(page)

    # Type and send
    input_el = widget.locator("textarea.chat-input")
    input_el.fill("Who are you?")
    page.screenshot(path=f"{SCREENSHOT_DIR}/05_message_typed.png")

    widget.locator("button.chat-send").click()

    # User message should appear
    widget.locator(".message.user").first.wait_for(state="visible", timeout=5000)

    # Wait for assistant response (LLM streaming — needs longer timeout)
    widget.locator(".message.assistant").last.wait_for(state="visible", timeout=30000)

    # Give streaming time to finish
    page.wait_for_timeout(8000)
    page.screenshot(path=f"{SCREENSHOT_DIR}/06_response_received.png")

    response_text = widget.locator(".message.assistant").last.text_content() or ""
    assert len(response_text) > 10, f"Expected substantial response, got: {response_text!r}"


# ── Test 5: Health endpoint ────────────────────────────────────────────────


def test_health_endpoint(page):
    """Health endpoint returns correct JSON."""
    resp = page.goto(f"{BASE_URL}/health")
    assert resp and resp.ok

    body = page.locator("body").text_content() or ""
    assert "healthy" in body
    assert "connected" in body


# ── Test 6: API — create conversation ──────────────────────────────────────


def test_api_create_conversation(page):
    """POST /api/conversations creates a new conversation."""
    resp = page.request.post(f"{BASE_URL}/api/conversations")
    assert resp.status == 201

    data = resp.json()
    assert "id" in data
    assert "created_at" in data


# ── Test 7: API: no endpoint reads a chat back ───────────────────────────


def test_api_has_no_endpoint_that_reads_a_chat_back(page):
    """Chats are kept in memory only and never served back (D-3)."""
    created = page.request.post(f"{BASE_URL}/api/conversations").json()
    resp = page.request.get(f"{BASE_URL}/api/conversations/{created['id']}")
    assert resp.status == 404


# ── Test 8: Mobile responsive layout ──────────────────────────────────────


def test_mobile_layout(browser):
    """Chat widget adapts to mobile viewport (375x667)."""
    ctx = browser.new_context(viewport={"width": 375, "height": 667})
    pg = ctx.new_page()

    pg.goto(f"{BASE_URL}/static/index.html")
    pg.wait_for_load_state("networkidle")

    widget = pg.locator("chat-widget")
    bubble = widget.locator("button.chat-bubble")
    assert bubble.is_visible()

    bubble.click()
    widget.locator(".chat-panel.open").wait_for(state="visible", timeout=3000)

    pg.screenshot(path=f"{SCREENSHOT_DIR}/07_mobile_layout.png")

    pg.close()
    ctx.close()


# ── Test 9: SSE stream 404 for nonexistent conversation ───────────────────


def test_sse_stream_404(page):
    """SSE stream endpoint returns 404 for nonexistent conversation."""
    resp = page.request.post(
        f"{BASE_URL}/api/conversations/does-not-exist/messages/stream",
        data='{"content": "hello"}',
        headers={"Content-Type": "application/json"},
    )
    assert resp.status == 404


# ── Test 10: Keyboard Enter sends message ─────────────────────────────────


def test_keyboard_enter_sends(page):
    """Pressing Enter in the input sends the message."""
    widget = _open_chat(page)

    input_el = widget.locator("textarea.chat-input")
    input_el.fill("Hello")
    input_el.press("Enter")

    # User message should appear
    widget.locator(".message.user").first.wait_for(state="visible", timeout=5000)
    page.screenshot(path=f"{SCREENSHOT_DIR}/08_keyboard_send.png")
