/**
 * Embeddable Chat Widget — Web Component with Shadow DOM
 *
 * Usage:
 *   <chat-widget
 *     data-api-url="/api"
 *     data-persona-name="Alex"
 *     data-accent-color="#6366f1"
 *     data-greeting="Hi! Ask me anything."
 *     data-privacy-url="/privacy/"
 *     data-case-study-url="/how-this-works/">
 *   </chat-widget>
 *
 * data-privacy-url is optional and has no default: when set, the line under the input ("AI
 * twin of <name>. Answers can be wrong.") ends with a "Privacy" link to it.
 * data-case-study-url is the same for a "How this works" link, after the "Privacy" one when
 * both are set.
 *
 * To open the chat from the page, mark any element with data-chat-open, or call
 * document.querySelector("chat-widget").open() from a script. Give the element the hidden
 * attribute: the widget removes it once {data-api-url}/health answers, so the element stays
 * hidden when the backend is down or this script fails to load:
 *   <a href="#" role="button" data-chat-open hidden>Talk to this Project</a>
 * The bubble appears at the same moment. Until then open() does nothing.
 *
 * Or via script tag:
 *   <script async src="/static/chat-widget.js"
 *     data-api-url="/api"
 *     data-persona-name="Alex">
 *   </script>
 *
 * Loading is lazy: async keeps the script off the page's parsing and DOMContentLoaded, the
 * health check waits for the page's load event and an idle moment, and GET /config and the
 * Turnstile script wait for the first open.
 */

(function () {
  "use strict";

  // Capture script element before any async work
  const currentScript = document.currentScript;

  // Runs the callback once the page's load event has fired and the browser is idle, so
  // nothing the widget fetches competes with the page's own load.
  function whenPageIdle(callback) {
    const schedule = () => {
      if (window.requestIdleCallback) window.requestIdleCallback(callback, { timeout: 2000 });
      else setTimeout(callback, 0); // Not every browser has requestIdleCallback
    };
    if (document.readyState === "complete") schedule();
    else window.addEventListener("load", schedule, { once: true });
  }

  class ChatWidget extends HTMLElement {
    constructor() {
      super();
      this.attachShadow({ mode: "open" });

      this._conversationId = null;
      this._isOpen = false;
      this._isStreaming = false;
      this._abortController = null;
      this._messageBuffer = "";
      this._turnstileInit = null;
      this._turnstileResolve = null;
      this._ready = false;
    }

    connectedCallback() {
      // Read config from element attributes or script tag attributes
      const src = this;
      const fallback = currentScript || {};
      this._apiUrl = src.getAttribute("data-api-url") || fallback.getAttribute?.("data-api-url") || "/api";
      this._personaName = src.getAttribute("data-persona-name") || fallback.getAttribute?.("data-persona-name") || "John";
      this._accentColor = src.getAttribute("data-accent-color") || fallback.getAttribute?.("data-accent-color") || "#1e3a8a";
      this._position = src.getAttribute("data-position") || fallback.getAttribute?.("data-position") || "bottom-right";
      this._greeting = src.getAttribute("data-greeting") || fallback.getAttribute?.("data-greeting") || `Hey, welcome! I'm ${this._personaName}'s AI twin. Ask me about my work and projects. What's your name?`;
      this._privacyUrl = src.getAttribute("data-privacy-url") || fallback.getAttribute?.("data-privacy-url") || "";
      this._caseStudyUrl = src.getAttribute("data-case-study-url") || fallback.getAttribute?.("data-case-study-url") || "";

      // Pick the chat back up after a page change in the same tab. sessionStorage, not
      // localStorage: the id goes when the tab closes, and the server forgets the chat soon
      // after its last message anyway, keeping nothing (D-3).
      try {
        const savedConvId = sessionStorage.getItem("twin_chat_conv_id");
        if (savedConvId) {
          this._conversationId = savedConvId;
        }
      } catch {
        // sessionStorage may be unavailable (privacy settings): continue without it
      }

      this._render();
      this._renderNoticeLinks();
      this._bindEvents();
      // The widget's first request waits until the page has loaded and the browser is idle
      whenPageIdle(() => this._checkHealth());
    }

    // Shows the chat only once the backend answers its health check with a working database.
    // Until then, and for good when the check fails, there is no bubble, the data-chat-open
    // elements stay hidden and open() does nothing: a dead chat is worse than none.
    async _checkHealth() {
      try {
        const res = await fetch(`${this._apiUrl}/health`);
        const health = res.ok ? await res.json() : null;
        if (!health || health.status !== "healthy" || health.database !== "connected") return;
      } catch {
        return; // Backend unreachable: stay hidden, without an error on the page
      }
      this._ready = true;
      this.shadowRoot.querySelector(".chat-bubble").hidden = false;
      for (const opener of document.querySelectorAll("[data-chat-open]")) opener.hidden = false;
    }

    _render() {
      const pos = this._position === "bottom-left" ? "left: 20px;" : "right: 20px;";

      this.shadowRoot.innerHTML = `
        <style>
          :host {
            all: initial;
            font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
            font-size: 14px;
            line-height: 1.5;
            color: #1f2937;
          }

          *, *::before, *::after {
            box-sizing: border-box;
          }

          .chat-bubble {
            position: fixed;
            bottom: 20px;
            ${pos}
            width: 56px;
            height: 56px;
            border-radius: 50%;
            background: ${this._accentColor};
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 4px 12px rgba(0,0,0,0.15);
            transition: transform 0.2s, box-shadow 0.2s;
            z-index: 10000;
          }

          .chat-bubble[hidden] {
            display: none;
          }

          .chat-bubble:hover {
            transform: scale(1.05);
            box-shadow: 0 6px 16px rgba(0,0,0,0.2);
          }

          .chat-bubble:focus-visible {
            outline: 2px solid ${this._accentColor};
            outline-offset: 2px;
          }

          .chat-bubble svg {
            width: 24px;
            height: 24px;
            fill: white;
          }

          .chat-panel {
            position: fixed;
            bottom: 88px;
            ${pos}
            width: 400px;
            max-height: 600px;
            background: white;
            border-radius: 12px;
            box-shadow: 0 8px 32px rgba(0,0,0,0.15);
            display: none;
            flex-direction: column;
            z-index: 10000;
            overflow: hidden;
          }

          .chat-panel.open {
            display: flex;
          }

          .chat-header {
            display: flex;
            align-items: center;
            justify-content: space-between;
            padding: 12px 16px;
            background: ${this._accentColor};
            color: white;
            font-weight: 600;
            font-size: 15px;
          }

          .chat-badge {
            margin-left: 8px;
            padding: 2px 6px;
            border: 1px solid rgba(255,255,255,0.6);
            border-radius: 4px;
            font-size: 11px;
            font-weight: 500;
          }

          .chat-disclaimer {
            padding: 0 16px 8px;
            font-size: 11px;
            color: #6b7280;
            text-align: center;
          }

          .chat-disclaimer a {
            color: inherit;
            text-decoration: underline;
            white-space: nowrap; /* a narrow panel wraps between the links, not inside one */
          }

          .chat-close {
            background: none;
            border: none;
            color: white;
            cursor: pointer;
            padding: 4px;
            border-radius: 4px;
            display: flex;
            align-items: center;
            justify-content: center;
          }

          .chat-close:hover {
            background: rgba(255,255,255,0.2);
          }

          .chat-close:focus-visible {
            outline: 2px solid white;
          }

          .chat-close svg {
            width: 18px;
            height: 18px;
            fill: white;
          }

          .chat-challenge {
            display: flex;
            justify-content: center;
          }

          .chat-messages {
            flex: 1;
            overflow-y: auto;
            padding: 16px;
            min-height: 200px;
            max-height: 420px;
            scroll-behavior: smooth;
          }

          .message {
            margin-bottom: 12px;
            display: flex;
          }

          .message.user {
            justify-content: flex-end;
          }

          .message.assistant {
            justify-content: flex-start;
          }

          .message.system {
            justify-content: center;
          }

          .message-bubble {
            max-width: 85%;
            padding: 8px 12px;
            border-radius: 12px;
            word-wrap: break-word;
            overflow-wrap: break-word;
          }

          .message.user .message-bubble {
            background: ${this._accentColor};
            color: white;
            border-bottom-right-radius: 4px;
          }

          .message.assistant .message-bubble {
            background: #f3f4f6;
            color: #1f2937;
            border-bottom-left-radius: 4px;
          }

          .message.system .message-bubble {
            background: #fef3c7;
            color: #92400e;
            font-size: 13px;
            text-align: center;
          }

          .message-bubble p {
            margin: 0 0 8px 0;
          }

          .message-bubble p:last-child {
            margin-bottom: 0;
          }

          .message-bubble code {
            background: rgba(0,0,0,0.06);
            padding: 1px 4px;
            border-radius: 3px;
            font-size: 13px;
          }

          .message-bubble pre {
            background: #1f2937;
            color: #e5e7eb;
            padding: 8px 12px;
            border-radius: 6px;
            overflow-x: auto;
            margin: 8px 0;
          }

          .message-bubble pre code {
            background: none;
            padding: 0;
            color: inherit;
          }

          .message-bubble a {
            color: ${this._accentColor};
            text-decoration: underline;
            word-break: break-all;
          }

          .message-bubble a:hover {
            opacity: 0.8;
          }

          .thinking {
            display: flex;
            align-items: center;
            gap: 4px;
            padding: 8px 12px;
            color: #6b7280;
            font-size: 13px;
          }

          .thinking-dots {
            display: flex;
            gap: 3px;
          }

          .thinking-dots span {
            width: 6px;
            height: 6px;
            background: #9ca3af;
            border-radius: 50%;
            animation: bounce 1.4s infinite ease-in-out both;
          }

          .thinking-dots span:nth-child(1) { animation-delay: -0.32s; }
          .thinking-dots span:nth-child(2) { animation-delay: -0.16s; }

          @keyframes bounce {
            0%, 80%, 100% { transform: scale(0); }
            40% { transform: scale(1); }
          }

          @media (prefers-reduced-motion: reduce) {
            .thinking-dots span {
              animation: none;
              opacity: 0.5;
            }
          }

          .chat-input-area {
            display: flex;
            gap: 8px;
            padding: 12px 16px;
            border-top: 1px solid #e5e7eb;
          }

          .chat-input {
            flex: 1;
            padding: 8px 12px;
            border: 1px solid #d1d5db;
            border-radius: 8px;
            font-size: 14px;
            font-family: inherit;
            resize: none;
            min-height: 38px;
            max-height: 100px;
            outline: none;
            transition: border-color 0.2s;
          }

          .chat-input:focus {
            border-color: ${this._accentColor};
          }

          .chat-input:disabled {
            background: #f9fafb;
            color: #9ca3af;
          }

          .chat-send {
            width: 38px;
            height: 38px;
            border-radius: 8px;
            background: ${this._accentColor};
            border: none;
            cursor: pointer;
            display: flex;
            align-items: center;
            justify-content: center;
            transition: opacity 0.2s;
            flex-shrink: 0;
          }

          .chat-send:disabled {
            opacity: 0.5;
            cursor: not-allowed;
          }

          .chat-send:hover:not(:disabled) {
            opacity: 0.9;
          }

          .chat-send:focus-visible {
            outline: 2px solid ${this._accentColor};
            outline-offset: 2px;
          }

          .chat-send svg {
            width: 18px;
            height: 18px;
            fill: white;
          }

          .retry-btn {
            background: none;
            border: 1px solid #92400e;
            color: #92400e;
            padding: 4px 12px;
            border-radius: 6px;
            cursor: pointer;
            font-size: 12px;
            margin-top: 4px;
          }

          .retry-btn:hover {
            background: #fef3c7;
          }

          @media (max-width: 480px) {
            .chat-panel {
              width: calc(100vw - 24px);
              max-height: calc(100vh - 120px);
              left: 12px;
              right: 12px;
              bottom: 80px;
            }

            .chat-input {
              font-size: 16px;
            }
          }
        </style>

        <button class="chat-bubble" aria-label="Open chat" hidden>
          <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
            <path d="M20 2H4c-1.1 0-2 .9-2 2v18l4-4h14c1.1 0 2-.9 2-2V4c0-1.1-.9-2-2-2zm0 14H5.17L4 17.17V4h16v12z"/>
            <path d="M7 9h2v2H7zm4 0h2v2h-2zm4 0h2v2h-2z"/>
          </svg>
        </button>

        <div class="chat-panel" role="dialog" aria-label="Chat with ${this._personaName}'s AI twin">
          <div class="chat-header">
            <span>${this._personaName}<span class="chat-badge">AI twin</span></span>
            <button class="chat-close" aria-label="Close chat">
              <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                <path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/>
              </svg>
            </button>
          </div>
          <div class="chat-messages" role="log" aria-live="polite" aria-relevant="additions">
          </div>
          <div class="chat-challenge"><slot name="turnstile"></slot></div>
          <div class="chat-input-area">
            <textarea class="chat-input" aria-label="Type your message" placeholder="Type a message..." rows="1"></textarea>
            <button class="chat-send" aria-label="Send message">
              <svg viewBox="0 0 24 24" xmlns="http://www.w3.org/2000/svg">
                <path d="M2.01 21L23 12 2.01 3 2 10l15 2-15 2z"/>
              </svg>
            </button>
          </div>
          <div class="chat-disclaimer">AI twin of ${this._personaName}. Answers can be wrong. <span class="chat-links"></span></div>
        </div>
      `;
    }

    // The optional links that end the line under the input, in a new tab so the chat stays.
    // The line itself says only "AI twin of <name>. Answers can be wrong.": chats are not
    // stored (D-3).
    _renderNoticeLinks() {
      const notice = this.shadowRoot.querySelector(".chat-links");
      const links = [
        [this._privacyUrl, "Privacy"],
        [this._caseStudyUrl, "How this works"],
      ].filter(([url]) => url);
      links.forEach(([url, label], i) => {
        const link = document.createElement("a");
        link.href = url;
        link.target = "_blank";
        link.rel = "noopener noreferrer";
        link.textContent = label;
        notice.append(i ? "\u00a0\u00b7 " : "", link); // the dot stays with the link before it
      });
    }

    _bindEvents() {
      const bubble = this.shadowRoot.querySelector(".chat-bubble");
      const closeBtn = this.shadowRoot.querySelector(".chat-close");
      const input = this.shadowRoot.querySelector(".chat-input");
      const sendBtn = this.shadowRoot.querySelector(".chat-send");

      bubble.addEventListener("click", () => this._toggle());
      closeBtn.addEventListener("click", () => this._close());

      sendBtn.addEventListener("click", () => this._sendMessage());

      input.addEventListener("keydown", (e) => {
        if (e.key === "Enter" && !e.shiftKey) {
          e.preventDefault();
          this._sendMessage();
        }
      });

      // Auto-resize textarea
      input.addEventListener("input", () => {
        input.style.height = "auto";
        input.style.height = Math.min(input.scrollHeight, 100) + "px";
      });

      // Escape key closes panel
      this.shadowRoot.addEventListener("keydown", (e) => {
        if (e.key === "Escape" && this._isOpen) {
          this._close();
          bubble.focus();
        }
      });
    }

    // Public: opens the chat panel. For a page script:
    //   document.querySelector("chat-widget").open()
    // A button only needs the data-chat-open attribute (see the end of this file).
    // Does nothing until the health check has passed.
    open() {
      if (this._ready) this._open();
    }

    _toggle() {
      if (this._isOpen) {
        this._close();
      } else {
        this._open();
      }
    }

    _open() {
      this._isOpen = true;
      const panel = this.shadowRoot.querySelector(".chat-panel");
      const bubble = this.shadowRoot.querySelector(".chat-bubble");
      const input = this.shadowRoot.querySelector(".chat-input");

      panel.classList.add("open");
      bubble.setAttribute("aria-label", "Close chat");
      input.focus();

      // Show greeting on first open
      const messages = this.shadowRoot.querySelector(".chat-messages");
      if (messages.children.length === 0) {
        this._appendMessage("assistant", this._greeting);
      }

      // Get the bot check ready now, so the first message does not wait for its script
      this._initTurnstile();
    }

    _close() {
      this._isOpen = false;
      const panel = this.shadowRoot.querySelector(".chat-panel");
      const bubble = this.shadowRoot.querySelector(".chat-bubble");

      panel.classList.remove("open");
      bubble.setAttribute("aria-label", "Open chat");
    }

    async _sendMessage() {
      const input = this.shadowRoot.querySelector(".chat-input");
      const text = input.value.trim();
      if (!text || this._isStreaming) return;

      input.value = "";
      input.style.height = "auto";
      this._appendMessage("user", text);
      await this._deliver(text);
    }

    // Sends one message, starting a conversation first when there is none. When the
    // conversation no longer exists (the server forgot it: idle too long, or a restart)
    // the same message goes to a new conversation, once: a second "gone" ends in an error.
    async _deliver(text) {
      for (let attempt = 0; attempt < 2; attempt++) {
        if (!this._conversationId && !(await this._startConversation())) return;
        if (!(await this._streamResponse(text))) return;
      }
      this._appendMessage("system", "Failed to start conversation. Please try again.");
    }

    // Creates the conversation, behind the bot check when the server has it on. Resolves to
    // false, after telling the visitor, when that fails.
    async _startConversation() {
      // No second send while the bot check runs: each token starts one conversation
      this._setInputEnabled(false);
      try {
        const botCheckFailed = "Could not confirm you are not a bot. Please try again.";
        const request = { method: "POST" };
        const turnstile = await this._initTurnstile();
        if (turnstile) {
          const token = await this._getTurnstileToken(turnstile);
          if (!token) {
            // The server would refuse this, and the refusal would count against the rate limit
            this._appendMessage("system", botCheckFailed);
            this._setInputEnabled(true);
            return false;
          }
          request.headers = { "Content-Type": "application/json" };
          request.body = JSON.stringify({ turnstile_token: token });
        }
        const res = await fetch(`${this._apiUrl}/conversations`, request);
        if (!res.ok) {
          const errText = res.status === 403
            ? botCheckFailed
            : "Failed to start conversation. Please try again.";
          this._appendMessage("system", errText);
          this._setInputEnabled(true);
          return false;
        }
        const data = await res.json();
        this._conversationId = data.id;
        try {
          sessionStorage.setItem("twin_chat_conv_id", data.id);
        } catch {
          // sessionStorage may be unavailable (privacy settings): continue without it
        }
        return true;
      } catch {
        this._appendMessage("system", "Unable to connect. Please check your network.");
        this._setInputEnabled(true);
        return false;
      }
    }

    // Cloudflare Turnstile (bot check on conversation-create). The server decides whether it
    // is on: GET /config returns a site key only then. Resolves to the rendered widget, or to
    // null when the check is off or could not be set up (a failed setup is tried again on the
    // next call).
    _initTurnstile() {
      if (!this._turnstileInit) {
        this._turnstileInit = this._renderTurnstile().catch(() => {
          this._turnstileInit = null;
          return null;
        });
      }
      return this._turnstileInit;
    }

    async _renderTurnstile() {
      const res = await fetch(`${this._apiUrl}/config`);
      if (!res.ok) throw new Error("config unavailable");
      const config = await res.json();
      const sitekey = config.turnstile_sitekey;
      if (!sitekey) return null;

      if (!window.turnstile) {
        await new Promise((resolve, reject) => {
          const script = document.createElement("script");
          script.src = "https://challenges.cloudflare.com/turnstile/v0/api.js?render=explicit";
          script.async = true;
          script.onload = resolve;
          script.onerror = reject;
          document.head.appendChild(script);
        });
      }

      // The container is a light DOM child of this element, shown inside the panel through
      // the "turnstile" slot. Turnstile's docs do not cover rendering inside a shadow root.
      const container = document.createElement("div");
      container.slot = "turnstile";
      this.appendChild(container);

      const id = window.turnstile.render(container, {
        sitekey,
        execution: "execute",
        appearance: "interaction-only",
        retry: "never",
        "refresh-expired": "never",
        callback: (token) => this._settleTurnstile(token),
        "error-callback": () => this._settleTurnstile(null),
        "timeout-callback": () => this._settleTurnstile(null),
        "unsupported-callback": () => this._settleTurnstile(null),
      });
      return { id, container, used: false };
    }

    // Runs the challenge and resolves to a fresh token (they are single use and expire), or
    // to null when the challenge failed.
    _getTurnstileToken(widget) {
      return new Promise((resolve) => {
        // Give up if Turnstile reports nothing for two minutes, so the input never stays locked
        const giveUp = setTimeout(() => this._settleTurnstile(null), 120000);
        this._turnstileResolve = (token) => {
          clearTimeout(giveUp);
          // Take the challenge box out of the panel again, solved or not
          widget.container.style.display = "none";
          resolve(token);
        };
        widget.container.style.display = "";
        if (widget.used) window.turnstile.reset(widget.id);
        widget.used = true;
        window.turnstile.execute(widget.container);
      });
    }

    _settleTurnstile(token) {
      const resolve = this._turnstileResolve;
      this._turnstileResolve = null;
      if (resolve) resolve(token);
    }

    // Resolves to true when the conversation no longer exists (404). The message was not
    // stored then, and the caller sends it again on a new conversation.
    async _streamResponse(userMessage) {
      this._isStreaming = true;
      this._setInputEnabled(false);

      const assistantEl = this._appendMessage("assistant", "");
      const bubbleEl = assistantEl.querySelector(".message-bubble");
      this._messageBuffer = "";

      // Show animated typing indicator immediately while waiting for response
      const waitingDots = '<div class="thinking-dots"><span></span><span></span><span></span></div>';
      bubbleEl.innerHTML = waitingDots;

      this._abortController = new AbortController();

      try {
        const res = await fetch(
          `${this._apiUrl}/conversations/${this._conversationId}/messages/stream`,
          {
            method: "POST",
            headers: { "Content-Type": "application/json" },
            body: JSON.stringify({ content: userMessage }),
            signal: this._abortController.signal,
          }
        );

        if (!res.ok) {
          if (res.status === 404) {
            // The server forgot the conversation (idle, or a restart): the caller starts fresh
            try { sessionStorage.removeItem("twin_chat_conv_id"); } catch { /* noop */ }
            this._conversationId = null;
            assistantEl.remove();
            return true;
          }
          const errText = res.status === 429
            ? "Rate limited. Please wait a moment and try again."
            : `Error (${res.status}). Please try again.`;
          bubbleEl.textContent = errText;
          assistantEl.className = "message system";
          return;
        }

        const reader = res.body.getReader();
        const decoder = new TextDecoder("utf-8", { fatal: false });
        let sseBuffer = "";
        let gotDone = false;

        while (true) {
          const { done, value } = await reader.read();
          if (done) break;

          sseBuffer += decoder.decode(value, { stream: true });
          // Normalize \r\n to \n — SSE servers may emit either
          sseBuffer = sseBuffer.replace(/\r\n/g, "\n");
          const events = sseBuffer.split("\n\n");
          sseBuffer = events.pop(); // keep incomplete event

          for (const raw of events) {
            const parsed = this._parseSSE(raw);
            if (!parsed) continue;

            const { event, data } = parsed;

            if (event === "text_delta") {
              this._messageBuffer += data.content || "";
              bubbleEl.innerHTML = this._renderMarkdown(this._messageBuffer);
              this._autoScroll();
            } else if (event === "text_replace") {
              // An empty replace takes back what was shown (text the model wrote before a
              // tool call): the bubble waits for the answer again.
              this._messageBuffer = data.content || "";
              bubbleEl.innerHTML = this._messageBuffer
                ? this._renderMarkdown(this._messageBuffer)
                : waitingDots;
              this._autoScroll();
            } else if (event === "tool_start") {
              this._showThinking(true);
            } else if (event === "tool_result") {
              this._showThinking(false);
            } else if (event === "error") {
              this._showThinking(false);
              const errMsg = data.message || "An error occurred.";
              if (data.type === "conversation_limit" || data.type === "ip_daily_limit") {
                try { sessionStorage.removeItem("twin_chat_conv_id"); } catch { /* noop */ }
                this._conversationId = null;
              }
              if (data.retryable) {
                this._appendSystemMessage(errMsg, true, userMessage);
              } else {
                this._appendSystemMessage(errMsg, false);
              }
            } else if (event === "done") {
              gotDone = true;
            }
          }
        }

        // Clean up empty assistant bubble (e.g., output was blocked before any text)
        if (!this._messageBuffer && assistantEl.parentNode) {
          assistantEl.remove();
        }

        // If stream ended without done event and no content was delivered
        if (!gotDone && !this._messageBuffer) {
          this._appendSystemMessage("Connection lost. Please try again.", false);
        }

      } catch (err) {
        if (err.name !== "AbortError") {
          bubbleEl.textContent = "Connection error. Please check your network.";
          assistantEl.className = "message system";
        }
      } finally {
        this._isStreaming = false;
        this._showThinking(false);
        this._setInputEnabled(true);
        this._abortController = null;
      }
    }

    _parseSSE(raw) {
      let event = "message";
      let dataStr = "";

      for (const line of raw.split("\n")) {
        if (line.startsWith("event:")) {
          event = line.slice(6).trim();
        } else if (line.startsWith("data:")) {
          dataStr = line.slice(5).trim();
        }
      }

      if (!dataStr) return null;

      try {
        return { event, data: JSON.parse(dataStr) };
      } catch {
        return { event, data: { content: dataStr } };
      }
    }

    _renderMarkdown(text) {
      // marked.js only together with DOMPurify: marked passes raw HTML and javascript: links
      // through, and the reply is model output. Otherwise the basic formatting below.
      if (typeof window.marked !== "undefined" && typeof window.DOMPurify !== "undefined") {
        try {
          const html = window.DOMPurify.sanitize(window.marked.parse(text));
          // Ensure all links open in new tab safely
          return html.replace(/<a\s+href=/g, '<a target="_blank" rel="noopener noreferrer" href=');
        } catch {
          // Fall through to basic rendering
        }
      }

      // Basic text rendering: escape HTML, convert newlines, basic markdown, linkify URLs
      return this._escapeHtml(text)
        .replace(/\n/g, "<br>")
        .replace(/`([^`]+)`/g, "<code>$1</code>")
        .replace(/\*\*([^*]+)\*\*/g, "<strong>$1</strong>")
        .replace(
          /(?:https?:\/\/[^\s<>)"']+|(?:[\w-]+\.)+(?:com|org|net|io|dev|gr|ai|co|me|app|edu|gov)(?:\/[^\s<>)"']*)?)/gi,
          (match) => {
            const cleaned = match.replace(/[.,;:!?)]+$/, "");
            const after = match.slice(cleaned.length);
            const href = cleaned.startsWith("http") ? cleaned : "https://" + cleaned;
            return '<a href="' + href + '" target="_blank" rel="noopener noreferrer">' + cleaned + "</a>" + after;
          }
        );
    }

    _escapeHtml(text) {
      const div = document.createElement("div");
      div.textContent = text;
      return div.innerHTML;
    }

    _appendMessage(role, content) {
      const messages = this.shadowRoot.querySelector(".chat-messages");
      const wrapper = document.createElement("div");
      wrapper.className = `message ${role}`;

      const bubble = document.createElement("div");
      bubble.className = "message-bubble";

      if (role === "user") {
        bubble.textContent = content;
      } else {
        bubble.innerHTML = content ? this._renderMarkdown(content) : "";
      }

      wrapper.appendChild(bubble);
      messages.appendChild(wrapper);
      this._autoScroll();
      return wrapper;
    }

    _appendSystemMessage(text, retryable, retryMessage) {
      const wrapper = this._appendMessage("system", text);
      if (retryable && retryMessage) {
        const btn = document.createElement("button");
        btn.className = "retry-btn";
        btn.textContent = "Retry";
        btn.addEventListener("click", () => {
          wrapper.remove();
          this._deliver(retryMessage);
        });
        wrapper.querySelector(".message-bubble").appendChild(btn);
      }
    }

    _showThinking(show) {
      const messages = this.shadowRoot.querySelector(".chat-messages");
      let thinking = this.shadowRoot.querySelector(".thinking");

      if (show && !thinking) {
        thinking = document.createElement("div");
        thinking.className = "thinking";
        thinking.innerHTML = `
          <div class="thinking-dots">
            <span></span><span></span><span></span>
          </div>
          Searching...
        `;
        messages.appendChild(thinking);
        this._autoScroll();
      } else if (!show && thinking) {
        thinking.remove();
      }
    }

    _setInputEnabled(enabled) {
      const input = this.shadowRoot.querySelector(".chat-input");
      const sendBtn = this.shadowRoot.querySelector(".chat-send");
      input.disabled = !enabled;
      sendBtn.disabled = !enabled;
      if (enabled) input.focus();
    }

    _autoScroll() {
      const messages = this.shadowRoot.querySelector(".chat-messages");
      const isNearBottom = messages.scrollHeight - messages.scrollTop - messages.clientHeight < 50;
      if (isNearBottom) {
        messages.scrollTop = messages.scrollHeight;
      }
    }
  }

  customElements.define("chat-widget", ChatWidget);

  // A click on any element marked data-chat-open (the "Talk to this Project" button) opens
  // the chat. Listened for on the document, so the element needs no script of its own.
  document.addEventListener("click", (e) => {
    const opener = e.target instanceof Element ? e.target.closest("[data-chat-open]") : null;
    if (!opener) return;
    e.preventDefault();
    document.querySelector("chat-widget")?.open();
  });

  // Auto-create widget if loaded via script tag with data attributes. An async script can run
  // after DOMContentLoaded has fired, so only wait for it while the page is still parsing.
  if (currentScript && currentScript.getAttribute("data-api-url")) {
    const create = () => {
      if (!document.querySelector("chat-widget")) {
        const widget = document.createElement("chat-widget");
        // Copy data attributes from script to element
        for (const attr of currentScript.attributes) {
          if (attr.name.startsWith("data-")) {
            widget.setAttribute(attr.name, attr.value);
          }
        }
        document.body.appendChild(widget);
      }
    };
    if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", create);
    else create();
  }
})();
