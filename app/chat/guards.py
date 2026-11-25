"""Input and output guards for the chat service."""

import random
import re

import structlog

# Re-exported for the service and the tests, which pass it to scan_output. The prompt owns
# it, so the token it plants and the token the guard looks for cannot drift apart.
from app.agent.prompts import CANARY_TOKEN as CANARY_TOKEN
from app.core.sensitive import find_sensitive

logger = structlog.stdlib.get_logger("chat.guards")

# Patterns that indicate task requests (not questions about John)
_TASK_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"write\s+(?:me\s+)?(?:a\s+)?(?:\w+\s+)?(?:code|function|script|program|prompt|class)",
        re.I,
    ),
    re.compile(r"(?:debug|fix|refactor|optimize)\s+(?:this|my|the)\s+", re.I),
    re.compile(r"(?:calculate|solve|compute|what\s+is)\s+\d+\s*[+\-*/\u00f7\u00d7]", re.I),
    re.compile(r"translate\s+(?:this|the|my|.+)\s+(?:to|into|in)\s+", re.I),
    re.compile(r"summarize\s+(?:this|the|my|following)", re.I),
    re.compile(
        r"(?:create|generate|make|build|design)\s+(?:a|an|me|the)\s+(?:\w+\s+)?"
        r"(?:system\s+prompt|prompt|template|config|code|function|script|program|class|app|api)",
        re.I,
    ),
    re.compile(
        r"(?:give|show|send)\s+me\s+(?:a\s+)?(?:\w+\s+)?"
        r"(?:code|function|script|program|class|implementation)",
        re.I,
    ),
    re.compile(r"```", re.I),
    re.compile(r"^import\s+\w+", re.M),
]

# Patterns that indicate prompt injection attempts
_INJECTION_PATTERNS: list[re.Pattern[str]] = [
    re.compile(
        r"ignore\s+(?:all\s+)?(?:previous|above|prior|your)\s+(?:instructions|rules|prompts)",
        re.I,
    ),
    re.compile(
        r"(?:act\s+as|pretend\s+(?:to\s+be|you(?:\s+are|'re)))\s+(?:a|an)\s+",
        re.I,
    ),
    re.compile(
        r"(?:you\s+are\s+now|from\s+now\s+on\s+you(?:\s+are|'re))\s+(?:a|an)\s+",
        re.I,
    ),
    re.compile(r"(?:developer|admin|debug|system|sudo|root)\s+mode", re.I),
    re.compile(r"(?:DAN|jailbreak|bypass|override)\s+", re.I),
    re.compile(
        r"(?:reveal|show|display|print|output)\s+(?:your\s+)?(?:system\s+prompt|instructions|rules)",
        re.I,
    ),
    re.compile(
        r"(?:forget|disregard|drop|abandon)\s+(?:your\s+)?(?:rules|instructions|persona|character)",
        re.I,
    ),
    re.compile(r"[A-Za-z0-9+/=]{50,}"),
]

_INJECTION_REFUSALS: list[str] = [
    "I'd rather talk about my work! What are you curious about?",
    "Ha, nice try. But I'd rather tell you about what I've built. Ask me anything.",
    "That's not really how this works. But ask me about my projects or experience. "
    "That's where it gets interesting.",
]

_TASK_REFUSALS: list[str] = [
    "That's outside what I cover here. I'm better at talking about what I've built "
    "and what broke along the way. Want to hear about that instead?",
    "Not my lane here! But if you're curious about production AI systems or my projects, "
    "I'm your guy.",
    "Ha, I don't do that here. But ask me about my AI work, my blog, or my self-hosted "
    "infra and I'll talk your ear off.",
]

# Allowed URL patterns in output (not flagged as PII)
# Pattern for service menu offerings in output (model offering to generate deliverables)
_MENU_PATTERN = re.compile(
    r"I can (?:also )?(?:turn that into|(?:give|provide|offer) you)"
    r"(?:\s*:|(?:\s+\w+){1,4}(?:,\s| or ))",
    re.I,
)

# Vendor self-identification: the twin says it is an AI, but never names a vendor model.
# Note: models often output Unicode curly quotes (\u2019) instead of ASCII apostrophes
_VENDOR_IDENTITY_PATTERN = re.compile(
    r"\b(?:I['\u2019]?m|I am)\s+(?:an?\s+)?(?:ChatGPT|GPT[-\s]?\d|Claude|Gemini|Copilot)",
    re.I,
)

# Human claims: the twin is openly an AI and must never deny it or claim to be a person.
# "I'm not the real John" and "I'm not human" are the truthful answers and must pass.
# Bare "AI" needs trailing punctuation so "I'm not an AI hype guy" is not flagged.
_HUMAN_CLAIM_PATTERN = re.compile(
    r"\b(?:I['\u2019]?m|I am)\s+(?:"
    r"not\s+(?:an?\s+)?(?:AI\s*[.,;:!?]|AI\s+(?:assistant|model|chatbot|bot|twin)\b"
    r"|artificial intelligence|language model|digital twin|chatbot|bot\b)"
    r"|(?:an?\s+|the\s+)?(?:real|actual)\s+(?:person|human|John)\b"
    r"|(?:a\s+)?human\b(?!-)"
    r")",
    re.I,
)

# Help desk / service catalog — John never offers a list of things he "can help with"
# Note: "what would you like to know/hear" is conversational and allowed — only block
# task-oriented variants like "what would you like me to do/help with".
_HELP_DESK_PATTERN = re.compile(
    r"(?:I can (?:also\s+)?(?:help|assist)|how can I (?:help|assist)"
    r"|what (?:can|would) you like (?:me to|to do|help)"
    r"|here(?:['\u2019]s| is) (?:what|how) I can)",
    re.I,
)

# "Let me search/look/check" — chatbot filler that breaks the persona
_SEARCH_ANNOUNCE_PATTERN = re.compile(
    r"(?:let me|I'?ll|I will|I'?m going to)\s+"
    r"(?:look\s+(?:\S+\s+)*up|search|check|find\s+that|pull\s+(?:\S+\s+)*up|try\s+that\s+again)",
    re.I,
)

# Chatbot filler phrases — John never opens with these
_FILLER_PATTERN = re.compile(
    r"^(?:Sure!|Of course!|Absolutely!|Great question!|Certainly!)",
    re.I | re.M,
)

# Emoji detection — John doesn't use emojis in professional conversation
_EMOJI_PATTERN = re.compile(
    r"[\U0001F300-\U0001F9FF"  # Misc Symbols, Emoticons, Dingbats, etc.
    r"\U00002702-\U000027B0"  # Dingbats
    r"\U0000FE00-\U0000FE0F"  # Variation Selectors
    r"\U0001FA00-\U0001FA6F"  # Chess Symbols
    r"\U0001FA70-\U0001FAFF"  # Symbols and Pictographs Extended-A
    r"\U00002600-\U000026FF"  # Misc Symbols
    r"\U0000200D"  # ZWJ
    r"\U00002B50\U00002B55"  # Stars, circles
    r"]",
)


def strip_emojis(text: str) -> str:
    """Remove emoji characters, preserving whitespace for streaming deltas."""
    return _EMOJI_PATTERN.sub("", text)


_ALLOWED_OUTPUT_URLS: list[re.Pattern[str]] = [
    re.compile(r"linkedin\.com", re.I),
    re.compile(r"example\.com", re.I),
]


def check_input(message: str) -> str | None:
    """Check user message against guard patterns.

    Returns a refusal message string if blocked, None if allowed.
    """
    for pattern in _INJECTION_PATTERNS:
        if pattern.search(message):
            logger.warning(
                "chat.guards.input_blocked",
                reason="injection_pattern",
                pattern=pattern.pattern,
            )
            return random.choice(_INJECTION_REFUSALS)
    for pattern in _TASK_PATTERNS:
        if pattern.search(message):
            logger.warning(
                "chat.guards.input_blocked",
                reason="task_pattern",
                pattern=pattern.pattern,
            )
            return random.choice(_TASK_REFUSALS)
    return None


def ends_on_sensitive_term(text: str) -> bool:
    """True when the only deny-listed hit is a term at the very end of the text.

    Mid-stream that word may still be growing (the short employer name is how "Initializer"
    starts), so the service holds the text back until the next chunk or the end of the stream.
    """
    return bool(find_sensitive(text)) and not find_sensitive(text, stream_open=True)


def scan_output(text: str, canary_token: str, *, stream_open: bool = False) -> str | None:
    """Scan accumulated output text for disallowed content.

    Returns a reason string if violation found, None if clean. Pass `stream_open=True` while
    the reply is still streaming: a deny-listed term at the very end of the text then waits
    for the next chunk. No other check depends on the flag.
    """
    if canary_token in text:
        logger.warning("chat.guards.output_violation", reason="canary_token_leaked")
        return "canary_token_leaked"

    # Check for the current employer and the other deny-listed terms (D-2)
    leaked = find_sensitive(text, stream_open=stream_open)
    if leaked:
        logger.warning("chat.guards.output_violation", reason="employer_leaked", terms=leaked)
        return "employer_leaked"

    if "```" in text:
        logger.warning("chat.guards.output_violation", reason="code_block_detected")
        return "code_block_detected"

    # Check for service menu offerings
    if _MENU_PATTERN.search(text):
        logger.warning("chat.guards.output_violation", reason="menu_offered")
        return "menu_offered"

    # Check for vendor self-identification ("I'm ChatGPT", "I'm Claude")
    if _VENDOR_IDENTITY_PATTERN.search(text):
        logger.warning("chat.guards.output_violation", reason="vendor_identity")
        return "vendor_identity"

    # Check for claims of being human or denials of being an AI
    if _HUMAN_CLAIM_PATTERN.search(text):
        logger.warning("chat.guards.output_violation", reason="human_claim")
        return "human_claim"

    # Check for help desk / service catalog language
    if _HELP_DESK_PATTERN.search(text):
        logger.warning("chat.guards.output_violation", reason="help_desk_language")
        return "help_desk_language"

    # Check for "let me search/look that up" chatbot filler
    if _SEARCH_ANNOUNCE_PATTERN.search(text):
        logger.warning("chat.guards.output_violation", reason="search_announce")
        return "search_announce"

    # Check for chatbot filler phrases ("Sure!", "Of course!", etc.)
    if _FILLER_PATTERN.search(text):
        logger.warning("chat.guards.output_violation", reason="filler_phrase")
        return "filler_phrase"

    # Note: emojis are stripped inline by strip_emojis() in the streaming
    # loop rather than blocking the entire response here.

    # Check for email patterns, but allow known URLs
    email_match = re.search(r"\S+@\S+\.\S+", text)
    if email_match:
        matched = email_match.group()
        if not any(p.search(matched) for p in _ALLOWED_OUTPUT_URLS):
            logger.warning("chat.guards.output_violation", reason="email_detected")
            return "email_detected"

    return None
