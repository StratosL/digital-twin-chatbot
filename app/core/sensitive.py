"""Deny list for the current employer and private career topics (D-2).

Single source of truth for the output guard (`app/chat/guards.py`) and the corpus scrubber
(`scripts/scrub_corpus.py`). This is the one place in the repo where these terms are spelled
out, because it is what enforces the block. Keep it stdlib only: the scrubber imports it
without loading settings.

The terms below belong to the sample persona and are made up: "Init" and "Quillfield" are
fictional companies. Put your own here.
"""

import re

# The employer, its parent group and the team. The longer group name comes first so it is
# reported whole.
EMPLOYER_TERMS: list[str] = ["Init", "Quillfield Group", "Quillfield", "Applied AI Lab"]

# The employer's industry. The prompt forbids naming it, and these make that a hard block too.
INDUSTRY_TERMS: list[str] = ["insurtech", "reinsurance"]

# Career topics that belong neither in the corpus nor in a reply.
SENSITIVE_TERMS: list[str] = [
    *EMPLOYER_TERMS,
    *INDUSTRY_TERMS,
    "salary",
    "compensation history",
    "promotion case",
]

_ALTERNATION = "|".join(re.escape(term) for term in SENSITIVE_TERMS)

# Whole words, any case. The short employer name must not fire inside "reinitialize".
SENSITIVE_PATTERN: re.Pattern[str] = re.compile(rf"\b(?:{_ALTERNATION})\b", re.I)

# For a reply that is still streaming. The end of the text is not a word boundary there,
# because the next chunk may continue the word (the short employer name is how "Initializer"
# starts).
# A term only counts once a non-word character follows it.
_OPEN_STREAM_PATTERN: re.Pattern[str] = re.compile(rf"\b(?:{_ALTERNATION})(?=\W)", re.I)


def find_sensitive(text: str, *, stream_open: bool = False) -> list[str]:
    """Return every deny-listed term found in the text, as it is written there.

    With `stream_open`, a term at the very end of the text is left out. The next chunk settles
    it, or a last call without the flag once the stream has finished.
    """
    pattern = _OPEN_STREAM_PATTERN if stream_open else SENSITIVE_PATTERN
    return [match.group() for match in pattern.finditer(text)]
