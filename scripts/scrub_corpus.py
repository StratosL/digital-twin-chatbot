"""Corpus scrubber: fail the build when the knowledge base carries a deny-listed term (KB-5).

Run by `make ci` and the GitHub workflow against the file the app ships. Exit code 0 means
clean, 1 means at least one problem (printed one per line).
"""

import json
import sys
from pathlib import Path

from app.core.sensitive import SENSITIVE_PATTERN

# The same file as app.knowledge.loader.KNOWLEDGE_DATA_PATH. It is not imported from there, so
# the scrubber runs without loading settings or the database layer.
KNOWLEDGE_DATA_PATH = (
    Path(__file__).resolve().parent.parent / "app" / "knowledge" / "data" / "knowledge.json"
)

_SNIPPET_RADIUS = 40


def find_violations(entries: list[dict[str, object]]) -> list[str]:
    """Return one line per problem: a deny-listed term, or an id that is not a unique integer."""
    violations: list[str] = []
    seen_ids: set[object] = set()
    for entry in entries:
        entry_id = entry.get("id")
        # sqlite-vec needs integer primary keys, and bool is a subclass of int.
        if isinstance(entry_id, bool) or not isinstance(entry_id, int):
            violations.append(f"id={entry_id!r}: id is not an integer")
        elif entry_id in seen_ids:
            violations.append(f"id={entry_id}: duplicate id")
        seen_ids.add(entry_id)

        # Every text field reaches the model (question, answer and category).
        for field, value in entry.items():
            if not isinstance(value, str):
                continue
            for match in SENSITIVE_PATTERN.finditer(value):
                start = max(0, match.start() - _SNIPPET_RADIUS)
                snippet = value[start : match.end() + _SNIPPET_RADIUS]
                violations.append(
                    f"id={entry_id!r} {field}: deny-listed term {match.group()!r} in {snippet!r}"
                )
    return violations


def main(path: Path = KNOWLEDGE_DATA_PATH) -> int:
    entries = json.loads(path.read_text(encoding="utf-8"))
    violations = find_violations(entries)
    for line in violations:
        print(line)
    if violations:
        print(f"FAILED: {len(violations)} problem(s) in {path}")
        return 1
    print(f"{len(entries)} entries clean")
    return 0


if __name__ == "__main__":
    sys.exit(main())
