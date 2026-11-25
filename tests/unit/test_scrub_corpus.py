"""Corpus scrubber (KB-5): the shipped knowledge base is clean, a planted term fails the build.

The planted terms come from `app/core/sensitive.py` and are never spelled out here.
"""

import json
from pathlib import Path

import pytest

from app.core.sensitive import SENSITIVE_TERMS
from app.knowledge.loader import KNOWLEDGE_DATA_PATH
from scripts import scrub_corpus


def _entry(entry_id: object = 1, **fields: str) -> dict[str, object]:
    return {
        "id": entry_id,
        "category": "experience",
        "question": "What is John working on?",
        "answer": "I build production AI systems.",
        **fields,
    }


def _write(tmp_path: Path, entries: list[dict[str, object]]) -> Path:
    path = tmp_path / "knowledge.json"
    path.write_text(json.dumps(entries), encoding="utf-8")
    return path


def test_scrubber_reads_the_file_the_app_ships():
    assert scrub_corpus.KNOWLEDGE_DATA_PATH == KNOWLEDGE_DATA_PATH.resolve()


def test_shipped_corpus_is_clean(capsys: pytest.CaptureFixture[str]):
    assert scrub_corpus.main() == 0
    assert "entries clean" in capsys.readouterr().out


def test_clean_file_passes(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    path = _write(tmp_path, [_entry(1), _entry(2)])
    assert scrub_corpus.main(path) == 0
    assert "2 entries clean" in capsys.readouterr().out


@pytest.mark.parametrize("term", SENSITIVE_TERMS)
def test_planted_term_fails_the_build(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], term: str
):
    path = _write(tmp_path, [_entry(1), _entry(7, answer=f"These days I work at {term}.")])
    assert scrub_corpus.main(path) == 1
    out = capsys.readouterr().out
    assert "id=7 answer" in out
    assert repr(term) in out
    assert "id=1" not in out


@pytest.mark.parametrize("field", ["question", "answer", "category"])
def test_every_text_field_is_scanned(field: str):
    violations = scrub_corpus.find_violations([_entry(3, **{field: SENSITIVE_TERMS[0]})])
    assert len(violations) == 1
    assert f"id=3 {field}" in violations[0]


def test_term_inside_a_word_is_not_a_hit():
    short = min(SENSITIVE_TERMS, key=len)
    assert (
        scrub_corpus.find_violations([_entry(answer=f"I re{short.lower()}ialize the cache.")]) == []
    )


def test_duplicate_id_fails():
    violations = scrub_corpus.find_violations([_entry(5), _entry(5)])
    assert violations == ["id=5: duplicate id"]


@pytest.mark.parametrize("bad_id", ["12", 1.5, None, True])
def test_non_integer_id_fails(bad_id: object):
    violations = scrub_corpus.find_violations([_entry(bad_id)])
    assert violations == [f"id={bad_id!r}: id is not an integer"]
