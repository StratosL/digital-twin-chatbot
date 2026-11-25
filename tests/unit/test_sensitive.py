"""Deny list (KB-5): every listed term is found as a whole word, in any case, and nothing else.

The terms are read from the module and never spelled out here: `app/core/sensitive.py` is the
one place in the repo that names them.
"""

import pytest

from app.core.sensitive import EMPLOYER_TERMS, INDUSTRY_TERMS, SENSITIVE_TERMS, find_sensitive


def test_sensitive_terms_include_every_employer_term():
    assert set(EMPLOYER_TERMS) <= set(SENSITIVE_TERMS)


def test_sensitive_terms_include_every_industry_term():
    assert set(INDUSTRY_TERMS) <= set(SENSITIVE_TERMS)


@pytest.mark.parametrize("term", SENSITIVE_TERMS)
def test_find_sensitive_finds_each_term(term: str):
    assert find_sensitive(f"These days I work at {term}.")


@pytest.mark.parametrize("term", SENSITIVE_TERMS)
def test_find_sensitive_ignores_case(term: str):
    assert find_sensitive(f"about {term.lower()}, then") == [term.lower()]
    assert find_sensitive(f"about {term.upper()}, then") == [term.upper()]


def test_find_sensitive_returns_the_term_as_written():
    term = EMPLOYER_TERMS[0]
    assert find_sensitive(f"I work at {term}") == [term]


def test_find_sensitive_reports_the_longest_name_whole():
    """A name that contains a shorter listed name is one hit, not two."""
    longest = max(EMPLOYER_TERMS, key=len)
    assert find_sensitive(f"It belongs to {longest}.") == [longest]


def test_find_sensitive_returns_every_hit():
    first, second = EMPLOYER_TERMS[0], SENSITIVE_TERMS[-1]
    assert find_sensitive(f"{first} and my {second}") == [first, second]


@pytest.mark.parametrize(
    "text",
    [
        "I build production AI systems.",
        "My home server ran its initial setup on its own.",
        "For example, the maxima of that curve.",
        "The Initializer runs first, and I wrote about agentic AI.",
        "",
    ],
)
def test_find_sensitive_passes_clean_text(text: str):
    assert find_sensitive(text) == []


def _inner_terms(term: str) -> list[str]:
    """Listed terms that are a part of this longer listed term."""
    return [other for other in SENSITIVE_TERMS if other != term and other in term]


@pytest.mark.parametrize("term", [term for term in SENSITIVE_TERMS if not _inner_terms(term)])
def test_find_sensitive_open_stream_leaves_out_a_term_at_the_very_end(term: str):
    """Mid-stream the word may not be finished, so the end of the text is not a boundary."""
    assert find_sensitive(f"I work at {term}", stream_open=True) == []
    assert find_sensitive(f"I work at {term}") == [term]


@pytest.mark.parametrize("term", [term for term in SENSITIVE_TERMS if _inner_terms(term)])
def test_find_sensitive_open_stream_finds_the_finished_name_inside_a_longer_one(term: str):
    """The shorter name is already followed by a space, so it does not wait for more text."""
    assert find_sensitive(f"It belongs to {term}", stream_open=True) == _inner_terms(term)


@pytest.mark.parametrize("term", SENSITIVE_TERMS)
def test_find_sensitive_open_stream_finds_a_term_once_a_non_word_character_follows(term: str):
    assert find_sensitive(f"I work at {term}.", stream_open=True) == [term]
    assert find_sensitive(f"At {term} these days", stream_open=True) == [term]


def test_find_sensitive_ignores_the_short_name_inside_a_word():
    """The short employer name starts many common words, so it only counts as a whole word."""
    short = min(EMPLOYER_TERMS, key=len)
    assert find_sensitive(f"re{short.lower()}ialize and RE{short.upper()}IALIZE") == []
