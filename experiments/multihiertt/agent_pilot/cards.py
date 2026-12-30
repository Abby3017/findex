"""Describes a passage in a few lines, by rules only."""

import collections
import re

from experiments.multihiertt.agent_pilot import clues
from experiments.multihiertt.table_search import table_parser
from experiments.multihiertt.table_search import text_cleanup
from experiments.multihiertt.table_search import tokenizer

_LINE_LENGTH = 160
_MAX_NAMES = 8
_MAX_LABELS = 12
_SNIPPET_WORDS = 40
_NAME_RUN_PATTERN = re.compile(
    r"\b[A-Z][A-Za-z0-9&\-]{2,}(?: (?:of |and |& )?[A-Z][A-Za-z0-9&\-]+){0,3}"
)


def _shorten(line: str, keep_end: bool = False) -> str:
    if len(line) <= _LINE_LENGTH:
        return line
    if keep_end:
        return "..." + line[-_LINE_LENGTH:]
    return line[:_LINE_LENGTH] + "..."


def find_name_phrases(text: str, rare_names: set[str]) -> list[str]:
    """Returns the most frequent capitalised phrases with a rare name."""
    counts = collections.Counter(
        phrase
        for phrase in _NAME_RUN_PATTERN.findall(text)
        if any(word.lower() in rare_names for word in phrase.split())
    )
    return [phrase for phrase, _ in counts.most_common(_MAX_NAMES)]


def describe(
    text: str, passage: table_parser.ParsedPassage, rare_names: set[str]
) -> str:
    """Writes the card of a passage.

    Args:
        text: The raw passage.
        passage: The parsed passage.
        rare_names: Lower-case words that count as names.
    """
    cleaned = text_cleanup.clean_text(text)
    lines = clues.read_lines(cleaned)
    labels = [row.label for t in passage.tables for row in t.rows if row.label]
    labels = list(dict.fromkeys(labels))
    units = [t.unit for t in passage.tables if t.unit != "unknown"]
    years = sorted(text_cleanup.find_years(cleaned))
    shown = "; ".join(labels[:_MAX_LABELS])
    if len(labels) > _MAX_LABELS:
        shown += f"; and {len(labels) - _MAX_LABELS} more"
    return "\n".join(
        [
            "  names: " + ", ".join(find_name_phrases(cleaned, rare_names)),
            "  years: " + ", ".join(years[-_MAX_LABELS:]),
            "  units: " + ", ".join(dict.fromkeys(units)),
            "  first line: " + _shorten(lines[0]),
            "  last line: " + _shorten(lines[-1], keep_end=True),
            "  row labels: " + shown,
        ]
    )


def find_snippet(text: str, query: str) -> str:
    """Returns the 40 words that hold the most different query words."""
    words = text_cleanup.clean_text(text).split()
    wanted = set(tokenizer.tokenize(query))
    keys = [set(tokenizer.tokenize(word)) & wanted for word in words]
    best_start, best_count = 0, -1
    for start in range(0, max(1, len(words) - _SNIPPET_WORDS // 2), 10):
        found = set().union(*keys[start : start + _SNIPPET_WORDS])
        if len(found) > best_count:
            best_start, best_count = start, len(found)
    return " ".join(words[best_start : best_start + _SNIPPET_WORDS])
