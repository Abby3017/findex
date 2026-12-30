"""Tests for the agent pilot. Run with pytest."""

import json

import numpy as np
import pytest

from experiments.multihiertt.agent_pilot import audit
from experiments.multihiertt.agent_pilot import clues
from experiments.multihiertt.agent_pilot import prepare
from experiments.multihiertt.agent_pilot import score_pilot
from experiments.multihiertt.agent_pilot import session
from experiments.multihiertt.agent_pilot import simple_rule
from experiments.multihiertt.agent_pilot import text_search
from experiments.multihiertt.agent_pilot import tool
from experiments.multihiertt.table_search import table_parser

_TEXTS = [
    "Alcoa grants options to staff.\nThe assumptions in 2009 were as follows:",
    "| | 2009 |\n| Alcoa volatility assumptions | 31.25% |\nLater text.",
    "Boeing sold aircraft in 2012.\nDeliveries rose.",
    "Boeing revenue was 1,234 in 2012.\nIt rose.",
] + [f"Filler passage {word} here.\nIt ends." for word in "abcdefgh"]


def _make_pilot() -> prepare.PilotData:
    passages = [
        table_parser.parse_passage(text, clean=True, damaged=False)
        for text in _TEXTS
    ]
    return prepare.PilotData(
        questions={"Q01": "What was the volatility in 2009?"},
        positions={"Q01": 0},
        starts={"Q01": [0, 2]},
        texts=_TEXTS,
        passages=passages,
        names=clues.find_names(_TEXTS),
        index=clues.build_index(_TEXTS),
        search=text_search.build(_TEXTS, passages),
    )


@pytest.mark.parametrize(
    ("line", "expected"),
    [
        ("Sales were as follows (in millions):", True),
        ("The following table shows our debt.", True),
        ("Amounts are in the table below", True),
        ("Sales rose in 2009.", False),
        ("| Total: | 5 |", False),
    ],
)
def test_announces_table(line, expected):
    assert clues.announces_table(f"First line.\n{line}") is expected


def test_find_amounts_skips_years_and_small_numbers():
    text = "In 2009 we paid $1,234 and 31.25% on 12 notes, 5,000 in all."
    assert clues.find_amounts(text) == {"1234", "31.25"}


def test_find_names_needs_capitals_everywhere():
    names = clues.find_names(["Alcoa Revenue", "alloy revenue of Alcoa"])
    assert names == [{"alcoa"}, {"alcoa"}]


def test_relate_prefers_the_announced_table():
    strength = clues.build_index(_TEXTS).relate(0)
    assert np.argmax(strength) == 1
    assert strength[0] == 0


class _FixedRelations:
    """Stands in for a clue index: passages 1 and 2 are related to 0."""

    def relate(self, passage: int) -> np.ndarray:
        """Returns a strong, a weak and no relation."""
        return np.array([0.0, 2.0, 0.9, 0.0]) * (passage == 0)


def test_simple_rule_lifts_strong_relatives_only():
    scores = np.array([[2.0, 0.0, 1.0, 0.8]])
    moved = simple_rule.move_related_up(scores, _FixedRelations())
    np.testing.assert_allclose(moved, [[1.0, 0.7, 0.5, 0.4]])


def test_text_search_finds_words_and_pairs():
    found = _make_pilot().search.search("volatility assumptions 2009", 3)
    assert found[0] == 1


def test_session_refuses_more_than_the_limits(tmp_path):
    state = session.Session("Q01", tmp_path / "Q01.json")
    for _ in range(session.MAX_SEARCHES):
        state.count_search()
    with pytest.raises(session.RefusedError):
        state.count_search()
    for number in range(session.MAX_READS):
        state.count_read(str(number))
    state.count_read("0")
    with pytest.raises(session.RefusedError):
        state.count_read("one more")


def test_tool_reads_related_and_submits_once(tmp_path):
    pilot = _make_pilot()
    state = session.Session("Q01", tmp_path / "Q01.json")
    assert "QUESTION Q01" in tool.run(pilot, state, "start", "")
    code = state.code_for(0)
    assert "Alcoa grants" in tool.run(pilot, state, "read", code)
    assert "31.25%" not in tool.run(pilot, state, "read", code)
    tool.run(pilot, state, "related", code)
    assert 1 in state.codes.values()
    entry = {"code": code, "role": "answers", "reason": "x"}
    answer = json.dumps({"none_fits": False, "passages": [entry]})
    tool.run(pilot, state, "submit", answer)
    with pytest.raises(session.RefusedError):
        tool.run(pilot, state, "submit", answer)


def test_unknown_codes_are_refused(tmp_path):
    state = session.Session("Q01", tmp_path / "Q01.json")
    with pytest.raises(session.RefusedError):
        tool.run(_make_pilot(), state, "read", "ZZZ")


def test_put_first_keeps_the_rest_in_order():
    scores = score_pilot.put_first(np.array([5.0, 4.0, 3.0, 2.0]), [3, 1])
    assert np.argsort(-scores).tolist() == [3, 1, 0, 2]


def test_audit_reports_only_other_commands():
    allowed = "cd /x && ./ask read Q01 ABC | head -5\nA=/x/ask; $A start Q02"
    assert not audit.find_other_commands(allowed, "/x/ask")
    peek = "/x/ask start Q01; cat /data/labels.tsv; head /data/labels.tsv"
    assert len(audit.find_other_commands(peek, "/x/ask")) == 2
