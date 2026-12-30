"""Tests for the table search package. Run with pytest."""

import numpy as np
import pytest

from experiments.multihiertt.table_search import pieces
from experiments.multihiertt.table_search import ranking
from experiments.multihiertt.table_search import signals
from experiments.multihiertt.table_search import table_parser
from experiments.multihiertt.table_search import text_cleanup

_TABLE = """Changes in the balance were as follows (in millions):
| | 2017 | 2016 |
| Equity: | | |
| Active-1 | $311 | $275 |
| Total | 311 | 275 |
| Cash | (5) | \u2014 |
Later text."""

_DAMAGED = """the company 2019s results 2014 as expected
in millions | 2014 | 2013
------------ | ---- | ----
sales        | $ 2014 | -12 ( 12 )"""


@pytest.mark.parametrize(
    ("cell", "unit", "value"),
    [
        ("$ (1,200)", "million", -1.2e9),
        ("$-58", "unknown", -58.0),
        ("12%", "million", 0.12),
        ("(3.5%)", "unknown", -0.035),
        ("\u2014", "unknown", None),
    ],
)
def test_parse_number(cell, unit, value):
    number = text_cleanup.parse_number(cell, unit)
    assert number.raw == cell
    assert number.value == (None if value is None else pytest.approx(value))


def test_parse_number_rejects_words():
    assert text_cleanup.parse_number("Alpine, CA") is None


def test_repair_keeps_real_years():
    text = "sales in 2014 rose ; december 31 , 2014 and the bank 2019s loans"
    repaired = text_cleanup.repair_punctuation(text)
    assert "in 2014 rose" in repaired and ", 2014 and" in repaired
    assert "bank's loans" in repaired


def test_parse_passage_reads_headings_and_context():
    passage = table_parser.parse_passage(_TABLE, clean=True, damaged=False)
    table = passage.tables[0]
    assert table.headers == ["2017", "2016"]
    assert [(r.parent, r.label) for r in table.rows] == [
        ("Equity", "Active"),
        ("Equity", "Total"),
        ("", "Cash"),
    ]
    assert table.unit == "million" and table.caption_source == "guessed"
    assert len(passage.paragraphs) == 2


def test_parse_passage_repairs_dashes_in_the_body_only():
    passage = table_parser.parse_passage(_DAMAGED, clean=True, damaged=True)
    table = passage.tables[0]
    assert table.headers == ["2014", "2013"]
    assert table.rows[0].values == ["\u2014", "-12"]
    assert "company's results \u2014 as" in passage.paragraphs[0]


def test_group_rows_follows_headings():
    rows = [
        table_parser.TableRow("A" if i < 7 else "B", str(i), ["1"])
        for i in range(14)
    ]
    assert pieces.group_rows(rows) == [(0, 6), (7, 13)]


def test_every_row_is_in_one_group():
    rows = [table_parser.TableRow("", str(i), ["1"]) for i in range(30)]
    covered = [
        index
        for first, last in pieces.group_rows(rows)
        for index in range(first, last + 1)
    ]
    assert covered == list(range(30))


def test_pool_pieces_adds_a_bonus_for_the_other_kind():
    kinds = pieces.PieceKind
    items = [
        pieces.Piece("", kinds.ROW, 0),
        pieces.Piece("", kinds.PARAGRAPH, 0),
        pieces.Piece("", kinds.ROW, 1),
    ]
    scores = np.array([[7.0, 6.0, 8.0]])
    np.testing.assert_allclose(
        ranking.pool_pieces(scores, items, 2), [[7.0, 8.0]]
    )
    np.testing.assert_allclose(
        ranking.pool_pieces(scores, items, 2, 0.5), [[10.0, 8.0]]
    )


def test_vote_per_passage_adds_votes_of_the_best_pieces():
    scores = np.array([[0.9, 0.8, 0.7, 0.1], [0.1, 0.2, 0.3, 0.4]])
    owners = np.array([0, 1, 1, 2])
    votes = ranking.vote_per_passage(scores, owners, 4, depth=3)
    np.testing.assert_allclose(
        votes,
        [
            [1 / 61, 1 / 62 + 1 / 63, 0.0, 0.0],
            [0.0, 1 / 62 + 1 / 63, 1 / 61, 0.0],
        ],
    )


def test_year_factors_halve_other_years():
    factors = signals.year_factors(
        ["sales in 2010", "sales"], ["2010 and 2011", "2009"]
    )
    np.testing.assert_allclose(factors, [[1.0, 0.5], [1.0, 1.0]])
