"""Tests for the reordering. Run with pytest."""

import json

import numpy as np
import pytest

from experiments.multihiertt.agent_pilot import prepare as pilot_prepare
from experiments.multihiertt.agent_pilot.reorder import audit
from experiments.multihiertt.agent_pilot.reorder import prepare
from experiments.multihiertt.agent_pilot.reorder import score_reorder
from experiments.multihiertt.agent_pilot.reorder import tool

_PASSAGES = {"ABC": "a" * 15_000, "DEF": "d" * 15_000, "GHI": "short"}


def _make_state(tmp_path):
    (tmp_path / "reader").mkdir()
    for handle, previous in (("Q021", None), ("Q022", "Q021")):
        shown = {"question": "?", "previous": previous, "passages": _PASSAGES}
        path = tmp_path / "reader" / f"{handle}.json"
        path.write_text(json.dumps(shown), "utf-8")


def _answer(*codes: str) -> str:
    return json.dumps(
        {"ranking": codes, "first_reason": "x", "outside_knowledge": "none"}
    )


def test_names_skip_the_pilot_questions():
    names = prepare.name_questions(146)
    assert list(names)[0] == "Q021" and list(names)[-1] == "Q146"
    assert not set(names.values()) & set(pilot_prepare.draw_positions(146))
    assert list(names.values()) == sorted(names.values())


def test_codes_cover_all_candidates_in_a_new_order():
    candidates = list(range(20))
    codes = prepare.make_codes("Q021", candidates)
    assert sorted(codes.values()) == candidates
    assert list(codes.values()) != candidates
    assert codes == prepare.make_codes("Q021", candidates)


def test_pages_hold_whole_passages():
    pages = tool.make_pages(_PASSAGES)
    assert len(pages) == 2
    assert _PASSAGES["DEF"] in pages[1] and "GHI" in pages[1]


def test_tool_needs_all_pages_then_accepts_one_answer(tmp_path):
    _make_state(tmp_path)
    good = _answer("GHI", "ABC", "DEF")
    with pytest.raises(tool.RefusedError):
        tool.run(tmp_path, "show", "Q022", "1")
    tool.run(tmp_path, "show", "Q021", "1")
    with pytest.raises(tool.RefusedError):
        tool.run(tmp_path, "submit", "Q021", good)
    tool.run(tmp_path, "show", "Q021", "2")
    for bad in ("{", _answer("GHI", "ABC"), _answer("GHI", "ABC", "ABC")):
        with pytest.raises(tool.RefusedError):
            tool.run(tmp_path, "submit", "Q021", bad)
    tool.run(tmp_path, "submit", "Q021", good)
    with pytest.raises(tool.RefusedError):
        tool.run(tmp_path, "submit", "Q021", good)
    assert "PASSAGE ABC" in tool.run(tmp_path, "show", "Q022", "1")


def test_audit_notices_cut_pages(tmp_path):
    _make_state(tmp_path)
    page = tool.run(tmp_path, "show", "Q021", "1")
    assert audit.find_whole_pages(page) == {("Q021", 1, 2)}
    assert not audit.find_whole_pages(page[:-10])


def test_perfect_order_moves_only_candidates():
    scores = np.array([5.0, 4.0, 3.0, 2.0])
    best = score_reorder.put_correct_first(scores, [0, 1, 2], {2, 3})
    assert np.argsort(-best).tolist() == [2, 0, 1, 3]


def test_declared_knowledge():
    assert not score_reorder.declares_knowledge({"outside_knowledge": "None."})
    assert score_reorder.declares_knowledge({"outside_knowledge": "a name"})
