"""Tests for the full run. Run with pytest."""

import json
import sys

from experiments.multihiertt.agent_pilot import audit
from experiments.multihiertt.agent_pilot import prepare
from experiments.multihiertt.agent_pilot.full_run import score_full


def test_the_two_parts_hold_every_question_once():
    pilot = prepare.name_questions("pilot", 146)
    rest = prepare.name_questions("rest", 146)
    assert list(pilot.values()) == prepare.draw_positions(146)
    assert (min(rest), max(rest), len(rest)) == ("Q021", "Q146", 126)
    assert list(rest.values()) == sorted(rest.values())
    assert sorted([*pilot.values(), *rest.values()]) == list(range(146))


def test_audit_sees_handles_with_two_and_three_digits(
    tmp_path, monkeypatch, capsys
):
    command = "/x/ask start Q021; /x/ask start Q07"
    block = {"type": "tool_use", "name": "Bash", "input": {"command": command}}
    message = {"role": "assistant", "id": "1", "content": [block]}
    path = tmp_path / "transcript.jsonl"
    path.write_text(json.dumps({"message": message}), "utf-8")
    monkeypatch.setattr(sys, "argv", ["audit", "--tool=/x/ask", str(path)])
    audit.main()
    assert "['Q021', 'Q07']" in capsys.readouterr().out


def test_declared_knowledge_matches_the_pilot_note():
    folder = score_full._FOLDER.parent
    answers = score_full.read_answers(folder / "answers.jsonl")
    declared = {
        a["handle"] for a in answers if score_full.declares_knowledge(a)
    }
    assert declared == {"Q07", "Q09", "Q11", "Q12", "Q15", "Q17"}
