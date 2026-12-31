"""Scores the full run. Run it only after all answers are committed.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.full_run.score_full \
        --state_dir=/path/to/scratch/state

Main comparison, fixed before scoring: agent against the frozen search,
nDCG@10, on the 126 new questions, paired bootstrap 95% range.
"""

import argparse
import json
import pathlib

import numpy as np

from experiments.multihiertt.agent_pilot import explain
from experiments.multihiertt.agent_pilot import prepare
from experiments.multihiertt.agent_pilot import score_pilot
from experiments.multihiertt.table_search import evaluation

_FOLDER = pathlib.Path(__file__).parent


def read_answers(path: pathlib.Path) -> list[dict]:
    """Reads one answer per line."""
    return [json.loads(x) for x in path.read_text("utf-8").splitlines()]


def declares_knowledge(answer: dict) -> bool:
    """Tells whether the agent declared that it used outside knowledge.

    An answer that starts with "none" declares nothing. This rule gives the
    six questions that the note of the pilot names.
    """
    declared = str(answer.get("outside_knowledge") or "none")
    return not declared.strip().lower().startswith("none")


def print_questions(
    data: evaluation.EvaluationSet,
    frozen: np.ndarray,
    answers: list[dict],
    positions: dict[str, int],
) -> None:
    """Prints one line per question, for pairing with other runs."""
    rows = [positions[a["handle"]] for a in answers]
    part = score_pilot.select(data, rows)
    correct = score_pilot.correct_passages(part)
    lists = [[p["passage"] for p in a["passages"]] for a in answers]
    columns = []
    for size in (0, 1, None):
        scores = np.array(
            [
                score_pilot.put_first(frozen[row], chosen[:size])
                for row, chosen in zip(rows, lists)
            ]
        )
        columns.append(evaluation.evaluate(part, scores).ndcg_by_question)
        columns.append(score_pilot.count_found(scores, correct))
    print(
        "\n| | correct | nDCG search | first only | agent | found search "
        "| agent | listed | of these correct | shown | outside knowledge "
        "| searches | reads | seconds |\n|---|" + "---:|" * 13
    )
    for i, answer in enumerate(answers):
        ndcg = " | ".join(f"{columns[c][i]:.3f}" for c in (0, 2, 4))
        listed, shown = set(lists[i]), set(answer["shown"])
        print(
            f"| {answer['handle']} | {len(correct[i])} | {ndcg} "
            f"| {columns[1][i]} | {columns[5][i]} | {len(listed)} "
            f"| {len(listed & correct[i])} | {len(shown & correct[i])} "
            f"| {'yes' if declares_knowledge(answer) else ''} "
            f"| {answer['searches']} | {answer['reads']} "
            f"| {answer['seconds']} |"
        )


def main() -> None:
    """Prints the main comparison first, then the others."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state_dir", type=pathlib.Path, required=True)
    state_dir = parser.parse_args().state_dir
    data = evaluation.load_dev_set("multiheirtt")
    frozen = np.load(state_dir / "frozen_scores.npy")
    new = read_answers(_FOLDER / "answers.jsonl")
    pilot = read_answers(_FOLDER.parent / "answers.jsonl")
    count = len(data.questions)
    positions = prepare.name_questions("rest", count)
    positions |= prepare.name_questions("pilot", count)
    for name, answers in (("New questions", new), ("With pilot", pilot + new)):
        declared = {a["handle"] for a in answers if declares_knowledge(a)}
        for left_out in (set(), declared):
            print(f"\n## {name}")
            explain.print_parts_of_gain(
                data, frozen, answers, positions, left_out
            )
    print()
    explain.print_roles(positions, new, score_pilot.correct_passages(data))
    print_questions(data, frozen, new, positions)


if __name__ == "__main__":
    main()
