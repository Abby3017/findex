"""Scores the reordering. Run it only after all answers are committed.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.reorder.score_reorder \
        --state_dir=/path/to/scratch/state
"""

import argparse
import json
import pathlib

import numpy as np

from experiments.multihiertt.agent_pilot import score_pilot
from experiments.multihiertt.table_search import evaluation

_ANSWERS = pathlib.Path(__file__).parent / "answers.jsonl"


def declares_knowledge(answer: dict) -> bool:
    """Returns whether the reader wrote anything other than "none"."""
    return answer["outside_knowledge"].strip().strip(".").lower() != "none"


def put_correct_first(
    scores: np.ndarray, candidates: list[int], correct: set[int]
) -> np.ndarray:
    """Returns the best ranking that these candidates allow."""
    return score_pilot.put_first(
        scores, sorted(candidates, key=lambda c: c not in correct)
    )


def main() -> None:
    """Prints the scores, first in total and then for every question."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state_dir", type=pathlib.Path, required=True)
    state_dir = parser.parse_args().state_dir
    lines = _ANSWERS.read_text("utf-8").splitlines()
    answers = [json.loads(line) for line in lines]
    rows = [answer["position"] for answer in answers]
    listed = [answer["passages"] for answer in answers]
    data = score_pilot.select(evaluation.load_dev_set("multiheirtt"), rows)
    frozen = np.load(state_dir / "private" / "frozen_scores.npy")[rows]
    correct = score_pilot.correct_passages(data)
    put_first = score_pilot.put_first
    setups = {
        "A. Frozen search": frozen,
        "D. Reordered": np.array(
            [put_first(s, p) for s, p in zip(frozen, listed)]
        ),
        "Only the first passage moved up": np.array(
            [put_first(s, p[:1]) for s, p in zip(frozen, listed)]
        ),
        "Perfect order of the 20": np.array(
            [
                put_correct_first(s, p, c)
                for s, p, c in zip(frozen, listed, correct)
            ]
        ),
    }
    score_pilot.print_table(data, setups)
    kept = [i for i, a in enumerate(answers) if not declares_knowledge(a)]
    print("\nWithout questions with declared outside knowledge:")
    score_pilot.print_table(
        score_pilot.select(data, kept),
        {name: scores[kept] for name, scores in setups.items()},
    )
    ndcg = [
        evaluation.evaluate(data, scores).ndcg_by_question
        for scores in setups.values()
    ]
    found = [score_pilot.count_found(s, correct) for s in setups.values()]
    print(
        "\n| | correct | among the 20 | nDCG A | D | first only | perfect "
        "| found A | D | outside knowledge | seconds |\n|---|"
        + "---:|" * 8
        + "---|---:|"
    )
    for i, answer in enumerate(answers):
        scores = " | ".join(f"{values[i]:.3f}" for values in ndcg)
        print(
            f"| {answer['handle']} | {len(correct[i])} "
            f"| {len(correct[i] & set(listed[i]))} | {scores} "
            f"| {found[0][i]} | {found[1][i]} "
            f"| {'yes' if declares_knowledge(answer) else ''} "
            f"| {answer['seconds']} |"
        )


if __name__ == "__main__":
    main()
