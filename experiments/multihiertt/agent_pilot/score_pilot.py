"""Scores approaches A, B and C. Run it only after all answers are committed.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.score_pilot \
        --state_dir=/path/to/scratch/state \
        --answers=experiments/multihiertt/agent_pilot/answers.jsonl
"""

import argparse
import dataclasses
import json
import pathlib

import numpy as np

from experiments.multihiertt.agent_pilot import prepare
from experiments.multihiertt.agent_pilot import simple_rule
from experiments.multihiertt.table_search import evaluation

_TOP = 10


def put_first(scores: np.ndarray, chosen: list[int]) -> np.ndarray:
    """Puts `chosen` on top, in order, and keeps the order of the rest."""
    result = scores / max(scores.max(), 1e-9)
    for rank, passage in enumerate(chosen):
        result[passage] = 2 + len(chosen) - rank
    return result


def select(
    data: evaluation.EvaluationSet, rows: list[int]
) -> evaluation.EvaluationSet:
    """Returns the part of `data` with the questions in `rows`."""
    question_ids = [data.question_ids[row] for row in rows]
    return dataclasses.replace(
        data,
        questions=[data.questions[row] for row in rows],
        question_ids=question_ids,
        labels={i: data.labels[i] for i in question_ids},
    )


def correct_passages(data: evaluation.EvaluationSet) -> list[set[int]]:
    """Returns the places of the correct passages of every question."""
    places = {passage: i for i, passage in enumerate(data.passage_ids)}
    return [{places[p] for p in data.labels[q]} for q in data.question_ids]


def count_found(scores: np.ndarray, correct: list[set[int]]) -> np.ndarray:
    """Counts the correct passages in the top 10 of every question."""
    best = np.argsort(-scores, axis=1, kind="stable")[:, :_TOP]
    return np.array([len(set(b) & c) for b, c in zip(best, correct)])


def mean_range(values: np.ndarray) -> str:
    """Formats a mean with its 95% bootstrap range."""
    generator = np.random.default_rng(0)
    means = generator.choice(values, (2000, len(values))).mean(axis=1)
    low, high = np.percentile(means, [2.5, 97.5])
    return f"{values.mean():+.3f} [{low:+.3f}, {high:+.3f}]"


def print_table(
    data: evaluation.EvaluationSet, setups: dict[str, np.ndarray]
) -> None:
    """Prints the scores of several rankings against the first one."""
    correct = correct_passages(data)
    sizes = np.array([len(c) for c in correct])
    base = None
    print(
        f"\n{len(sizes)} questions, {sizes.sum()} correct passages\n\n"
        "| | nDCG@10 | against A [95%] | recall@10 | against A [95%] "
        "| correct in top 10 | correct first |\n"
        "|---|---:|---|---:|---|---:|---:|"
    )
    for name, scores in setups.items():
        result = evaluation.evaluate(data, scores)
        found = count_found(scores, correct)
        recall = found / sizes
        base = base or (result.ndcg_by_question, recall)
        print(
            f"| {name} | {result.ndcg:.3f} "
            f"| {mean_range(result.ndcg_by_question - base[0])} "
            f"| {recall.mean():.3f} | {mean_range(recall - base[1])} "
            f"| {found.sum()} | {result.first_correct:.2f} |"
        )


def main() -> None:
    """Prints the scores on the pilot questions and on all questions."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state_dir", type=pathlib.Path, required=True)
    parser.add_argument("--answers", type=pathlib.Path, required=True)
    args = parser.parse_args()
    data = evaluation.load_dev_set("multiheirtt")
    pilot = prepare.load(args.state_dir)
    frozen = np.load(args.state_dir / "frozen_scores.npy")
    moved = simple_rule.move_related_up(frozen, pilot.index)
    print_table(data, {"A. Frozen search": frozen, "B. Simple rule": moved})

    lines = args.answers.read_text("utf-8").splitlines()
    answers = {a["handle"]: a for a in map(json.loads, lines)}
    rows = [pilot.positions[handle] for handle in answers]
    agent = np.array(
        [
            put_first(frozen[row], [p["passage"] for p in a["passages"]])
            for row, a in zip(rows, answers.values())
        ]
    )
    part = select(data, rows)
    print_table(
        part,
        {
            "A. Frozen search": frozen[rows],
            "B. Simple rule": moved[rows],
            "C. Agent": agent,
        },
    )
    correct = correct_passages(part)
    columns = []
    for scores in (frozen[rows], moved[rows], agent):
        columns.append(evaluation.evaluate(part, scores).ndcg_by_question)
        columns.append(count_found(scores, correct))
    print(
        "\n| | correct | nDCG A | B | C | found A | B | C "
        "| listed by agent | of these correct | shown to agent |\n|---|"
        + "---:|" * 10
    )
    for i, (handle, answer) in enumerate(answers.items()):
        listed = {p["passage"] for p in answer["passages"]}
        shown = set(answer["shown"])
        ndcg = " | ".join(f"{columns[c][i]:.2f}" for c in (0, 2, 4))
        found = " | ".join(str(columns[c][i]) for c in (1, 3, 5))
        print(
            f"| {handle} | {len(correct[i])} | {ndcg} | {found} "
            f"| {len(listed)} | {len(listed & correct[i])} "
            f"| {len(shown & correct[i])} |"
        )


if __name__ == "__main__":
    main()
