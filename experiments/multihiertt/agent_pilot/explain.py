"""Explains the scores: where the gain of C comes from and why B fails.

Usage from the repository root, after `score_pilot`:
    uv run python -m experiments.multihiertt.agent_pilot.explain \
        --state_dir=/path/to/scratch/state

These checks were chosen after the scores were known.
"""

import argparse
import collections
import json
import pathlib

import numpy as np

from experiments.multihiertt.agent_pilot import prepare
from experiments.multihiertt.agent_pilot import score_pilot
from experiments.multihiertt.agent_pilot import session
from experiments.multihiertt.table_search import evaluation

_FOLDER = pathlib.Path(__file__).parent
_TOP = 10


def _read(name: str) -> list[dict]:
    lines = (_FOLDER / name).read_text("utf-8").splitlines()
    return [json.loads(line) for line in lines]


def print_parts_of_gain(
    data: evaluation.EvaluationSet,
    frozen: np.ndarray,
    answers: list[dict],
    positions: dict[str, int],
    left_out: set[str],
) -> None:
    """Scores shorter versions of the agent's list."""
    kept = [a for a in answers if a["handle"] not in left_out]
    rows = [positions[a["handle"]] for a in kept]
    lists = [[p["passage"] for p in a["passages"]] for a in kept]

    def rank(size: int) -> np.ndarray:
        pairs = zip(rows, lists)
        return np.array(
            [score_pilot.put_first(frozen[r], c[:size]) for r, c in pairs]
        )

    print(f"\nLeft out: {sorted(left_out) or 'nothing'}")
    score_pilot.print_table(
        score_pilot.select(data, rows),
        {
            "A. Frozen search": frozen[rows],
            "C, only its first passage": rank(1),
            "C, whole list": rank(_TOP),
        },
    )


def print_reach_of_rule(
    pilot: prepare.PilotData, frozen: np.ndarray, correct: list[set[int]]
) -> None:
    """Counts correct relatives when the rule starts at a given passage."""
    for name in ("first result", "best correct passage"):
        found, others, near = 0, 0, 0
        for row, right in zip(frozen, correct):
            order = np.argsort(-row, kind="stable")
            start = int(order[0])
            if name != "first result":
                start = next(int(i) for i in order if i in right)
            related = np.argsort(-pilot.index.relate(start), kind="stable")
            found += len(set(related[:_TOP].tolist()) & right - {start})
            near += len(set(related[:100].tolist()) & right - {start})
            others += len(right - {start})
        print(
            f"Rule from the {name}: {found} of {others} other correct "
            f"passages in its top 10, {near} in its top 100"
        )


def print_sources(
    pilot: prepare.PilotData,
    answers: list[dict],
    correct: list[set[int]],
    state_dir: pathlib.Path,
) -> None:
    """Tells which request first showed each correct passage."""
    requests = _read("log.jsonl")
    for answer in answers:
        handle = answer["handle"]
        codes = session.Session.open(handle, state_dir).codes
        wanted = correct[pilot.positions[handle]]
        starts = pilot.starts[handle]
        found = {p: "start" for p in starts if p in wanted}
        for entry in requests:
            if entry["handle"] != handle:
                continue
            shown: list[int] = []
            if entry["action"] == "search":
                shown = pilot.search.search(entry["argument"], _TOP)
            elif entry["action"] == "related":
                strength = pilot.index.relate(codes[entry["argument"]])
                shown = np.argsort(-strength, kind="stable")[:_TOP]
            for passage in shown:
                if int(passage) in wanted:
                    found.setdefault(int(passage), entry["action"])
        listed = {p["passage"] for p in answer["passages"]}
        parts = [
            f"{how}{'' if p in listed else ' (not listed)'}"
            for p, how in found.items()
        ]
        print(f"{handle}: {', '.join(parts) or 'none'}")


def print_roles(
    positions: dict[str, int], answers: list[dict], correct: list[set[int]]
) -> None:
    """Counts how many listed passages are marked as correct, by role."""
    listed, right = collections.Counter(), collections.Counter()
    for answer in answers:
        wanted = correct[positions[answer["handle"]]]
        for rank, entry in enumerate(answer["passages"]):
            role = "first passage" if rank == 0 else entry["role"]
            listed[role] += 1
            right[role] += entry["passage"] in wanted
    for role, count in listed.items():
        print(f"{role}: {right[role]} of {count} marked as correct")


def main() -> None:
    """Prints all checks."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state_dir", type=pathlib.Path, required=True)
    state_dir = parser.parse_args().state_dir
    data = evaluation.load_dev_set("multiheirtt")
    pilot = prepare.load(state_dir)
    frozen = np.load(state_dir / "frozen_scores.npy")
    answers = _read("answers.jsonl")
    correct = score_pilot.correct_passages(data)
    # In Q12 outside knowledge supported the choice of passage. In the
    # others it was declared, mostly for the name of the company.
    declared = {"Q07", "Q09", "Q11", "Q12", "Q15", "Q17"}
    for left_out in (set(), {"Q12"}, declared):
        print_parts_of_gain(data, frozen, answers, pilot.positions, left_out)
    print()
    print_reach_of_rule(pilot, frozen, correct)
    print()
    print_sources(pilot, answers, correct, state_dir)
    print()
    print_roles(pilot.positions, answers, correct)


if __name__ == "__main__":
    main()
