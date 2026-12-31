"""Writes the questions and shuffled candidates for the readers. No labels.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.reorder.prepare \
        --state_dir=/path/to/scratch/state

`reader/` holds what the tool may show. The candidates with their rank and
place are written to `private/`, which the tool never opens.
"""

import argparse
import json
import pathlib
import random
import string

import numpy as np

from experiments.multihiertt.agent_pilot import prepare as pilot_prepare
from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import experiment_plan
from experiments.multihiertt.table_search import pipeline

CANDIDATES = 20
_SEED = "reorder"
_FIRST_NUMBER = 21
_GROUP_SIZE = 4
_CODE_LENGTH = 3


def name_questions(question_count: int) -> dict[str, int]:
    """Returns the place of every question that was not in the pilot."""
    used = set(pilot_prepare.draw_positions(question_count))
    rest = [p for p in range(question_count) if p not in used]
    return {
        f"Q{number:03d}": position
        for number, position in enumerate(rest, start=_FIRST_NUMBER)
    }


def make_codes(handle: str, candidates: list[int]) -> dict[str, int]:
    """Gives every candidate a random code, in a random order."""
    generator = random.Random(f"{_SEED} {handle}")
    codes: list[str] = []
    while len(codes) < len(candidates):
        letters = generator.choices(string.ascii_uppercase, k=_CODE_LENGTH)
        if "".join(letters) not in codes:
            codes.append("".join(letters))
    shuffled = generator.sample(candidates, len(candidates))
    return dict(zip(codes, shuffled))


def main() -> None:
    """Writes the reader files, the private files and the frozen scores."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state_dir", type=pathlib.Path, required=True)
    state_dir = parser.parse_args().state_dir
    for folder in ("reader", "private"):
        (state_dir / folder).mkdir(parents=True, exist_ok=True)
    data = evaluation.load_dev_set("multiheirtt")
    scores = pipeline.TableSearch(data, state_dir / "private").search(
        experiment_plan.FINAL
    )
    np.save(state_dir / "private" / "frozen_scores.npy", scores)
    private = {}
    positions = name_questions(len(data.questions))
    handles = list(positions)
    for number, (handle, position) in enumerate(positions.items()):
        best = np.argsort(-scores[position], kind="stable")[:CANDIDATES]
        codes = make_codes(handle, best.tolist())
        private[handle] = {"position": position, "codes": codes}
        shown = {
            "question": data.questions[position],
            # Questions of one reader are opened one after the other.
            "previous": handles[number - 1] if number % _GROUP_SIZE else None,
            "passages": {code: data.texts[i] for code, i in codes.items()},
        }
        path = state_dir / "reader" / f"{handle}.json"
        path.write_text(json.dumps(shown), "utf-8")
    path = state_dir / "private" / "candidates.json"
    path.write_text(json.dumps(private), "utf-8")
    print(f"{len(private)} questions")


if __name__ == "__main__":
    main()
