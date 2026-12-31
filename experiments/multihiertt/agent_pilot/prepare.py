"""Draws the questions and writes what the tool needs, without any label.

Usage from the repository root:
    uv run python -m experiments.multihiertt.agent_pilot.prepare \
        --state_dir=/path/to/scratch/state [--part=rest]

The part "pilot" holds the 20 drawn questions, "rest" all the others.
"""

import argparse
import dataclasses
import pathlib
import pickle
import random

import numpy as np

from experiments.multihiertt.agent_pilot import clues
from experiments.multihiertt.agent_pilot import text_search
from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import experiment_plan
from experiments.multihiertt.table_search import pipeline
from experiments.multihiertt.table_search import table_parser

_SEED = 20
_QUESTION_COUNT = 20
_START_PASSAGES = 5


@dataclasses.dataclass
class PilotData:
    """What the tool may see. It holds no ids and no labels.

    Attributes:
        questions: The question text of every handle, such as "Q01".
        positions: The place of each question in the development set.
        starts: The best passages of the frozen search for every handle.
        texts: The raw passages, in the order of a hash of their text.
        passages: The parsed passages.
        names: The rare names of every passage.
        index: The clues used by `related`.
        search: The free-text search.
    """

    questions: dict[str, str]
    positions: dict[str, int]
    starts: dict[str, list[int]]
    texts: list[str]
    passages: list[table_parser.ParsedPassage]
    names: list[set[str]]
    index: clues.ClueIndex
    search: text_search.TextSearch


def draw_positions(question_count: int) -> list[int]:
    """Draws the pilot questions with a fixed seed."""
    generator = random.Random(_SEED)
    return generator.sample(range(question_count), _QUESTION_COUNT)


def name_questions(part: str, question_count: int) -> dict[str, int]:
    """Returns the place of every question of a part by its handle.

    Args:
        part: "pilot" for Q01 to Q20 in the order drawn, or "rest" for all
            other questions in ascending order, starting at Q021.
        question_count: The number of development questions.
    """
    drawn = draw_positions(question_count)
    if part == "pilot":
        return {f"Q{n:02d}": p for n, p in enumerate(drawn, start=1)}
    others = sorted(set(range(question_count)) - set(drawn))
    return {
        f"Q{n:03d}": p
        for n, p in enumerate(others, start=_QUESTION_COUNT + 1)
    }


def load(state_dir: pathlib.Path) -> PilotData:
    """Reads the data written by `main`."""
    with (state_dir / "pilot_data.pkl").open("rb") as file:
        return pickle.load(file)


def main() -> None:
    """Writes the pilot data and the scores of the frozen search."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--state_dir", type=pathlib.Path, required=True)
    parser.add_argument("--part", choices=("pilot", "rest"), default="pilot")
    args = parser.parse_args()
    state_dir = args.state_dir
    state_dir.mkdir(parents=True, exist_ok=True)
    data = evaluation.load_dev_set("multiheirtt")
    scores = pipeline.TableSearch(data, state_dir).search(
        experiment_plan.FINAL
    )
    np.save(state_dir / "frozen_scores.npy", scores)
    positions = name_questions(args.part, len(data.questions))
    passages = [
        table_parser.parse_passage(text, clean=True, damaged=False)
        for text in data.texts
    ]
    pilot = PilotData(
        questions={h: data.questions[p] for h, p in positions.items()},
        positions=positions,
        starts={
            handle: [
                int(i)
                for i in np.argsort(-scores[position], kind="stable")[
                    :_START_PASSAGES
                ]
            ]
            for handle, position in positions.items()
        },
        texts=data.texts,
        passages=passages,
        names=clues.find_names(data.texts),
        index=clues.build_index(data.texts),
        search=text_search.build(data.texts, passages),
    )
    # Written from the package module, so that the tool can read it back.
    with (state_dir / "pilot_data.pkl").open("wb") as file:
        pickle.dump(pilot, file, protocol=5)


if __name__ == "__main__":
    from experiments.multihiertt.agent_pilot import prepare

    prepare.main()
