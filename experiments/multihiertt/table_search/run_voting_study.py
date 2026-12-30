"""Tests row groups, columns and voting for the embeddings of the full search.

Earlier studies added only rows and text windows to the full search. Here every
mix of table pieces is scored alone and added to the frozen search at half
weight. A passage counts by its best piece, or by the votes of the 100 best
pieces of the question. No weight is tuned.

The rule for the choice was fixed before scoring: the setup with the highest
mean nDCG@10 on ConvFinQA and MultiHiertt when added to the frozen search. On a
tie the setup with fewer pieces wins. FinQA and TAT-QA are only scored for the
chosen setup and for rows and text with the same model and the best piece.

Usage from the repository root:
    uv run python -m experiments.multihiertt.table_search.run_voting_study \
        --cache_dir=/path/to/scratch --dataset=convfinqa
"""

import argparse
import dataclasses
import pathlib

import numpy as np

from experiments.multihiertt.table_search import embeddings
from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import experiment_plan
from experiments.multihiertt.table_search import pieces
from experiments.multihiertt.table_search import pipeline
from experiments.multihiertt.table_search import ranking
from experiments.multihiertt.table_search import table_parser
from experiments.multihiertt.table_search import text_cleanup

_Kind = pieces.PieceKind
_DEV_DATASETS = ("convfinqa", "multiheirtt")
_CHECK_DATASETS = ("finqa", "tatqa")
_EMBEDDING_WEIGHT = 0.5
_MODELS = (embeddings.BGE_SMALL, embeddings.BGE_SMALL_TATQA)
_ROWS = (_Kind.PARAGRAPH, _Kind.ROW)
_MIXES = {
    "rows": _ROWS,
    "rows + row groups": (*_ROWS, _Kind.ROW_GROUP),
    "rows + columns": (*_ROWS, _Kind.COLUMN),
    "rows + row groups + columns": (*_ROWS, _Kind.ROW_GROUP, _Kind.COLUMN),
}


@dataclasses.dataclass(frozen=True)
class Setup:
    """One way to score passages by embeddings.

    Attributes:
        model: The embedding model.
        mix: A key of `_MIXES`, the pieces next to the text windows.
        is_voting: Whether pieces vote, instead of only the best one counting.
    """

    model: embeddings.EmbeddingModel
    mix: str
    is_voting: bool


_ALL_SETUPS = tuple(
    Setup(model, mix, is_voting)
    for model in _MODELS
    for mix in _MIXES
    for is_voting in (False, True)
)
# Filled in after the development runs and before FinQA and TAT-QA are scored.
CHOSEN: Setup | None = None


class PieceScorer:
    """Scores the passages of one dataset, embedding each kind once."""

    def __init__(
        self, data: evaluation.EvaluationSet, cache_dir: pathlib.Path
    ) -> None:
        """Cuts the passages of `data` into every kind of piece.

        Args:
            data: The questions and passages.
            cache_dir: Folder for embedding vectors.
        """
        damaged = text_cleanup.has_lost_punctuation(data.texts)
        passages = [
            table_parser.parse_passage(text, clean=True, damaged=damaged)
            for text in data.texts
        ]
        questions = [text_cleanup.clean_text(text) for text in data.questions]
        if damaged:
            questions = [
                text_cleanup.repair_punctuation(text) for text in questions
            ]
        self._questions = questions
        self._cache_dir = cache_dir
        self._passage_count = len(passages)
        # One kind at a time gives the same cached vectors as other studies.
        self._pieces = {
            kind: pieces.build_pieces(passages, frozenset({kind}))
            for kind in _MIXES["rows + row groups + columns"]
        }
        self._similarities: dict[
            tuple[embeddings.EmbeddingModel, _Kind], np.ndarray
        ] = {}

    def _similarity(
        self, model: embeddings.EmbeddingModel, kind: _Kind
    ) -> np.ndarray:
        """Returns the similarity of every question and piece of a kind."""
        if (model, kind) not in self._similarities:
            self._similarities[model, kind] = embeddings.score_texts(
                self._questions,
                [piece.text for piece in self._pieces[kind]],
                self._cache_dir,
                model,
            )
        return self._similarities[model, kind]

    def score(self, setup: Setup) -> np.ndarray:
        """Returns scores of shape (questions, passages) for a setup."""
        kinds = _MIXES[setup.mix]
        items = [piece for kind in kinds for piece in self._pieces[kind]]
        scores = np.concatenate(
            [self._similarity(setup.model, kind) for kind in kinds], axis=1
        )
        owners = np.array([piece.passage_index for piece in items])
        if setup.is_voting:
            return ranking.vote_per_passage(
                scores, owners, self._passage_count
            )
        return ranking.best_per_passage(
            np.maximum(scores, 0), owners, self._passage_count
        )

    def pieces_per_passage(self, mix: str) -> float:
        """Returns how many pieces a passage has on average in a mix."""
        total = sum(len(self._pieces[kind]) for kind in _MIXES[mix])
        return total / self._passage_count


def _describe(result: evaluation.Result, base: evaluation.Result) -> str:
    """Writes a score, its difference to `base` and its recall as cells."""
    low, high = evaluation.difference_range(result, base)
    return (
        f"{result.ndcg:.4f} | {result.ndcg - base.ndcg:+.4f} "
        f"[{low:+.3f}, {high:+.3f}] | {result.recall:.3f}"
    )


def main() -> None:
    """Prints one result table for a dataset.

    Raises:
        ValueError: If FinQA or TAT-QA is asked for before a setup is chosen.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data_dir",
        type=pathlib.Path,
        help="Folder with the FinQA and TAT-QA files.",
    )
    parser.add_argument("--cache_dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--dataset", choices=_DEV_DATASETS + _CHECK_DATASETS, required=True
    )
    args = parser.parse_args()
    if args.dataset in _DEV_DATASETS:
        data = evaluation.load_dev_set(args.dataset)
        setups = _ALL_SETUPS
    elif CHOSEN is None:
        raise ValueError("Choose a setup on the development halves first.")
    else:
        data = evaluation.load_check_set(args.dataset, args.data_dir)
        plain = Setup(CHOSEN.model, "rows", False)
        setups = tuple(dict.fromkeys([plain, CHOSEN]))
    search = pipeline.TableSearch(data, args.cache_dir)
    base_scores = search.search(experiment_plan.FINAL)
    base = evaluation.evaluate(data, base_scores)
    scorer = PieceScorer(data, args.cache_dir)
    print(
        f"\n### {args.dataset}: {len(data.questions)} questions\n\n"
        f"Frozen search: nDCG@10 {base.ndcg:.4f}, recall@100 "
        f"{base.recall:.3f}. Differences are against it.\n\n"
        "| Model | Pieces with text windows | Passage score "
        "| Pieces per passage | Alone | difference [95%] | recall@100 "
        "| Added | difference [95%] | recall@100 |\n"
        "|---|---|---|---:|---:|---|---:|---:|---|---:|",
        flush=True,
    )
    for setup in setups:
        scores = scorer.score(setup)
        alone = evaluation.evaluate(data, scores)
        added = evaluation.evaluate(
            data,
            base_scores + _EMBEDDING_WEIGHT * pipeline.scale_top(scores),
        )
        model_name = setup.model.name.split("/")[-1]
        pooling = "voting" if setup.is_voting else "best piece"
        print(
            f"| {model_name} | {setup.mix} | {pooling} "
            f"| {scorer.pieces_per_passage(setup.mix):.1f} "
            f"| {_describe(alone, base)} | {_describe(added, base)} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
