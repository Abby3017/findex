"""Compares ways to embed tables, with embeddings as the only signal.

The full setup also matches words, which can hide what embeddings gain from a
better table format. Only development questions are used, and the frozen setup
does not depend on the outcome.

Usage from the repository root:
    uv run python -m experiments.multihiertt.table_search.run_embedding_study \
        --cache_dir=/path/to/scratch --dataset=convfinqa
"""

import argparse
import pathlib

import numpy as np

from experiments.multihiertt.table_search import embeddings
from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import pieces
from experiments.multihiertt.table_search import pipeline
from experiments.multihiertt.table_search import ranking

_Kind = pieces.PieceKind
_Style = pieces.ContextStyle
_WINDOW_WORDS = 128
_WINDOW_OVERLAP = 64
_SETUPS = (
    ("rows as key-value", {_Kind.ROW}, _Style.NONE),
    ("rows with caption", {_Kind.ROW}, _Style.CAPTION),
    (
        "rows with caption, section, unit and years",
        {_Kind.ROW},
        _Style.FULL,
    ),
    ("row groups", {_Kind.ROW_GROUP}, _Style.NONE),
    ("columns", {_Kind.COLUMN}, _Style.NONE),
    ("table summaries", {_Kind.SUMMARY}, _Style.NONE),
    (
        "rows, row groups and columns",
        {_Kind.ROW, _Kind.ROW_GROUP, _Kind.COLUMN},
        _Style.NONE,
    ),
)


def _score_raw_windows(
    data: evaluation.EvaluationSet, cache_dir: pathlib.Path
) -> np.ndarray:
    """Embeds passages as they are, tables in their original markup."""
    windows, owners = [], []
    for index, text in enumerate(data.texts):
        parts = pieces.split_words(text, _WINDOW_WORDS, _WINDOW_OVERLAP)
        windows += parts
        owners += [index] * len(parts)
    scores = embeddings.score_texts(data.questions, windows, cache_dir)
    return ranking.best_per_passage(
        scores, np.array(owners), len(data.texts)
    )


def main() -> None:
    """Prints one table of embedding-only results."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--dataset", choices=("multiheirtt", "convfinqa"), required=True
    )
    args = parser.parse_args()
    data = evaluation.load_dev_set(args.dataset)
    search = pipeline.TableSearch(data, args.cache_dir)
    raw = evaluation.evaluate(data, _score_raw_windows(data, args.cache_dir))
    print(
        f"\n### {args.dataset}, embeddings only\n\n"
        "| Table format (text windows are always included) | nDCG@10 "
        "| difference [95%] | recall@100 |\n|---|---:|---|---:|\n"
        f"| raw markup, 128-word windows | {raw.ndcg:.3f} | "
        f"| {raw.recall:.3f} |",
        flush=True,
    )
    for name, kinds, style in _SETUPS:
        scores = search.search_by_embedding(
            True, frozenset(kinds | {_Kind.PARAGRAPH}), style
        )
        result = evaluation.evaluate(data, scores)
        low, high = evaluation.difference_range(result, raw)
        print(
            f"| {name} | {result.ndcg:.3f} | {result.ndcg - raw.ndcg:+.3f} "
            f"[{low:+.3f}, {high:+.3f}] | {result.recall:.3f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
