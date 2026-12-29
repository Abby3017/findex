"""Combines all table ideas at once and asks if their signals differ.

An ensemble helps when its members find different correct passages. This study
scores the full combinations and counts the questions that each signal could
rescue. Only development questions are used.

Usage from the repository root:
    uv run python -m experiments.multihiertt.table_search.run_ensemble_study \
        --cache_dir=/path/to/scratch --dataset=convfinqa
"""

import argparse
import pathlib

import numpy as np

from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import experiment_plan
from experiments.multihiertt.table_search import pieces
from experiments.multihiertt.table_search import pipeline
from experiments.multihiertt.table_search import ranking

_Kind = pieces.PieceKind
_Style = pieces.ContextStyle
_ALL_KINDS = frozenset(_Kind)
_SIGNALS = {
    "text windows": _Kind.PARAGRAPH,
    "rows": _Kind.ROW,
    "row groups": _Kind.ROW_GROUP,
    "columns": _Kind.COLUMN,
    "table summaries": _Kind.SUMMARY,
}
_RANK_CONSTANT = 60


def _fuse_ranks(score_list: list[np.ndarray]) -> np.ndarray:
    """Adds 1 / (60 + rank) over all signals (reciprocal rank fusion)."""
    fused = np.zeros_like(score_list[0])
    for scores in score_list:
        order = np.argsort(-scores, axis=1, kind="stable")
        ranks = np.argsort(order, axis=1, kind="stable")
        fused += 1 / (_RANK_CONSTANT + 1 + ranks)
    return fused


def _hits(data: evaluation.EvaluationSet, scores: np.ndarray) -> np.ndarray:
    """Tells for each question if a correct passage is in the top 10."""
    top = np.argsort(-scores, axis=1, kind="stable")[:, :10]
    return np.array(
        [
            any(data.passage_ids[p] in data.labels[question_id] for p in row)
            for question_id, row in zip(data.question_ids, top)
        ]
    )


def main() -> None:
    """Prints the combinations and the overlap of the signals."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache_dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--dataset", choices=("multiheirtt", "convfinqa"), required=True
    )
    args = parser.parse_args()
    data = evaluation.load_dev_set(args.dataset)
    search = pipeline.TableSearch(data, args.cache_dir)
    base_scores = search.search(experiment_plan.CLEANED)
    years = search.year_factors(True)
    single = {
        name: search.score_pieces(True, frozenset({kind}), _Style.NONE)
        for name, kind in _SIGNALS.items()
    }
    embedded = search.search_by_embedding(
        True, frozenset({_Kind.PARAGRAPH, _Kind.ROW})
    )
    one_pool = search.score_pieces(True, _ALL_KINDS, _Style.CAPTION, 0.25)
    row_pool = search.score_pieces(
        True, frozenset({_Kind.PARAGRAPH, _Kind.ROW}), _Style.NONE
    )
    without_pool = base_scores - row_pool * years
    everything = [*single.values(), embedded]
    setups = {
        "all pieces in one pool, captions, table and text bonus": (
            without_pool + one_pool * years
        ),
        "the same + embeddings": (
            without_pool + (one_pool + 0.5 * embedded) * years
        ),
        "every signal added, equal weight": (
            without_pool + sum(everything) * years
        ),
        "every signal added, shared weight of 1": (
            without_pool + sum(everything) / len(everything) * years
        ),
        "every signal by rank fusion": _fuse_ranks(
            [base_scores, *(s * years for s in everything)]
        ),
        "only the table signals, no labels or nearby words": (
            ranking.scale_by_best(sum(everything)) * years
        ),
    }
    base = evaluation.evaluate(data, base_scores)
    print(
        f"\n### {args.dataset}: all ideas together\n\n"
        "| Setup | nDCG@10 | difference [95%] | recall@100 |\n"
        "|---|---:|---|---:|\n"
        f"| current setup | {base.ndcg:.3f} | | {base.recall:.3f} |"
    )
    for name, scores in setups.items():
        result = evaluation.evaluate(data, scores)
        low, high = evaluation.difference_range(result, base)
        print(
            f"| {name} | {result.ndcg:.3f} | {result.ndcg - base.ndcg:+.3f} "
            f"[{low:+.3f}, {high:+.3f}] | {result.recall:.3f} |"
        )
    base_hits = _hits(data, base_scores)
    print(
        "\n| Signal alone | finds a correct passage in its top 10 "
        "| of these, missed by the current setup |\n|---|---:|---:|\n"
        f"| current setup | {base_hits.sum()} of {len(base_hits)} | |"
    )
    rescued = np.zeros(len(base_hits), dtype=bool)
    for name, scores in [*single.items(), ("embeddings", embedded)]:
        hits = _hits(data, scores * years)
        rescued |= hits & ~base_hits
        print(f"| {name} | {hits.sum()} | {(hits & ~base_hits).sum()} |")
    print(f"| any of them | | {rescued.sum()} |")


if __name__ == "__main__":
    main()
