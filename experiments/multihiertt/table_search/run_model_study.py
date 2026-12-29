"""Compares ready-made finance embedding models with plain bge-small.

All models read the same pieces: key-value table rows and text windows. Each is
scored alone, then added to the frozen search at half weight. Nothing is tuned
here, and TAT-QA is marked because one model was trained on its training part.

Usage from the repository root:
    uv run python -m experiments.multihiertt.table_search.run_model_study \
        --data_dir=/path/to/Dataset --cache_dir=/path/to/scratch \
        --dataset=finqa
"""

import argparse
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

_DEV_DATASETS = ("convfinqa", "multiheirtt")
_CHECK_DATASETS = ("finqa", "tatqa")
_KINDS = (pieces.PieceKind.PARAGRAPH, pieces.PieceKind.ROW)
_MODELS = (
    embeddings.BGE_SMALL,
    embeddings.BGE_SMALL_TATQA,
    embeddings.BGE_SMALL_10K,
)


def _build_pieces(data: evaluation.EvaluationSet) -> list[pieces.Piece]:
    damaged = text_cleanup.has_lost_punctuation(data.texts)
    passages = [
        table_parser.parse_passage(text, clean=True, damaged=damaged)
        for text in data.texts
    ]
    # One kind at a time gives the same cached vectors as the other studies.
    found = []
    for kind in _KINDS:
        found += pieces.build_pieces(passages, frozenset({kind}))
    return found


def _score_model(
    data: evaluation.EvaluationSet,
    items: list[pieces.Piece],
    cache_dir: pathlib.Path,
    model: embeddings.EmbeddingModel,
) -> np.ndarray:
    """Returns the best similarity of any piece, per question and passage."""
    questions = [text_cleanup.clean_text(text) for text in data.questions]
    if text_cleanup.has_lost_punctuation(data.texts):
        questions = [text_cleanup.repair_punctuation(q) for q in questions]
    parts = []
    for kind in _KINDS:
        texts = [item.text for item in items if item.kind is kind]
        parts.append(
            embeddings.score_texts(questions, texts, cache_dir, model)
        )
    scores = np.maximum(np.concatenate(parts, axis=1), 0)
    return ranking.pool_pieces(scores, items, len(data.texts))


def main() -> None:
    """Prints one result table for a dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=pathlib.Path, required=True)
    parser.add_argument("--cache_dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--dataset", choices=_DEV_DATASETS + _CHECK_DATASETS, required=True
    )
    args = parser.parse_args()
    if args.dataset in _DEV_DATASETS:
        data = evaluation.load_dev_set(args.dataset)
    else:
        data = evaluation.load_check_set(args.dataset, args.data_dir)
    search = pipeline.TableSearch(data, args.cache_dir)
    search_scores = search.search(experiment_plan.FINAL)
    search_result = evaluation.evaluate(data, search_scores)
    items = _build_pieces(data)
    print(
        f"\n### {args.dataset}: {len(data.questions)} questions, search only "
        f"{search_result.ndcg:.3f}\n\n| Model | alone | against bge-small "
        "[95%] | added to the search | against search [95%] |\n"
        "|---|---:|---|---:|---|",
        flush=True,
    )
    plain = None
    for model in _MODELS:
        scores = _score_model(data, items, args.cache_dir, model)
        alone = evaluation.evaluate(data, scores)
        plain = plain or alone
        added = evaluation.evaluate(
            data, search_scores + 0.5 * pipeline.scale_top(scores)
        )
        low, high = evaluation.difference_range(alone, plain)
        low_added, high_added = evaluation.difference_range(
            added, search_result
        )
        print(
            f"| {model.name} | {alone.ndcg:.3f} "
            f"| {alone.ndcg - plain.ndcg:+.3f} [{low:+.3f}, {high:+.3f}] "
            f"| {added.ndcg:.3f} | {added.ndcg - search_result.ndcg:+.3f} "
            f"[{low_added:+.3f}, {high_added:+.3f}] |",
            flush=True,
        )


if __name__ == "__main__":
    main()
