"""Scores the frozen setups once on TAT-QA and FinQA, which were never used.

Usage from the repository root:
    uv run python -m experiments.multihiertt.table_search.run_final_check \
        --data_dir=/path/to/Dataset --cache_dir=/path/to/scratch \
        --dataset=tatqa

`data_dir` holds the FinanceRAG challenge files, which are not part of this
repository. Nothing may be tuned on the outcome.
"""

import argparse
import pathlib
import re

import numpy as np
import rank_bm25

from experiments.multihiertt.table_search import bm25
from experiments.multihiertt.table_search import evaluation
from experiments.multihiertt.table_search import experiment_plan
from experiments.multihiertt.table_search import pipeline


def score_with_library(questions: list[str], texts: list[str]) -> np.ndarray:
    """Scores whole passages with rank_bm25, the project's BM25 library."""

    def split(text: str) -> list[str]:
        return re.findall(r"[a-z0-9]+", text.lower())

    index = rank_bm25.BM25Okapi([split(text) for text in texts])
    return np.array([index.get_scores(split(q)) for q in questions])


def main() -> None:
    """Prints one result table for a dataset."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data_dir", type=pathlib.Path, required=True)
    parser.add_argument("--cache_dir", type=pathlib.Path, required=True)
    parser.add_argument(
        "--dataset", choices=("tatqa", "finqa"), required=True
    )
    args = parser.parse_args()
    data = evaluation.load_check_set(args.dataset, args.data_dir)
    search = pipeline.TableSearch(data, args.cache_dir)
    setups = {
        "BM25, rank_bm25, whole passages": score_with_library(
            data.questions, data.texts
        ),
        "BM25, standard weights and word pairs, whole passages": (
            bm25.score_texts(data.questions, data.texts)
        ),
        "starting setup": search.search(experiment_plan.START),
        "frozen combination": search.search(experiment_plan.FINAL),
    }
    base = None
    print(f"\n### {args.dataset}: {len(data.questions)} questions\n")
    print(
        "| Setup | nDCG@10 | difference [95%] | recall@100 | correct first "
        "| any correct in top 10 |\n|---|---:|---|---:|---:|---:|"
    )
    for name, scores in setups.items():
        result = evaluation.evaluate(data, scores)
        base = base or result
        low, high = evaluation.difference_range(result, base)
        gain = result.ndcg - base.ndcg
        print(
            f"| {name} | {result.ndcg:.3f} "
            f"| {gain:+.3f} [{low:+.3f}, {high:+.3f}] | {result.recall:.3f} "
            f"| {result.first_correct:.2f} | {result.any_in_ten:.2f} |",
            flush=True,
        )


if __name__ == "__main__":
    main()
