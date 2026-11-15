"""Baseline end-to-end: build dense index, retrieve, (optionally) rerank, evaluate nDCG@10.

Flow:
    1. load documents           (src.data_reader)
    2. build dense index        (src.retrieval.indexing.DenseIndexer)
    3. retrieve top-k per query
    4. rerank candidates        (src.retrieval.reranking, optional)
    5. evaluate nDCG@10         (src.evaluate)

Usage:
    uv run python -m src.run_baseline --dataset finqabench
    uv run python -m src.run_baseline --dataset finder --cleaner collapse_whitespace
    uv run python -m src.run_baseline --dataset finqabench --persist-dir indexes/finqabench
    uv run python -m src.run_baseline --dataset finqabench --reranker cross_encoder --rerank-top-k 100
"""

from __future__ import annotations

import argparse
from pathlib import Path

from src.data_reader import load_dataset
from src.evaluate import evaluate
from src.retrieval.cleaning import get_cleaner
from src.retrieval.indexing import DenseIndexer
from src.retrieval.reranking import get_reranker


def main() -> None:
    parser = argparse.ArgumentParser(description="Baseline dense retrieval + eval.")
    parser.add_argument("--dataset", default="finqabench", help="one of the 7 datasets")
    parser.add_argument("--cleaner", default="trim", help="cleaner strategy")
    parser.add_argument("--model", default="BAAI/bge-base-en-v1.5", help="HF embedding model")
    parser.add_argument("--persist-dir", default=None, help="dir to persist the index")
    parser.add_argument("--top-k", type=int, default=100, help="first-stage candidates per query")
    parser.add_argument("--eval-k", type=int, default=10, help="nDCG / recall cutoff")
    parser.add_argument(
        "--reranker",
        default="none",
        help="reranker strategy (none | cross_encoder). Reranks the top --rerank-top-k candidates.",
    )
    parser.add_argument(
        "--rerank-model",
        default="BAAI/bge-reranker-base",
        help="HF cross-encoder model for reranking",
    )
    parser.add_argument(
        "--rerank-top-k",
        type=int,
        default=100,
        help="number of first-stage candidates to feed the reranker",
    )
    args = parser.parse_args()

    ds = load_dataset(args.dataset)

    cleaner = get_cleaner(args.cleaner)
    indexer = DenseIndexer(model_name=args.model, cleaner=cleaner)
    persist = Path(args.persist_dir) if args.persist_dir else None
    if persist is not None and (persist / "default__vector_store.json").exists():
        indexer.load(persist)  # reuse the persisted index, no re-embedding
    else:
        indexer.build(ds.corpus, persist_dir=args.persist_dir)

    # id -> cleaned text, so the reranker scores passages identical to what
    # was indexed (consistent with first-stage retrieval).
    corpus_text_by_id = {doc.id_: cleaner.clean(doc.text) for doc in ds.corpus}

    reranker = get_reranker(args.reranker, model_name=args.rerank_model) if args.reranker != "none" else get_reranker("none")

    retrieved: dict[str, list[str]] = {}
    for query in ds.queries:
        hits = indexer.retrieve(query.text, top_k=args.top_k)
        if args.reranker != "none":
            candidates = [(cid, corpus_text_by_id[cid]) for cid, _ in hits[: args.rerank_top_k]]
            reranked = reranker.rerank(query.text, candidates, top_k=args.eval_k)
            retrieved[query.id_] = [cid for cid, _ in reranked]
        else:
            retrieved[query.id_] = [cid for cid, _ in hits[: args.eval_k]]

    scores = evaluate(ds.qrels, retrieved, k=args.eval_k)
    scores.update({
        "dataset": args.dataset,
        "cleaner": args.cleaner,
        "model": args.model,
        "reranker": args.reranker,
        "rerank_model": args.rerank_model if args.reranker != "none" else None,
    })
    print(scores)


if __name__ == "__main__":
    main()
