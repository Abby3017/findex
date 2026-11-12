"""Benchmark Passage Retrieval datasets with and without a reranker.

Runs the same end-to-end pipeline as `src.run_baseline` but as a sweep:

    for dataset in PASSAGE_DATASETS (finder, finqabench, financebench):
        build/load dense index (BGE-base) -> retrieve top-100 per query
        config "none":           top-10 of first-stage ranking
        config "cross_encoder":  bge-reranker-base reranks the top-100 -> top-10

Outputs (under --out-dir, default results/passage_retrieval):
    benchmark.json   aggregate metrics per (dataset, config)
    per_query.csv    one row per (dataset, config, query): nDCG@10, Recall@10,
                     hits@10, rank of first relevant chunk, first-stage
                     Recall@100 (reranker headroom), etc.

Usage:
    uv run python -m src.run_benchmark
    uv run python -m src.run_benchmark --datasets finder finqabench --eval-k 10
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data_reader import Dataset, load_dataset
from src.evaluate import ndcg_at_k, recall_at_k
from src.retrieval.cleaning import get_cleaner
from src.retrieval.indexing import BaseIndexer, DenseIndexer, KeywordIndexer
from src.retrieval.reranking import get_reranker

# The "Passage Retrieval" category from data.md: text-only 10-K retrieval.
PASSAGE_DATASETS = ["finder", "finqabench", "financebench"]

RECALL_POOL_K = 100  # first-stage candidates fed to the reranker


def run_config(
    ds: Dataset,
    indexer: BaseIndexer,
    corpus_text_by_id: dict[str, str],
    reranker_name: str,
    rerank_model: str,
    eval_k: int,
    rerank_max_length: int = 512,
) -> list[dict]:
    """Retrieve + (optionally) rerank for every query; return per-query rows."""
    reranker = (
        get_reranker(
            "cross_encoder",
            model_name=rerank_model,
            max_length=rerank_max_length,
        )
        if reranker_name != "none"
        else get_reranker("none")
    )
    relevant_by_query = (
        ds.qrels[ds.qrels["score"] == 1]
        .groupby("query_id")["corpus_id"]
        .apply(set)
        .to_dict()
    )

    rows: list[dict] = []
    for query in ds.queries:
        hits = indexer.retrieve(query.text, top_k=RECALL_POOL_K)
        pool = [cid for cid, _ in hits]  # first-stage candidate pool

        if reranker_name != "none":
            candidates = [(cid, corpus_text_by_id[cid]) for cid in pool]
            ranked = reranker.rerank(query.text, candidates, top_k=eval_k)
            retrieved = [cid for cid, _ in ranked]
        else:
            retrieved = pool[:eval_k]

        relevant = relevant_by_query.get(query.id_, set())
        if not relevant:
            continue  # no released labels for this query -> not locally evaluable

        first_relevant_rank = next(
            (r for r, cid in enumerate(retrieved, start=1) if cid in relevant), None
        )
        pool_hits = sum(1 for cid in pool if cid in relevant)
        rows.append(
            {
                "dataset": ds.name,
                "indexer": indexer.name,
                "config": reranker_name,
                "query_id": query.id_,
                "query_text": query.text,
                "n_relevant": len(relevant),
                "hits@{k}".format(k=eval_k): sum(
                    1 for cid in retrieved[:eval_k] if cid in relevant
                ),
                f"ndcg@{eval_k}": ndcg_at_k(retrieved, relevant, k=eval_k),
                f"recall@{eval_k}": recall_at_k(retrieved, relevant, k=eval_k),
                # Recall over the first-stage pool: upper bound a perfect
                # reranker could reach -> measures reranker headroom.
                f"pool_recall@{RECALL_POOL_K}": (
                    pool_hits / len(relevant) if relevant else 0.0
                ),
                f"mrr@{eval_k}": (
                    1.0 / first_relevant_rank if first_relevant_rank else 0.0
                ),
                "first_relevant_rank": first_relevant_rank,
                "retrieved@10": " ".join(retrieved[:eval_k]),
                "relevant_ids": " ".join(sorted(relevant)),
            }
        )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Passage Retrieval benchmark sweep.")
    parser.add_argument(
        "--datasets", nargs="+", default=PASSAGE_DATASETS, help="datasets to benchmark"
    )
    parser.add_argument("--cleaner", default="trim")
    parser.add_argument(
        "--indexer",
        default="dense",
        choices=["dense", "keyword"],
        help="first-stage retriever (dense embeddings | keyword BM25)",
    )
    parser.add_argument("--model", default="BAAI/bge-base-en-v1.5")
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    parser.add_argument(
        "--rerank-max-length",
        type=int,
        default=512,
        help="cross-encoder max sequence length (default 512 for bge-reranker-base)",
    )
    parser.add_argument("--eval-k", type=int, default=10)
    parser.add_argument(
        "--include-title",
        action="store_true",
        help="prepend metadata['title'] to reranker candidate text",
    )
    parser.add_argument("--out-dir", default="results/passage_retrieval")
    parser.add_argument("--persist-dir", default="indexes", help="reuse persisted indexes here")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_rows: list[dict] = []
    aggregate: dict[str, dict] = {}

    for name in args.datasets:
        ds = load_dataset(name)
        cleaner = get_cleaner(args.cleaner)

        # Reuse a persisted index when present (build once per dataset).
        index_dir = Path(args.persist_dir) / f"{name}_{args.indexer}"
        if args.indexer == "dense":
            indexer = DenseIndexer(model_name=args.model, cleaner=cleaner)
            index_marker = index_dir / "default__vector_store.json"
        else:
            indexer = KeywordIndexer(cleaner=cleaner)
            index_marker = index_dir / "keyword_index.json"
        if index_marker.exists():
            indexer.load(index_dir)
        else:
            indexer.build(ds.corpus, persist_dir=index_dir)

        # id -> cleaned text, so the reranker scores the same text as indexed.
        # Optionally prepend the title so the reranker sees company ticker +
        # section name (mirrors DenseIndexer and title-aware BM25).
        def _candidate_text(doc):
            text = cleaner.clean(doc.text)
            if args.include_title:
                title = doc.metadata.get("title", "").strip()
                if title:
                    return f"{title}\n{text}"
            return text

        corpus_text_by_id = {doc.id_: _candidate_text(doc) for doc in ds.corpus}

        for reranker_name in ("none", "cross_encoder"):
            rows = run_config(
                ds, indexer, corpus_text_by_id,
                reranker_name, args.rerank_model, args.eval_k,
                rerank_max_length=args.rerank_max_length,
            )
            all_rows.extend(rows)
            ndcgs = [r[f"ndcg@{args.eval_k}"] for r in rows]
            recalls = [r[f"recall@{args.eval_k}"] for r in rows]
            agg = {
                "n_evaluated_queries": len(rows),
                f"ndcg@{args.eval_k}": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
                f"recall@{args.eval_k}": sum(recalls) / len(recalls) if recalls else 0.0,
                f"mrr@{args.eval_k}": (
                    sum(r[f"mrr@{args.eval_k}"] for r in rows) / len(rows)
                    if rows else 0.0
                ),
                "n_zero_hit_queries": sum(
                    1 for r in rows if r[f"hits@{args.eval_k}"] == 0
                ),
                "mean_pool_recall@100": (
                    sum(r[f"pool_recall@{RECALL_POOL_K}"] for r in rows) / len(rows)
                    if rows else 0.0
                ),
            }
            aggregate[f"{name}|{args.indexer}|{reranker_name}"] = agg
            print(f"[{name}/{args.indexer}] reranker={reranker_name!r}: {agg}")

    per_query = pd.DataFrame(all_rows)
    per_query_path = out_dir / "per_query.csv"
    per_query.to_csv(per_query_path, index=False)

    benchmark = {
        "datasets": args.datasets,
        "indexer": args.indexer,
        "embed_model": args.model if args.indexer == "dense" else None,
        "rerank_model": args.rerank_model,
        "cleaner": args.cleaner,
        "eval_k": args.eval_k,
        "recall_pool_k": RECALL_POOL_K,
        "aggregate": aggregate,
    }
    (out_dir / "benchmark.json").write_text(json.dumps(benchmark, indent=2))

    print(f"\nWrote {per_query_path}")
    print(f"Wrote {out_dir / 'benchmark.json'}")


if __name__ == "__main__":
    main()