"""Retrieval evaluation: nDCG@10 and Recall@k on released qrels.

Qrels are binary (score=1). nDCG uses position-discounted gain with binary
relevance; IDCG is the ideal ranking of the relevant items. These are local
signals only — released qrels cover ~30% of the labels.

Usage:
    from src.evaluate import evaluate
    scores = evaluate(qrels, retrieved, k=10)  # retrieved: {query_id: [corpus_id, ...]}
"""

from __future__ import annotations

import math

import pandas as pd


def ndcg_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    dcg = 0.0
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            dcg += 1.0 / math.log2(rank + 1)
    ideal_hits = min(len(relevant_ids), k)
    idcg = sum(1.0 / math.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    if not relevant_ids:
        return 0.0
    hits = sum(1 for cid in retrieved_ids[:k] if cid in relevant_ids)
    return hits / len(relevant_ids)


def reciprocal_rank(retrieved_ids: list[str], relevant_ids: set[str], k: int = 10) -> float:
    """MRR@k: 1/rank of the first relevant item within top-k, else 0.

    Meaningful for single-relevant-doc queries (FinQABench: all 30; FinDER:
    46/64). For multi-doc queries it only reflects the first hit — keep
    nDCG as the primary set-aware metric and use MRR as a diagnostic.
    """
    for rank, cid in enumerate(retrieved_ids[:k], start=1):
        if cid in relevant_ids:
            return 1.0 / rank
    return 0.0


def evaluate(qrels: pd.DataFrame, retrieved: dict[str, list[str]], k: int = 10) -> dict:
    """Average nDCG@k, Recall@k and MRR@k over queries that have qrels labels."""
    relevant_by_query = (
        qrels[qrels["score"] == 1].groupby("query_id")["corpus_id"].apply(set).to_dict()
    )
    ndcgs: list[float] = []
    recalls: list[float] = []
    mrrs: list[float] = []
    for qid, relevant in relevant_by_query.items():
        if qid not in retrieved:
            continue
        ndcgs.append(ndcg_at_k(retrieved[qid], relevant, k))
        recalls.append(recall_at_k(retrieved[qid], relevant, k))
        mrrs.append(reciprocal_rank(retrieved[qid], relevant, k))
    return {
        "n_queries": len(ndcgs),
        f"ndcg@{k}": sum(ndcgs) / len(ndcgs) if ndcgs else 0.0,
        f"recall@{k}": sum(recalls) / len(recalls) if recalls else 0.0,
        f"mrr@{k}": sum(mrrs) / len(mrrs) if mrrs else 0.0,
    }


def bootstrap_ci(
    a: list[float], b: list[float], n: int = 1000, seed: int = 0, alpha: float = 0.05
) -> dict:
    """Paired bootstrap of mean(b) - mean(a) over queries.

    `a` and `b` are per-query scores of two systems on the SAME queries, in the
    same order. Returns the observed mean difference and the (1-alpha)
    percentile CI; the CI excluding 0 is the significance criterion in the task
    plan.
    """
    import random

    if len(a) != len(b):
        raise ValueError("a and b must be paired (same length)")
    if not a:
        return {"delta": 0.0, "lo": 0.0, "hi": 0.0, "n_queries": 0}
    diffs = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    m = len(diffs)
    means = sorted(sum(diffs[rng.randrange(m)] for _ in range(m)) / m for _ in range(n))
    lo = means[int(n * alpha / 2)]
    hi = means[min(n - 1, int(n * (1 - alpha / 2)))]
    return {"delta": sum(diffs) / m, "lo": lo, "hi": hi, "n_queries": m}
