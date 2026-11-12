"""Task 3: candidate-retrieval coverage comparison (dense vs BM25 vs union vs RRF).

Configurations (all on the same eval queries and qrels, no reranking, no
query expansion, no new models):

  E0 dense    BGE top-100 ranking
  E1 bm25     BM25 top-100 ranking
  E2 union    full deduplicated dense∪bm25 candidate pool (round-robin
              interleaved only so cut-off metrics can be reported; pool
              recall over the FULL union is the coverage headline)
  E3 rrf      equal-weight RRF (k=60) over both top-100 lists, top-100

All per-query metrics reuse src.evaluate (recall_at_k / ndcg_at_k) so the
numbers are consistent with the existing evaluation pipeline; a separate
validation step cross-checks aggregates against src.evaluate.evaluate().
"""

from __future__ import annotations

from src.data_reader import Dataset
from src.diagnostics.fusion import RRF_K, candidate_union, comb_sum_fuse, rrf_fuse
from src.diagnostics.retrieval_runs import QueryRun, relevant_by_query
from src.evaluate import evaluate, ndcg_at_k, recall_at_k

K_VALUES = (10, 20, 50, 100)
NDCG_K = 10

LIST_SEP = " "  # FinDER ids are alphanumeric — space cannot occur inside one


def config_rankings(
    run: QueryRun,
    combsum_alpha: float = 0.15,
) -> dict[str, dict[str, list[str]]]:
    """All retrieval configurations for one query as name -> ranked ids.

    The union keeps its natural interleaved order only so that Recall@k /
    nDCG@k have a deterministic cut-off; the full-union pool recall (which
    does not depend on that order) is computed separately.

    CombSUM fusion is included only when both dense_scores and bm25_scores
    are present in the QueryRun (newer caches). Alpha is the BM25 weight:
    fused_score = (1-alpha) * dense_norm + alpha * bm25_norm.
    """
    union_ids, _ = candidate_union(
        {"dense": run.dense_ids, "bm25": run.bm25_ids}
    )
    rrf_ids = [
        cid for cid, _ in rrf_fuse(
            {"dense": run.dense_ids, "bm25": run.bm25_ids}, top_k=K_VALUES[-1]
        )
    ]
    out = {
        "dense": {"dense": run.dense_ids},
        "bm25": {"bm25": run.bm25_ids},
        "union": {"union": union_ids},
        "rrf": {"rrf": rrf_ids},
    }
    if run.dense_scores and run.bm25_scores:
        combsum_ids = [
            cid for cid, _ in comb_sum_fuse(
                {"dense": run.dense_scores, "bm25": run.bm25_scores},
                weights={"dense": 1 - combsum_alpha, "bm25": combsum_alpha},
                top_k=K_VALUES[-1],
            )
        ]
        out["combsum"] = {"combsum": combsum_ids}
    return out


def config_metrics(
    runs: list[QueryRun],
    relevant: dict[str, set[str]],
    combsum_alpha: float = 0.15,
) -> dict[str, dict]:
    """Aggregate Recall@10/20/50/100 + nDCG@10 per configuration.

    For the union, recall@100 is additionally reported as pool recall over
    the full deduplicated candidate set (which can exceed 100 documents) —
    both values are kept so the report can distinguish them explicitly.
    """
    out: dict[str, dict] = {}
    names = ["dense", "bm25", "union", "rrf"]
    if runs and runs[0].dense_scores and runs[0].bm25_scores:
        names.append("combsum")
    for name in names:
        per_k: dict[int, list[float]] = {k: [] for k in K_VALUES}
        ndcgs: list[float] = []
        for run in runs:
            ranked = config_rankings(run, combsum_alpha=combsum_alpha)[name][name]
            rel = relevant[run.query_id]
            for k in K_VALUES:
                per_k[k].append(recall_at_k(ranked, rel, k=k))
            ndcgs.append(ndcg_at_k(ranked, rel, k=NDCG_K))
        out[name] = {
            "n_queries": len(runs),
            **{f"recall@{k}": sum(v) / len(v) for k, v in per_k.items()},
            f"ndcg@{NDCG_K}": sum(ndcgs) / len(ndcgs),
        }

    # Pool recall over the *entire* union (never truncated to 100).
    pool_recalls: list[float] = []
    for run in runs:
        union_ids, _ = candidate_union(
            {"dense": run.dense_ids, "bm25": run.bm25_ids}
        )
        pool_recalls.append(recall_at_k(union_ids, relevant[run.query_id], k=len(union_ids)))
    out["union"]["pool_recall"] = sum(pool_recalls) / len(pool_recalls)
    return out


def query_level_rows(
    runs: list[QueryRun],
    relevant: dict[str, set[str]],
) -> list[dict]:
    """Query-level diagnostics table (Task 3 §3)."""
    rows = []
    for run in runs:
        rel = relevant[run.query_id]
        union_ids, _ = candidate_union(
            {"dense": run.dense_ids, "bm25": run.bm25_ids}
        )
        dense_set, bm25_set, union_set = set(run.dense_ids), set(run.bm25_ids), set(union_ids)
        rows.append(
            {
                "query_id": run.query_id,
                "query_text": run.query_text,
                "relevant_doc_count": len(rel),
                "dense_recall@100": recall_at_k(run.dense_ids, rel, k=100),
                "bm25_recall@100": recall_at_k(run.bm25_ids, rel, k=100),
                "union_recall": recall_at_k(union_ids, rel, k=len(union_ids)),
                "dense_missing_ids": LIST_SEP.join(sorted(rel - dense_set)),
                "bm25_missing_ids": LIST_SEP.join(sorted(rel - bm25_set)),
                "union_missing_ids": LIST_SEP.join(sorted(rel - union_set)),
            }
        )
    return rows


def union_records(
    runs: list[QueryRun],
    relevant: dict[str, set[str]],
) -> list[dict]:
    """Per-query candidate union with original ranks and sources (JSONL)."""
    records = []
    for run in runs:
        union_ids, info = candidate_union(
            {"dense": run.dense_ids, "bm25": run.bm25_ids}
        )
        candidates = []
        for doc_id in union_ids:
            ranks = info[doc_id]
            candidates.append(
                {
                    "doc_id": doc_id,
                    "dense_rank": ranks.get("dense"),
                    "bm25_rank": ranks.get("bm25"),
                    "sources": sorted(ranks),
                }
            )
        records.append(
            {
                "query_id": run.query_id,
                "query_text": run.query_text,
                "relevant_doc_ids": sorted(relevant[run.query_id]),
                "union_size": len(union_ids),
                "candidates": candidates,
            }
        )
    return records


def coverage_stats(
    runs: list[QueryRun],
    relevant: dict[str, set[str]],
) -> dict:
    """Additional analysis (Task 3 §5).

    All percentages are over ground-truth (query, relevant doc) pairs —
    i.e. over relevant-document instances, not queries.
    """
    n_pairs = 0
    both = dense_only = bm25_only = neither = 0
    dense_hits = bm25_hits = union_hits = 0
    union_sizes: list[int] = []
    per_query_recall = {"dense": [], "bm25": [], "union": []}
    for run in runs:
        rel = relevant[run.query_id]
        dense_set, bm25_set = set(run.dense_ids), set(run.bm25_ids)
        union_ids, _ = candidate_union(
            {"dense": run.dense_ids, "bm25": run.bm25_ids}
        )
        union_set = set(union_ids)
        union_sizes.append(len(union_ids))
        for doc_id in rel:
            n_pairs += 1
            in_d, in_b = doc_id in dense_set, doc_id in bm25_set
            both += in_d and in_b
            dense_only += in_d and not in_b
            bm25_only += in_b and not in_d
            neither += not in_d and not in_b
        dense_hits += len(rel & dense_set)
        bm25_hits += len(rel & bm25_set)
        union_hits += len(rel & union_set)
        per_query_recall["dense"].append(recall_at_k(run.dense_ids, rel, k=100))
        per_query_recall["bm25"].append(recall_at_k(run.bm25_ids, rel, k=100))
        per_query_recall["union"].append(recall_at_k(union_ids, rel, k=len(union_ids)))

    mean = lambda xs: sum(xs) / len(xs) if xs else 0.0  # noqa: E731
    dense_r, bm25_r, union_r = (
        mean(per_query_recall["dense"]),
        mean(per_query_recall["bm25"]),
        mean(per_query_recall["union"]),
    )
    pct = lambda n: n / n_pairs * 100 if n_pairs else 0.0  # noqa: E731
    return {
        "n_relevant_doc_instances": n_pairs,
        "pct_recovered_by_both": pct(both),
        "pct_recovered_dense_only": pct(dense_only),
        "pct_recovered_bm25_only": pct(bm25_only),
        "pct_missed_by_both": pct(neither),
        "counts": {"both": both, "dense_only": dense_only, "bm25_only": bm25_only, "neither": neither},
        "mean_union_pool_size": mean(union_sizes),
        "mean_dense_recall@100": dense_r,
        "mean_bm25_recall@100": bm25_r,
        "mean_union_pool_recall": union_r,
        "recall_gain_pp_from_bm25": (union_r - dense_r) * 100,
        "recall_gain_pct_from_bm25": (union_r - dense_r) / dense_r * 100 if dense_r else 0.0,
    }


def bm25_benefit_breakdown(
    runs: list[QueryRun],
    relevant: dict[str, set[str]],
    top_n: int = 15,
) -> list[dict]:
    """Queries that gain the most recall when BM25 candidates are added.

    Ranked by absolute recall gain (union pool recall − dense Recall@100);
    ties broken by BM25-only recovered instances, then query id.
    """
    rows = []
    for run in runs:
        rel = relevant[run.query_id]
        dense_set = set(run.dense_ids)
        bm25_set = set(run.bm25_ids)
        union_ids, _ = candidate_union(
            {"dense": run.dense_ids, "bm25": run.bm25_ids}
        )
        d = recall_at_k(run.dense_ids, rel, k=100)
        u = recall_at_k(union_ids, rel, k=len(union_ids))
        if u > d:
            rows.append(
                {
                    "query_id": run.query_id,
                    "query_text": run.query_text,
                    "n_relevant": len(rel),
                    "dense_recall@100": d,
                    "union_pool_recall": u,
                    "recall_gain": u - d,
                    "recovered_by_bm25_only": len(rel & bm25_set - dense_set),
                }
            )
    rows.sort(key=lambda r: (-r["recall_gain"], -r["recovered_by_bm25_only"], r["query_id"]))
    return rows[:top_n]


def validate_against_pipeline(
    ds: Dataset,
    runs: list[QueryRun],
    metrics: dict[str, dict],
    combsum_alpha: float = 0.15,
) -> dict:
    """Cross-check aggregates against src.evaluate.evaluate (constraint 9).

    evaluate() averages over every qrels-labelled query present in the
    retrieved map — exactly our eval queries — so results must match to
    floating-point tolerance.
    """
    checks = {}
    names = [("dense", "dense"), ("bm25", "bm25"), ("rrf", "rrf")]
    if "combsum" in metrics:
        names.append(("combsum", "combsum"))
    for name, key in names:
        retrieved = {
            run.query_id: config_rankings(run, combsum_alpha=combsum_alpha)[name][key]
            for run in runs
        }
        baseline = evaluate(ds.qrels, retrieved, k=NDCG_K)
        mine = metrics[name]
        checks[name] = {
            "pipeline_ndcg@10": baseline[f"ndcg@{NDCG_K}"],
            "diagnostics_ndcg@10": mine[f"ndcg@{NDCG_K}"],
            "pipeline_recall@10": baseline[f"recall@{NDCG_K}"],
            "diagnostics_recall@10": mine[f"recall@{NDCG_K}"],
            "match": (
                abs(baseline[f"ndcg@{NDCG_K}"] - mine[f"ndcg@{NDCG_K}"]) < 1e-9
                and abs(baseline[f"recall@{NDCG_K}"] - mine[f"recall@{NDCG_K}"]) < 1e-9
            ),
        }
    return checks
