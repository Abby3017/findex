"""Task 2: missing-relevant-documents diagnostic dataset.

For every evaluable query, compare the ground-truth relevant documents with
the production candidate pool (dense top-100 — the pool whose Recall@100 is
0.839 on FinDER) and emit one diagnostic record per (query, missing doc)
pair, preserving the query-level context on every record.

The `failure_type` field is intentionally left EMPTY for manual
classification against the taxonomy in task/task_finder.md (lexical
mismatch, semantic mismatch, entity resolution, temporal mismatch,
granularity mismatch, context loss, corpus coverage, annotation issue,
other/unknown). Nothing is auto-assigned from embedding or BM25 scores.
"""

from __future__ import annotations

from collections import Counter

from src.data_reader import Dataset
from src.diagnostics.retrieval_runs import QueryRun, relevant_by_query

# Round-trip safe join separator for list fields inside the CSV output.
# FinDER ids are alphanumeric, so a single space cannot occur inside an id.
LIST_SEP = " "


def _rank_of(doc_id: str, ranked_ids: list[str]) -> int | None:
    """1-based rank of doc_id in ranked_ids, None if absent."""
    try:
        return ranked_ids.index(doc_id) + 1
    except ValueError:
        return None


def build_failure_records(
    ds: Dataset,
    runs: list[QueryRun],
    pool_key: str = "dense_ids",
) -> list[dict]:
    """Build one diagnostic record per (query, missing relevant document).

    Args:
        ds: the loaded FinDER dataset (corpus docs carry title metadata).
        runs: first-stage runs (see retrieval_runs.run_retrieval).
        pool_key: which retriever's top-100 forms the candidate pool that
            defines a failure. Default "dense_ids" — the production pool.

    Returns:
        List of records following the schema in task/task_finder.md §2.
    """
    relevant = relevant_by_query(ds)
    corpus_by_id: dict[str, object] = {}
    for doc in ds.corpus:
        corpus_by_id.setdefault(doc.id_, doc)  # stable: first occurrence wins

    qrel_score: dict[tuple[str, str], int] = {
        (row.query_id, row.corpus_id): int(row.score)
        for row in ds.qrels.itertuples(index=False)
    }

    records: list[dict] = []
    for run in runs:
        rel_ids = sorted(relevant[run.query_id])
        pool = getattr(run, pool_key)
        pool_set = set(pool)
        missing = [cid for cid in rel_ids if cid not in pool_set]
        if not missing:
            continue
        for missing_id in missing:
            doc = corpus_by_id.get(missing_id)
            if doc is None:
                # A qrels id absent from the corpus must be surfaced, not
                # silently dropped (constraint 10 of the task).
                raise KeyError(
                    f"qrels reference {missing_id!r} (query {run.query_id!r}) "
                    "does not exist in the corpus"
                )
            records.append(
                {
                    # query-level context (repeated on each record)
                    "query_id": run.query_id,
                    "query_text": run.query_text,
                    "relevant_doc_ids": LIST_SEP.join(rel_ids),
                    "retrieved_doc_ids": LIST_SEP.join(pool),
                    "missing_doc_ids": LIST_SEP.join(missing),
                    # per-missing-document fields
                    "missing_doc_id": missing_id,
                    "document_title": doc.metadata.get("title", ""),
                    "document_text": doc.text,
                    "relevance_score": qrel_score.get((run.query_id, missing_id)),
                    "dense_rank": _rank_of(missing_id, run.dense_ids),
                    "bm25_rank": _rank_of(missing_id, run.bm25_ids),
                    # manual classification — left empty by design
                    "failure_type": "",
                }
            )
    return records


def summarize_failures(
    ds: Dataset,
    runs: list[QueryRun],
    records: list[dict],
) -> dict:
    """Aggregate statistics for finder_failure_summary.md (Task 2 §4)."""
    from src.evaluate import recall_at_k

    relevant = relevant_by_query(ds)
    total_queries = len(runs)
    affected_queries = len({r["query_id"] for r in records})
    total_relevant_docs = sum(len(rel) for rel in relevant.values())
    # each record is exactly one (query, missing doc) pair
    total_missing_docs = len(records)
    # macro: mean per-query dense Recall@100 — the 0.839 benchmark headline
    macro_pool_recall = (
        sum(
            recall_at_k(run.dense_ids, relevant[run.query_id], k=100)
            for run in runs
        )
        / total_queries
        if total_queries
        else 0.0
    )

    title_counts = Counter(r["document_title"] or "(no title)" for r in records)
    grade_counts = Counter(r["relevance_score"] for r in records)
    category_counts = Counter(r["failure_type"] or "unassigned (pending manual review)" for r in records)

    return {
        "total_evaluable_queries": total_queries,
        "total_queries_in_dataset": len(ds.queries),
        "queries_with_missing_relevant_doc": affected_queries,
        "total_ground_truth_relevant_docs": total_relevant_docs,
        "total_missing_relevant_docs": total_missing_docs,
        "pct_queries_affected": (
            affected_queries / total_queries * 100 if total_queries else 0.0
        ),
        # micro: over (query, relevant doc) instances — weights the
        # multi-relevant-doc queries more heavily
        "pool_recall_at_100_micro": (
            1.0 - total_missing_docs / total_relevant_docs
            if total_relevant_docs
            else 0.0
        ),
        # macro: mean per-query recall — matches the benchmark headline (0.839)
        "pool_recall_at_100_macro": macro_pool_recall,
        "top_missing_titles": title_counts.most_common(10),
        "missing_by_relevance_grade": dict(grade_counts),
        "failure_category_distribution": dict(category_counts),
    }
