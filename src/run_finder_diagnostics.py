"""Run the FinDER retrieval diagnostics (Tasks 2 + 3 of task/task_finder.md).

Orchestrates, without touching any existing retrieval component:

  Task 2  missing-relevant-document diagnostic dataset
            -> finder_retrieval_failures.jsonl / .csv
            -> finder_failure_summary.md
  Task 3  candidate-retrieval coverage comparison
            -> finder_retrieval_comparison.csv
            -> finder_query_level_metrics.csv
            -> finder_candidate_union.jsonl
            -> finder_candidate_recall_report.md

Also writes reusable artifacts so future experiments don't re-retrieve:
  raw_runs.json        top-100 dense + BM25 ids per evaluable query
  diagnostics_summary.json  all aggregates (machine-readable)

Usage:
    uv run python -m src.run_finder_diagnostics
    uv run python -m src.run_finder_diagnostics --out-dir results/finder_analysis
"""

from __future__ import annotations

import argparse
import csv
import json
from datetime import date
from pathlib import Path

from src.data_reader import load_dataset
from src.diagnostics import coverage, failure_records
from src.diagnostics.fusion import RRF_K
from src.diagnostics.retrieval_runs import (
    DENSE_MODEL,
    SPLADE_MODEL,
    TOP_K,
    relevant_by_query,
    run_retrieval,
)

DATASET = "finder"


def _write_jsonl(path: Path, records: list[dict]) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for rec in records:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")


def _write_csv(path: Path, records: list[dict]) -> None:
    if not records:
        path.write_text("")
        return
    with open(path, "w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(records[0].keys()))
        writer.writeheader()
        writer.writerows(records)


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def _failure_summary_md(summary: dict, metadata: dict, affected_query_ids: list[str]) -> str:
    lines = [
        "# FinDER Retrieval Failures — Missing Relevant Documents (Task 2)",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Dataset | `{metadata['dataset']}` |",
        f"| Candidate pool | dense top-{metadata['top_k_per_retriever']} (BGE) |",
        f"| Dense model | `{DENSE_MODEL}` |",
        f"| BM25 | rank_bm25.BM25Okapi, cleaner `{metadata['cleaner']}` |",
        f"| Qrels | `{metadata['dataset_fingerprint']['qrels']['path']}` (sha256 `{metadata['dataset_fingerprint']['qrels']['sha256'][:12]}…`) |",
        "",
        "## Headline numbers",
        "",
        "| Metric | Value |",
        "|---|---:|",
        f"| Total queries in dataset | {summary['total_queries_in_dataset']} |",
        f"| Evaluable queries (released qrels) | {summary['total_evaluable_queries']} |",
        f"| Queries with ≥1 missing relevant doc | {summary['queries_with_missing_relevant_doc']} |",
        f"| Percentage of queries affected | {summary['pct_queries_affected']:.2f}% |",
        f"| Total ground-truth relevant docs (instances) | {summary['total_ground_truth_relevant_docs']} |",
        f"| Total missing relevant docs (instances) | {summary['total_missing_relevant_docs']} |",
        f"| Pool Recall@100 (dense, macro = mean per query) | {summary['pool_recall_at_100_macro']:.4f} |",
        f"| Pool Recall@100 (dense, micro = over doc instances) | {summary['pool_recall_at_100_micro']:.4f} |",
        "",
        f"Note: {summary['total_queries_in_dataset'] - summary['total_evaluable_queries']} of "
        f"{summary['total_queries_in_dataset']} queries have no released relevance labels and are "
        "excluded from this analysis — they are not silently treated as non-relevant.",
        "",
        "## Most frequently missing document titles",
        "",
        "| Title | Missing count |",
        "|---|---:|",
    ]
    lines += [f"| {title} | {n} |" for title, n in summary["top_missing_titles"]]
    lines += [
        "",
        "## Distribution of missing documents by relevance grade",
        "",
        "| Relevance score | Count |",
        "|---|---:|",
    ]
    lines += [
        f"| {grade} | {n} |" for grade, n in sorted(summary["missing_by_relevance_grade"].items())
    ]
    lines += [
        "",
        "## Failure category distribution (manual classification)",
        "",
        "| Category | Count |",
        "|---|---:|",
    ]
    lines += [
        f"| {cat} | {n} |"
        for cat, n in sorted(summary["failure_category_distribution"].items())
    ]
    lines += [
        "",
        "All `failure_type` fields are intentionally left empty — categories must be",
        "assigned by manual inspection against the taxonomy in `task/task_finder.md`",
        "(lexical/semantic mismatch, entity resolution, temporal mismatch, granularity",
        "mismatch, context loss, corpus coverage, annotation issue, other).",
        "",
        "## Queries responsible for the recall gap",
        "",
        f"{summary['queries_with_missing_relevant_doc']} of {summary['total_evaluable_queries']} "
        "evaluable queries lose at least one ground-truth document from the dense "
        "candidate pool:",
        "",
        "````text",
        ", ".join(affected_query_ids),
        "````",
        "",
        "Inspect `finder_retrieval_failures.jsonl` (one record per missing document,",
        "with `dense_rank` / `bm25_rank` context) to classify each failure.",
        "",
    ]
    return "\n".join(lines)


def _recall_report_md(
    metrics: dict,
    stats: dict,
    benefit: list[dict],
    validation: dict,
    metadata: dict,
    n_unlabelled: int,
) -> str:
    m = metrics
    lines = [
        "# FinDER Candidate Retrieval Coverage — Dense vs BM25 vs Union vs RRF (Task 3)",
        "",
        f"Generated: {date.today().isoformat()}",
        "",
        "## Configuration",
        "",
        "| Parameter | Value |",
        "|---|---|",
        f"| Dataset | `{metadata['dataset']}` |",
        f"| Evaluable queries | {m['dense']['n_queries']} "
        f"({n_unlabelled} queries without released labels excluded) |",
        f"| Dense model | `{DENSE_MODEL}` |",
        f"| BM25 | rank_bm25.BM25Okapi |",
        f"| Candidates per retriever | top-{metadata['top_k_per_retriever']} |",
        f"| RRF | equal weights, k={RRF_K} |",
        f"| Cleaner | `{metadata['cleaner']}` |",
        "",
        "## Summary comparison",
        "",
        "| Retrieval configuration | Recall@10 | Recall@20 | Recall@50 | Recall@100 | nDCG@10 |",
        "|---|---:|---:|---:|---:|---:|",
        "| Dense BGE | "
        + " | ".join(_fmt(m["dense"][f"recall@{k}"]) for k in (10, 20, 50, 100))
        + f" | {_fmt(m['dense']['ndcg@10'])} |",
        "| BM25 | "
        + " | ".join(_fmt(m["bm25"][f"recall@{k}"]) for k in (10, 20, 50, 100))
        + f" | {_fmt(m['bm25']['ndcg@10'])} |",
        "| Dense + BM25 union | "
        + " | ".join(_fmt(m["union"][f"recall@{k}"]) for k in (10, 20, 50))
        + f" | N/A* | {_fmt(m['union']['ndcg@10'])} |",
        "| Hybrid RRF | "
        + " | ".join(_fmt(m["rrf"][f"recall@{k}"]) for k in (10, 20, 50, 100))
        + f" | {_fmt(m['rrf']['ndcg@10'])} |",
        "",
        f"\\* For the union we report **pool Recall = {_fmt(m['union']['pool_recall'])}** "
        "over the entire deduplicated candidate set, because the union can contain "
        "more than 100 documents. Union Recall@10/20/50 and nDCG@10 are computed on "
        "a deterministic round-robin interleaving of the two ranked lists (dense "
        "first) — they describe that interleave, not any production ranker.",
        "",
        "## Additional analysis",
        "",
        "Over all ground-truth (query, relevant document) instances "
        f"(n = {stats['n_relevant_doc_instances']}):",
        "",
        "| Quantity | Value |",
        "|---|---:|",
        f"| Recovered by both dense and BM25 | {stats['pct_recovered_by_both']:.2f}% "
        f"({stats['counts']['both']}) |",
        f"| Recovered exclusively by dense | {stats['pct_recovered_dense_only']:.2f}% "
        f"({stats['counts']['dense_only']}) |",
        f"| Recovered exclusively by BM25 | {stats['pct_recovered_bm25_only']:.2f}% "
        f"({stats['counts']['bm25_only']}) |",
        f"| Missed by both | {stats['pct_missed_by_both']:.2f}% "
        f"({stats['counts']['neither']}) |",
        f"| Average candidate pool size after dedup | {stats['mean_union_pool_size']:.1f} docs |",
        f"| Dense Recall@100 (mean per query) | {_fmt(stats['mean_dense_recall@100'])} |",
        f"| BM25 Recall@100 (mean per query) | {_fmt(stats['mean_bm25_recall@100'])} |",
        f"| Union pool Recall (mean per query) | {_fmt(stats['mean_union_pool_recall'])} |",
        f"| Recall increase from adding BM25 candidates | +{stats['recall_gain_pp_from_bm25']:.2f} pp "
        f"(+{stats['recall_gain_pct_from_bm25']:.1f}% relative) |",
        "",
        "## Queries that benefit most from lexical (BM25) retrieval",
        "",
        "| query_id | n_relevant | dense r@100 | union pool recall | gain | BM25-only recoveries |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    lines += [
        f"| {row['query_id']} | {row['n_relevant']} | "
        f"{_fmt(row['dense_recall@100'])} | {_fmt(row['union_pool_recall'])} | "
        f"+{row['recall_gain']:.3f} | {row['recovered_by_bm25_only']} |"
        for row in benefit
    ]
    lines += [
        "",
        "Full per-query detail: `finder_query_level_metrics.csv`; per-query union",
        "with ranks and sources: `finder_candidate_union.jsonl`.",
        "",
        "## Validation against the existing evaluation pipeline",
        "",
        "Aggregates were cross-checked with `src.evaluate.evaluate()` on identical",
        "inputs (constraint 9 of the task):",
        "",
        "| Configuration | pipeline nDCG@10 | diagnostics nDCG@10 | pipeline Recall@10 | diagnostics Recall@10 | match |",
        "|---|---:|---:|---:|---:|---|",
    ]
    lines += [
        f"| {name} | {v['pipeline_ndcg@10']:.6f} | {v['diagnostics_ndcg@10']:.6f} | "
        f"{v['pipeline_recall@10']:.6f} | {v['diagnostics_recall@10']:.6f} | "
        f"{'PASS' if v['match'] else 'FAIL'} |"
        for name, v in validation.items()
    ]
    lines += [
        "",
        "## Interpretation notes",
        "",
        "- Qrels are binary (score=1) and cover only ~30% of FinDER queries — all",
        "  numbers are local signals, not the Kaggle leaderboard.",
        "- The dense pool reproduces the known baseline: pool Recall@100 = "
        f"{_fmt(stats['mean_dense_recall@100'])} (benchmark.json: 0.8385).",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="FinDER retrieval diagnostics (Tasks 2 + 3).")
    parser.add_argument("--out-dir", default="results/finder_analysis")
    parser.add_argument("--dataset", default=DATASET)
    parser.add_argument("--top-k", type=int, default=TOP_K)
    parser.add_argument(
        "--cleaner",
        default="trim",
        help="text normalization for documents AND queries "
        "(trim = production baseline, collapse_whitespace = table flattening)",
    )
    parser.add_argument(
        "--query-instruction",
        default="",
        help="BGE query-side prefix for dense retrieval, e.g. "
        "'Represent this sentence for searching relevant passages: ' "
        "(documents/reranker never prefixed; default '' = baseline)",
    )
    parser.add_argument(
        "--dense-index-dir",
        default=None,
        help=f"default: indexes/{DATASET} for trim, indexes/{DATASET}_<cleaner> otherwise",
    )
    parser.add_argument(
        "--bm25-index-dir",
        default=None,
        help=f"default: indexes/{DATASET}_keyword for trim, indexes/{DATASET}_<cleaner>_keyword otherwise",
    )
    parser.add_argument(
        "--no-cache",
        action="store_true",
        help="re-run retrieval even if raw_runs.json exists",
    )
    parser.add_argument(
        "--retriever",
        default="dense",
        choices=["dense", "hyde"],
        help="dense = baseline BGE; hyde = LLM-generated hypothetical 10-K "
        "passage fused with the query ranking via RRF (OpenRouter, "
        "OPEROUTER_API_KEY in .env)",
    )
    parser.add_argument(
        "--hyde-model",
        default="openai/gpt-4o-mini",
        help="OpenRouter model for hypothetical doc / keyword generation",
    )
    parser.add_argument(
        "--bm25-include-title",
        action="store_true",
        help="use/build a BM25 index that prepends metadata['title'] to each chunk",
    )
    parser.add_argument(
        "--expander",
        default="identity",
        choices=["identity", "deterministic", "auto", "auto_alias", "auto_abbr", "llm_keywords", "hybrid"],
        help="query expansion strategy applied to BOTH dense and BM25",
    )
    parser.add_argument(
        "--expansion-cache",
        default=None,
        help="cache file for LLM keyword expansion (required for llm_keywords/hybrid)",
    )
    parser.add_argument(
        "--combsum-alpha",
        type=float,
        default=0.15,
        help="BM25 weight in CombSUM fusion (0 = dense only, 1 = BM25 only)",
    )
    parser.add_argument(
        "--top-k-pool",
        type=int,
        default=None,
        help="retrieve this many candidates per retriever before fusion (default=top-k)",
    )
    parser.add_argument(
        "--sparse",
        default="bm25",
        choices=["bm25", "splade"],
        help="sparse retriever fused with dense (splade always indexes title + text)",
    )
    parser.add_argument(
        "--splade-model",
        default=SPLADE_MODEL,
        help="HuggingFace id of the SPLADE model (with --sparse splade)",
    )
    parser.add_argument(
        "--reverse-tickers",
        action="store_true",
        help="deterministic expander also adds the ticker for company names (Coupang -> CPNG)",
    )
    args = parser.parse_args()

    # Load .env (e.g. OPEROUTER_API_KEY for HyDE) before any LLM construction.
    from dotenv import load_dotenv

    load_dotenv()

    if args.cleaner not in ("trim", "identity"):
        suffix = f"_{args.cleaner}"
    else:
        suffix = ""
    title_suffix = "_title" if args.bm25_include_title else ""
    dense_index_dir = args.dense_index_dir or f"indexes/{args.dataset}{suffix}"
    # Model name in the dir so indexes of different SPLADE models never collide.
    sparse_dir = (
        f"_splade_{args.splade_model.split('/')[-1]}"
        if args.sparse == "splade"
        else f"_keyword{title_suffix}"
    )
    bm25_index_dir = args.bm25_index_dir or f"indexes/{args.dataset}{suffix}{sparse_dir}"

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = None if args.no_cache else out_dir / "raw_runs.json"

    runs, metadata = run_retrieval(
        dataset_name=args.dataset,
        top_k=args.top_k,
        dense_index_dir=dense_index_dir,
        bm25_index_dir=bm25_index_dir,
        cache_path=cache,
        cleaner_name=args.cleaner,
        query_instruction=args.query_instruction,
        retriever=args.retriever,
        hyde_model=args.hyde_model,
        expander_name=args.expander,
        expansion_cache_path=args.expansion_cache,
        bm25_include_title=args.bm25_include_title,
        top_k_pool=args.top_k_pool,
        sparse=args.sparse,
        sparse_model=args.splade_model,
        reverse_tickers=args.reverse_tickers,
    )
    ds = load_dataset(args.dataset)
    relevant = relevant_by_query(ds)
    n_unlabelled = len(ds.queries) - len(runs)

    # ---------------- Task 2: missing-relevant-documents diagnostics ----------------
    records = failure_records.build_failure_records(ds, runs)
    _write_jsonl(out_dir / "finder_retrieval_failures.jsonl", records)
    _write_csv(out_dir / "finder_retrieval_failures.csv", records)
    summary = failure_records.summarize_failures(ds, runs, records)
    affected_query_ids = sorted({r["query_id"] for r in records})
    (out_dir / "finder_failure_summary.md").write_text(
        _failure_summary_md(summary, metadata, affected_query_ids), encoding="utf-8"
    )

    # ---------------- Task 3: candidate coverage comparison ----------------
    metrics = coverage.config_metrics(runs, relevant, combsum_alpha=args.combsum_alpha)
    stats = coverage.coverage_stats(runs, relevant)
    validation = coverage.validate_against_pipeline(ds, runs, metrics, combsum_alpha=args.combsum_alpha)
    benefit = coverage.bm25_benefit_breakdown(runs, relevant)

    comparison_rows = []
    display = {
        "dense": "Dense BGE",
        "bm25": "BM25",
        "union": "Dense + BM25 union",
        "rrf": "Hybrid RRF",
        "combsum": f"Hybrid CombSUM (alpha={args.combsum_alpha})",
    }
    for key in display:
        if key not in metrics:
            continue
        row = {
            "configuration": display[key],
            "recall@10": round(metrics[key]["recall@10"], 6),
            "recall@20": round(metrics[key]["recall@20"], 6),
            "recall@50": round(metrics[key]["recall@50"], 6),
            "recall@100": (
                "" if key == "union" else round(metrics[key]["recall@100"], 6)
            ),
            "ndcg@10": round(metrics[key]["ndcg@10"], 6),
            "pool_recall_full_union": round(metrics[key]["pool_recall"], 6)
            if key == "union"
            else round(metrics[key]["recall@100"], 6),
        }
        if key == "union":
            row["notes"] = (
                "union: recall@100 reported as pool recall over full dedup set; "
                "recall@10/20/50 & ndcg on round-robin interleave"
            )
        elif key == "rrf":
            row["notes"] = f"equal-weight RRF k={RRF_K}"
        elif key == "combsum":
            row["notes"] = f"Min-Max CombSUM alpha={args.combsum_alpha}"
        else:
            row["notes"] = ""
        comparison_rows.append(row)
    _write_csv(out_dir / "finder_retrieval_comparison.csv", comparison_rows)

    _write_csv(out_dir / "finder_query_level_metrics.csv", coverage.query_level_rows(runs, relevant))
    _write_jsonl(out_dir / "finder_candidate_union.jsonl", coverage.union_records(runs, relevant))
    (out_dir / "finder_candidate_recall_report.md").write_text(
        _recall_report_md(metrics, stats, benefit, validation, metadata, n_unlabelled),
        encoding="utf-8",
    )

    # ---------------- machine-readable aggregate for reuse ----------------
    machine = {
        "metadata": metadata,
        "task2_summary": summary,
        "task3_metrics": metrics,
        "task3_coverage_stats": stats,
        "task3_validation": validation,
        "task3_bm25_benefit_top": benefit,
        "affected_query_ids": affected_query_ids,
    }
    (out_dir / "diagnostics_summary.json").write_text(
        json.dumps(machine, indent=2, default=str)
    )

    print(f"Wrote diagnostics to {out_dir}/")
    print(
        f"  Task 2: {len(records)} missing-doc records across "
        f"{summary['queries_with_missing_relevant_doc']}/{summary['total_evaluable_queries']} queries "
        f"(macro pool recall {summary['pool_recall_at_100_macro']:.4f})"
    )
    combsum_msg = ""
    if "combsum" in metrics:
        combsum_msg = f" combsum r@100={metrics['combsum']['recall@100']:.4f}"
    print(f"  Task 3: dense r@100={metrics['dense']['recall@100']:.4f} "
          f"bm25 r@100={metrics['bm25']['recall@100']:.4f} "
          f"union pool={metrics['union']['pool_recall']:.4f} "
          f"rrf r@100={metrics['rrf']['recall@100']:.4f}"
          f"{combsum_msg}")
    ok = all(v["match"] for v in validation.values())
    print(f"  Validation vs src.evaluate.evaluate: {'PASS' if ok else 'FAIL'}")


if __name__ == "__main__":
    main()
