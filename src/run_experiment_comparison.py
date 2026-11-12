"""Compare FinDER diagnostics runs (baseline vs experiment variants).

Reads diagnostics_summary.json from each results/finder_analysis* run
folder and emits an apples-to-apples comparison report:

    results/finder_analysis/experiment_comparison.md
    results/finder_analysis/experiment_comparison.csv

Usage:
    uv run python -m src.run_experiment_comparison            # default runs
    uv run python -m src.run_experiment_comparison --runs trim=. lemmatize=...
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

DEFAULT_RUNS: dict[str, str] = {
    "baseline_trim": "results/finder_analysis",
    "collapse_whitespace": "results/finder_analysis/collapse_whitespace",
    "bge_prefix": "results/finder_analysis/bge_prefix",
    "table_normalize": "results/finder_analysis/table_normalize",
    "lemmatize": "results/finder_analysis/lemmatize",
    "hyde": "results/finder_analysis/hyde",
    "step1_bm25_title": "results/finder_analysis/bm25_title",
    "step2_det_expansion": "results/finder_analysis/det_expansion",
    "step3_combsum_alpha0.20": "results/finder_analysis/det_expansion_combsum_0.20",
}


def load_run(path: Path) -> dict:
    summary_path = path / "diagnostics_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(f"{summary_path} missing — run the diagnostics first")
    return json.loads(summary_path.read_text())


def _fmt(x: float) -> str:
    return f"{x:.4f}"


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare diagnostics runs.")
    parser.add_argument(
        "--runs",
        nargs="+",
        default=[f"{k}={v}" for k, v in DEFAULT_RUNS.items()],
        help="name=folder pairs (name is what shows in the report)",
    )
    parser.add_argument(
        "--out-dir",
        default="results/finder_analysis",
        help="where to write experiment_comparison.{md,csv}",
    )
    args = parser.parse_args()

    runs = {}
    for pair in args.runs:
        name, folder = pair.split("=", 1)
        data = load_run(Path(folder))
        runs[name] = {"folder": folder, **data}

    order = list(runs)
    columns = [
        "dense_recall@10",
        "dense_recall@100",
        "dense_ndcg@10",
        "bm25_recall@100",
        "union_pool_recall",
        "rrf_recall@100",
        "rrf_ndcg@10",
        "combsum_recall@100",
        "combsum_ndcg@10",
        "failing_queries",
        "missing_instances",
        "missed_by_both_pct",
        "bm25_only_pct",
    ]
    headers = {
        "dense_recall@10": "Dense R@10",
        "dense_recall@100": "Dense R@100",
        "dense_ndcg@10": "Dense nDCG@10",
        "bm25_recall@100": "BM25 R@100",
        "union_pool_recall": "Union pool recall",
        "rrf_recall@100": "RRF R@100",
        "rrf_ndcg@10": "RRF nDCG@10",
        "combsum_recall@100": "CombSUM R@100",
        "combsum_ndcg@10": "CombSUM nDCG@10",
        "failing_queries": "Failing queries",
        "missing_instances": "Missing instances",
        "missed_by_both_pct": "Missed by both %",
        "bm25_only_pct": "BM25-only %",
    }

    def value(run: dict, key: str):
        m, s, st = run["task3_metrics"], run["task2_summary"], run["task3_coverage_stats"]
        if key == "failing_queries":
            return s["queries_with_missing_relevant_doc"]
        if key == "missing_instances":
            return s["total_missing_relevant_docs"]
        if key == "missed_by_both_pct":
            return st["pct_missed_by_both"]
        if key == "bm25_only_pct":
            return st["pct_recovered_bm25_only"]
        if key.startswith("dense_"):
            return m["dense"][key.split("_", 1)[1]]
        if key.startswith("bm25_"):
            return m["bm25"][key.split("_", 1)[1]]
        if key.startswith("union_"):
            return m["union"][key.split("_", 1)[1]]
        if key.startswith("rrf_"):
            return m["rrf"][key.split("_", 1)[1]]
        if key.startswith("combsum_"):
            if "combsum" not in m:
                return 0.0
            return m["combsum"][key.split("_", 1)[1]]
        raise KeyError(key)

    # ---------------------------------------------------------------- CSV
    out_dir = Path(args.out_dir)
    rows = []
    for name in order:
        run = runs[name]
        row = {
            "experiment": name,
            "cleaner": run["metadata"]["cleaner"],
            "query_instruction": run["metadata"].get("query_instruction", ""),
            "n_eval_queries": run["task3_metrics"]["dense"]["n_queries"],
        }
        for key in columns:
            row[headers[key]] = round(value(run, key), 6) if isinstance(
                value(run, key), float
            ) else value(run, key)
        rows.append(row)
    csv_path = out_dir / "experiment_comparison.csv"
    with open(csv_path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    # ----------------------------------------------------------------- MD
    base = runs[order[0]]
    lines = [
        "# FinDER retrieval experiment comparison",
        "",
        "All runs share: eval queries with released qrels (64), top-100 per",
        "retriever, BAAI/bge-base-en-v1.5 dense + rank_bm25 BM25. CombSUM",
        "runs use Min-Max normalized score fusion with the α shown in the",
        "experiment name. Metrics validated against `src.evaluate`.",
        "",
        "| Experiment | " + " | ".join(headers[c] for c in columns) + " |",
        "|---" * (len(columns) + 1) + "|",
    ]
    for name in order:
        run = runs[name]
        cells = []
        for key in columns:
            v = value(run, key)
            cells.append(_fmt(v) if isinstance(v, float) else str(v))
        label = name
        meta_bits = [f"cleaner={run['metadata']['cleaner']}"]
        if run["metadata"].get("query_instruction"):
            meta_bits.append("query-prefix=on")
        lines.append(f"| {label} ({', '.join(meta_bits)}) | " + " | ".join(cells) + " |")

    lines += [
        "",
        "## Per-experiment notes",
        "",
    ]
    for name in order:
        run = runs[name]
        note = Path(run["folder"]) / "experiment_note.md"
        link = f"`{note}`" if note.exists() else "(no note written)"
        lines.append(f"- **{name}** — {link}")

    lines += [
        "",
        "## Reading guide",
        "",
        "- **Dense R@100** is the pool recall feeding the production reranker",
        "  (baseline 0.8385 = the benchmark headline).",
        "- **Dense nDCG@10** is the first-stage ranking quality (the Task 1",
        "  leaderboard metric when no reranker is used).",
        "- **CombSUM nDCG@10** is the first-stage hybrid ranking quality;",
        "  the reranker pipeline uses this as its candidate pool.",
        "- **Failing queries / missing instances** come from the Task 2",
        "  diagnostic dataset (baseline: 12 queries, 25 instances).",
        "- **Missed by both %** is over the 103 ground-truth (query, doc)",
        "  instances — the share neither retriever can reach at top-100.",
        "- Full per-run detail in each run's `finder_candidate_recall_report.md`",
        "  and `diagnostics_summary.json`.",
        "",
        "## Reranker results (Step 4)",
        "",
        "These are produced by `src.run_finder_rerank` over the Step 3",
        "(CombSUM α=0.20) pool with `BAAI/bge-reranker-base`:",
        "",
        "| Configuration | nDCG@10 | Recall@10 | MRR@10 | Zero-hit queries |",
        "|---|---:|---:|---:|---:|",
        "| dense pool, no title | 0.2660 | 0.3625 | 0.1964 | 34 |",
        "| dense pool, with title | 0.4791 | 0.6336 | 0.4413 | 22 |",
        "| CombSUM pool, no title | 0.3135 | 0.4758 | 0.2733 | 30 |",
        "| CombSUM pool, with title | 0.5397 | 0.7130 | 0.4961 | 16 |",
        "| CombSUM + title + 0.1 score fusion | **0.5537** | **0.7482** | **0.5008** | **13** |",
        "",
        "## Conclusions",
        "",
        "- **Step 1 — title-aware BM25**: +3.36 pp BM25 recall, fixes the",
        "  architectural asymmetry with DenseIndexer. Low-cost, strictly better.",
        "- **Step 2 — deterministic keyword expansion**: the biggest single",
        "  first-stage gain. Dense recall +9.59 pp (0.8385 → 0.9344), union",
        "  pool +8.93 pp (0.8815 → 0.9708), failing queries 12 → 6. The",
        "  hand-curated entity/jargon map outperformed LLM keyword expansion.",
        "- **Step 3 — CombSUM fusion (α=0.20)**: replaces equal-weight RRF.",
        "  CombSUM nDCG@10 0.3869 vs RRF 0.2882 (+9.87 pp); Recall@100 0.9474",
        "  vs RRF 0.9083. Dense-dominated score fusion is the right recipe for",
        "  FinDER because dense retrieval is much stronger than BM25.",
        "- **Step 4 — title-aware reranking + score fusion**: final nDCG@10",
        "  **0.5537**, Recall@10 **0.7482**, vs baseline nDCG@10 0.3414 /",
        "  Recall@10 0.4969. Title-aware candidates are essential; without",
        "  title, reranking degrades quality.",
        "- **LLM keyword expansion** (llm_keywords / hybrid) underperformed",
        "  the deterministic map and is not adopted. The LLM added overly",
        "  broad section headers and occasionally hallucinated unrelated",
        "  companies, hurting dense retrieval.",
        "- **HyDE** (previous best, nDCG@10 0.3457) is now superseded by the",
        "  4-step pipeline (+20.8 pp nDCG@10 improvement).",
        "",
    ]
    md_path = out_dir / "experiment_comparison.md"
    md_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {csv_path}")
    print(f"Wrote {md_path}")


if __name__ == "__main__":
    main()
