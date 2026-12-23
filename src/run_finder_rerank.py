"""Rerank the FinDER candidate pool with title-aware cross-encoder scoring.

Reads a `raw_runs.json` produced by `src.run_finder_diagnostics` (which now
includes dense_scores and bm25_scores), builds a first-stage candidate pool
(dense, BM25, RRF, or CombSUM), and reranks the top-N candidates with a
cross-encoder. Optionally fuses the reranker score with the first-stage
score (a lightweight version of the 2nd-place validation gate: we report
both "rerank only" and "score fusion" so the better can be chosen per
configuration).

Usage:
    uv run python -m src.run_finder_rerank \
        --runs-dir results/finder_analysis/det_expansion_combsum_0.20 \
        --pool combsum --top-n 100 --rerank-top-k 10 \
        --include-title --fusion-weight 0.7
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from src.data_reader import load_dataset
from src.diagnostics.fusion import comb_sum_fuse, mm_normalize, rrf_fuse
from src.diagnostics.retrieval_runs import QueryRun, relevant_by_query
from src.evaluate import ndcg_at_k, recall_at_k
from src.retrieval.cleaning import get_cleaner
from src.retrieval.query_expansion import ENTITY_ALIASES, DeterministicExpander
from src.retrieval.reranking import get_reranker


def build_pool(
    run: QueryRun,
    pool: str,
    combsum_alpha: float = 0.20,
    splade_scores: dict[str, float] | None = None,
    drop_bm25: bool = False,
) -> list[tuple[str, float]]:
    """Return the first-stage candidate list as (doc_id, score) pairs.

    pool: "dense", "bm25", "rrf", or "combsum".
    """
    if pool == "dense":
        return [(cid, run.dense_scores.get(cid, 0.0)) for cid in run.dense_ids]
    if pool == "bm25":
        return [(cid, run.bm25_scores.get(cid, 0.0)) for cid in run.bm25_ids]
    if pool == "rrf":
        return rrf_fuse(
            {"dense": run.dense_ids, "bm25": run.bm25_ids}, top_k=len(run.dense_ids)
        )
    if pool == "combsum":
        if not run.dense_scores or not run.bm25_scores:
            raise ValueError("CombSUM pool requires scores in raw_runs.json")
        lists = {"dense": run.dense_scores, "bm25": run.bm25_scores}
        weights = {"dense": 1 - combsum_alpha, "bm25": combsum_alpha}
        if splade_scores:  # third retriever: the sparse weight is split, not raised
            lists["splade"] = splade_scores
            weights["bm25"] = weights["splade"] = combsum_alpha / 2
            if drop_bm25:  # dense + SPLADE only: SPLADE takes the whole sparse weight
                del lists["bm25"], weights["bm25"]
                weights["splade"] = combsum_alpha
        return comb_sum_fuse(lists, weights=weights, top_k=len(run.dense_ids))
    raise ValueError(f"Unknown pool '{pool}'")


def _build_ticker_detector():
    """Build regex -> canonical ticker map from ENTITY_ALIASES.

    Maps every alias key and every uppercase/non-trivial token in the
    synonym string back to the primary ticker. For example:
      "MSFT" -> "MSFT", "Microsoft" -> "MSFT",
      "GOOGL" -> "GOOGL", "Alphabet" -> "GOOGL", "Google" -> "GOOGL",
      "APPL" -> "AAPL", "Apple" -> "AAPL", "AAPL" -> "AAPL".
    """
    import re

    patterns: list[tuple[re.Pattern, str]] = []
    seen: set[tuple[str, str]] = set()

    def _add(pattern_str: str, ticker: str):
        # Avoid duplicates and shadowing: keep the longest pattern per ticker.
        key = (pattern_str.lower(), ticker)
        if key in seen:
            return
        seen.add(key)
        patterns.append((re.compile(rf"\b{re.escape(pattern_str)}\b", re.IGNORECASE), ticker))

    for alias, synonyms in ENTITY_ALIASES.items():
        # Primary ticker is the first uppercase token in the synonym string.
        primary = next((t for t in synonyms.split() if t.isupper()), alias)
        # Alias key itself (e.g. "BRK.A", "JnJ", "APPL").
        _add(alias, primary)
        # Tokens in synonym string that are not pure stopwords.
        for token in synonyms.split():
            if token.isupper():
                _add(token, primary)
            elif len(token) > 2 and not token.lower().startswith("inc"):
                # Company names like "Microsoft", "Alphabet", "Johnson".
                _add(token, primary)

    # Sort by pattern length descending so "Berkshire Hathaway" matches before "Hathaway".
    patterns.sort(key=lambda x: len(x[0].pattern), reverse=True)
    return patterns


_TICKER_DETECTOR = _build_ticker_detector()


def detect_target_tickers(query_text: str) -> list[str]:
    """Return the list of FinDER tickers/companies explicitly mentioned.

    Uses the same alias map as DeterministicExpander. A query like
    "Capex guidance Alphabet" returns ["GOOGL"] because "Alphabet" aliases
    to GOOGL. Multi-ticker queries (rare) can return more than one ticker.
    """
    found: list[str] = []
    seen: set[str] = set()
    for pattern, ticker in _TICKER_DETECTOR:
        if pattern.search(query_text):
            if ticker not in seen:
                seen.add(ticker)
                found.append(ticker)
    return found


def id_matches_ticker(doc_id: str, tickers: list[str]) -> bool:
    """True if the FinDER corpus id starts with any of the given tickers."""
    for t in tickers:
        if doc_id.startswith(t):
            return True
    return False


def run_rerank(
    runs: list[QueryRun],
    ds,
    pool: str,
    top_n: int,
    rerank_top_k: int,
    include_title: bool,
    fusion_weight: float,
    rerank_model: str,
    rerank_max_length: int,
    combsum_alpha: float = 0.20,
    expand_query: bool = False,
    table_normalize_text: bool = False,
    company_filter: bool = False,
    maxp_window: int = 0,
    maxp_stride: int = 256,
    auto_tickers: bool = False,
    splade_runs: dict[str, QueryRun] | None = None,
    entities: dict[str, list[str]] | None = None,
    alias_table: str | None = None,
    drop_bm25: bool = False,
) -> list[dict]:
    """Rerank every query's pool and return per-query rows."""
    reranker = get_reranker(
        "cross_encoder",
        model_name=rerank_model,
        max_length=rerank_max_length,
        maxp_window=maxp_window,
        maxp_stride=maxp_stride,
    )
    cleaner = get_cleaner("trim")
    table_cleaner = get_cleaner("table_normalize")
    expander = DeterministicExpander(cleaner=cleaner) if expand_query else None

    # Pre-build id -> text (with optional title/table normalization) for candidates.
    corpus_text_by_id = {}
    for doc in ds.corpus:
        text = cleaner.clean(doc.text)
        if table_normalize_text:
            text = table_cleaner.clean(text)
        if include_title:
            title = doc.metadata.get("title", "").strip()
            if title:
                # Apply table normalization to title as well if requested.
                if table_normalize_text:
                    title = table_cleaner.clean(title)
                text = f"{title}\n{text}"
        corpus_text_by_id[doc.id_] = text

    relevant_map = relevant_by_query(ds)
    matcher = None
    if auto_tickers or entities is not None:  # ticker detection from the mined alias table, not ENTITY_ALIASES
        from src.retrieval.auto_expansion import load_auto_expander

        if alias_table:
            from src.retrieval.auto_expansion import AliasMatcher

            matcher = AliasMatcher(json.loads(Path(alias_table).read_text()))
        else:
            matcher = load_auto_expander("auto_alias").matcher

    rows: list[dict] = []
    for run in runs:
        rel = relevant_map.get(run.query_id, set())
        if not rel:
            continue

        first_stage = build_pool(
            run,
            pool,
            combsum_alpha=combsum_alpha,
            splade_scores=splade_runs[run.query_id].bm25_scores if splade_runs else None,
            drop_bm25=drop_bm25,
        )[:top_n]
        pool_ids = [cid for cid, _ in first_stage]
        first_stage_score_by_id = {cid: score for cid, score in first_stage}

        # FinDER-specific company/ticker filtering: keep only candidates whose
        # id matches a ticker explicitly mentioned in the query.
        if company_filter:
            if entities is not None:  # NER-detected names -> tickers via the alias table
                target_tickers = list(
                    dict.fromkeys(t for e in entities.get(run.query_text, []) for t in matcher.match(e))
                ) or matcher.match(run.query_text, fuzzy=False)  # NER found nothing: exact aliases in the raw query
            else:
                target_tickers = (
                    matcher.match(run.query_text) if matcher else detect_target_tickers(run.query_text)
                )
            if target_tickers:
                filtered = [
                    cid for cid in pool_ids if id_matches_ticker(cid, target_tickers)
                ]
                # Fall back to the full pool if filtering empties it (safety).
                if filtered:
                    pool_ids = filtered

        candidates = [(cid, corpus_text_by_id[cid]) for cid in pool_ids]

        # Rerank with expanded query if requested, else raw query.
        rerank_query = (
            expander.expand(run.query_text) if expander else run.query_text
        )
        reranked = reranker.rerank(rerank_query, candidates, top_k=rerank_top_k)
        rerank_ids = [cid for cid, _ in reranked]
        rerank_score_by_id = {cid: score for cid, score in reranked}

        # Score fusion: rerank score dominates, first-stage score breaks ties
        # and retains strong first-stage hits the reranker undervalues.
        if fusion_weight > 0 and first_stage_score_by_id:
            fs_norm = mm_normalize(first_stage_score_by_id)
            rr_norm = mm_normalize(rerank_score_by_id)
            fused: dict[str, float] = {}
            for cid in pool_ids:
                rr = rr_norm.get(cid, 0.0)
                fs = fs_norm.get(cid, 0.0)
                fused[cid] = (1 - fusion_weight) * rr + fusion_weight * fs
            fused_ids = sorted(fused, key=lambda c: (-fused[c], c))[:rerank_top_k]
        else:
            fused_ids = rerank_ids

        # Validation gate: per-query oracle that keeps the better of first-stage
        # and fused using the released qrels. This is an upper-bound technique
        # (labels are required); it shows how much a perfect reranker-selection
        # gate could recover. A real submission would use a held-out validation
        # split or confidence heuristic instead.
        fs_ndcg = ndcg_at_k([cid for cid, _ in first_stage][:rerank_top_k], rel, k=10)
        fused_ndcg = ndcg_at_k(fused_ids, rel, k=10)
        gated_ids = fused_ids if fused_ndcg >= fs_ndcg else [cid for cid, _ in first_stage][:rerank_top_k]

        for config, retrieved in (
            ("first_stage", [cid for cid, _ in first_stage][:rerank_top_k]),
            ("rerank", rerank_ids),
            ("fused", fused_ids),
            ("gated", gated_ids),
        ):
            first_relevant_rank = next(
                (r for r, cid in enumerate(retrieved, start=1) if cid in rel), None
            )
            rows.append(
                {
                    "query_id": run.query_id,
                    "query_text": run.query_text,
                    "config": config,
                    "n_relevant": len(rel),
                    "hits@10": sum(1 for cid in retrieved if cid in rel),
                    "ndcg@10": ndcg_at_k(retrieved, rel, k=10),
                    "recall@10": recall_at_k(retrieved, rel, k=10),
                    "mrr@10": 1.0 / first_relevant_rank if first_relevant_rank else 0.0,
                    "first_relevant_rank": first_relevant_rank,
                    "retrieved@10": " ".join(retrieved),
                }
            )
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Rerank FinDER candidate pool.")
    parser.add_argument(
        "--dataset",
        default="finder",
        choices=["finder", "finqabench", "financebench"],
        help="dataset to rerank",
    )
    parser.add_argument(
        "--runs-dir",
        default="results/finder_analysis/det_expansion_combsum_0.20",
        help="folder containing raw_runs.json from run_finder_diagnostics",
    )
    parser.add_argument(
        "--pool",
        default="combsum",
        choices=["dense", "bm25", "rrf", "combsum"],
        help="first-stage pool to rerank",
    )
    parser.add_argument("--top-n", type=int, default=100, help="pool size fed to reranker")
    parser.add_argument("--rerank-top-k", type=int, default=10, help="top-k after reranking")
    parser.add_argument(
        "--include-title",
        action="store_true",
        help="prepend metadata['title'] to reranker candidate text",
    )
    parser.add_argument(
        "--fusion-weight",
        type=float,
        default=0.0,
        help="weight of first-stage score in fused ranking (0 = reranker only)",
    )
    parser.add_argument("--rerank-model", default="BAAI/bge-reranker-base")
    parser.add_argument(
        "--rerank-max-length",
        type=int,
        default=512,
        help="cross-encoder max sequence length",
    )
    parser.add_argument(
        "--expand-query",
        action="store_true",
        help="pass deterministic keyword-expanded query to reranker",
    )
    parser.add_argument(
        "--table-normalize-text",
        action="store_true",
        help="clean markdown table separators (#/|) from candidate text before reranking",
    )
    parser.add_argument(
        "--company-filter",
        action="store_true",
        help="FinDER-only: filter candidates to query-matching ticker prefix",
    )
    parser.add_argument(
        "--splade-runs-dir",
        help="run dir of a SPLADE retrieval; its scores join dense+BM25 as a third CombSUM retriever",
    )
    parser.add_argument("--alias-table", help="alias table JSON (ticker -> names) for the filter; default: LLM table")
    parser.add_argument("--drop-bm25", action="store_true", help="with --splade-runs-dir: dense + SPLADE only")
    parser.add_argument(
        "--entities-json",
        help="{query_text: [entity strings]} from an NER model; replaces regex ticker detection in the company filter",
    )
    parser.add_argument(
        "--auto-tickers",
        action="store_true",
        help="company filter detects tickers via the auto alias table (not ENTITY_ALIASES)",
    )
    parser.add_argument(
        "--maxp-window",
        type=int,
        default=0,
        help="enable MaxP sliding-window reranking with this window size (0 = off)",
    )
    parser.add_argument(
        "--maxp-stride",
        type=int,
        default=256,
        help="token stride between MaxP windows",
    )
    parser.add_argument("--combsum-alpha", type=float, default=0.20)
    parser.add_argument("--out-dir", default="results/finder_analysis/rerank")
    args = parser.parse_args()

    runs_dir = Path(args.runs_dir)
    cache = runs_dir / "raw_runs.json"
    if not cache.exists():
        raise FileNotFoundError(f"{cache} not found — run run_finder_diagnostics first")
    cached = json.loads(cache.read_text())
    runs = [QueryRun(**r) for r in cached["runs"]]
    ds = load_dataset(args.dataset)
    splade_runs = None
    if args.splade_runs_dir:
        other = json.loads((Path(args.splade_runs_dir) / "raw_runs.json").read_text())
        splade_runs = {r["query_id"]: QueryRun(**r) for r in other["runs"]}
    entities = json.loads(Path(args.entities_json).read_text()) if args.entities_json else None

    rows = run_rerank(
        runs=runs,
        ds=ds,
        pool=args.pool,
        top_n=args.top_n,
        rerank_top_k=args.rerank_top_k,
        include_title=args.include_title,
        fusion_weight=args.fusion_weight,
        rerank_model=args.rerank_model,
        rerank_max_length=args.rerank_max_length,
        combsum_alpha=args.combsum_alpha,
        expand_query=args.expand_query,
        table_normalize_text=args.table_normalize_text,
        company_filter=args.company_filter,
        maxp_window=args.maxp_window,
        maxp_stride=args.maxp_stride,
        auto_tickers=args.auto_tickers,
        splade_runs=splade_runs,
        entities=entities,
        alias_table=args.alias_table,
        drop_bm25=args.drop_bm25,
    )

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    per_query = pd.DataFrame(rows)
    per_query.to_csv(out_dir / "per_query.csv", index=False)

    # Aggregate by config.
    aggregate = {}
    for config in ("first_stage", "rerank", "fused", "gated"):
        sub = per_query[per_query["config"] == config]
        if sub.empty:
            continue
        aggregate[config] = {
            "n_queries": len(sub),
            "ndcg@10": sub["ndcg@10"].mean(),
            "recall@10": sub["recall@10"].mean(),
            "mrr@10": sub["mrr@10"].mean(),
            "n_zero_hit_queries": int((sub["hits@10"] == 0).sum()),
        }

    summary = {
        "dataset": args.dataset,
        "runs_dir": str(runs_dir),
        "pool": args.pool,
        "top_n": args.top_n,
        "rerank_top_k": args.rerank_top_k,
        "include_title": args.include_title,
        "fusion_weight": args.fusion_weight,
        "rerank_model": args.rerank_model,
        "expand_query": args.expand_query,
        "table_normalize_text": args.table_normalize_text,
        "company_filter": args.company_filter,
        "maxp_window": args.maxp_window,
        "maxp_stride": args.maxp_stride,
        "aggregate": aggregate,
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))

    print(f"Dataset: {args.dataset}, pool: {args.pool}, include_title={args.include_title}, "
          f"expand_query={args.expand_query}, table_normalize={args.table_normalize_text}, "
          f"company_filter={args.company_filter}, maxp_window={args.maxp_window}, "
          f"fusion_weight={args.fusion_weight}")
    for config, agg in aggregate.items():
        print(f"  {config}: nDCG@10={agg['ndcg@10']:.4f} Recall@10={agg['recall@10']:.4f} "
              f"MRR@10={agg['mrr@10']:.4f} zero-hit={agg['n_zero_hit_queries']}")
    print(f"Wrote {out_dir / 'per_query.csv'}")
    print(f"Wrote {out_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
