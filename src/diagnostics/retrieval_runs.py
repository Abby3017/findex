"""First-stage retrieval runs for the FinDER diagnostics.

Runs top-100 dense (BGE) and top-100 BM25 retrieval for every *evaluable*
query (i.e. queries with at least one released qrels label) against the
exact production configuration:

  - dense: BAAI/bge-base-en-v1.5, cleaner "trim", persisted at indexes/finder
  - bm25:  rank_bm25 KeywordIndexer, cleaner "trim", persisted at
           indexes/finder_keyword

Indexes are loaded from disk when present (the artifacts that produced the
0.839 pool-recall baseline) and built+persisted otherwise, mirroring
src.run_baseline / src.run_benchmark conventions.

The runs are cached to JSON so downstream experiments can reuse them
without re-embedding the corpus.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, field
from pathlib import Path

from src.data_reader import DATASETS, DATA_DIR, Dataset, load_dataset
from src.retrieval.cleaning import get_cleaner
from src.retrieval.indexing import (
    SPLADE_MODEL,
    BaseIndexer,
    DenseIndexer,
    KeywordIndexer,
    SpladeIndexer,
)

# Production configuration (unchanged, per task constraints).
DENSE_MODEL = "BAAI/bge-base-en-v1.5"
CLEANER = "trim"
TOP_K = 100


@dataclass
class QueryRun:
    """Top-k results of both first-stage retrievers for one query.

    Score dicts are optional for backward compatibility with older caches;
    they are required for score-based fusion (e.g. CombSUM). Each dict maps
    doc_id to the retriever's raw score.
    """

    query_id: str
    query_text: str
    dense_ids: list[str]  # doc ids in dense rank order (rank i+1)
    bm25_ids: list[str]  # doc ids in BM25 rank order (rank i+1)
    dense_scores: dict[str, float] = field(default_factory=dict)
    bm25_scores: dict[str, float] = field(default_factory=dict)


def relevant_by_query(ds: Dataset) -> dict[str, set[str]]:
    """query_id -> set of ground-truth relevant corpus ids (score >= 1).

    Queries without any released label are NOT mapped here; callers must
    report them explicitly instead of silently treating their documents as
    non-relevant.
    """
    return (
        ds.qrels[ds.qrels["score"] >= 1]
        .groupby("query_id")["corpus_id"]
        .apply(set)
        .to_dict()
    )


def dataset_fingerprint(name: str, data_dir: Path = DATA_DIR) -> dict:
    """Stable fingerprint (sha256, size, line count) of a dataset's files.

    Used to record exact dataset versions in every diagnostics output,
    since data/ is gitignored raw Kaggle data with no version tag.
    """
    files = {}
    for key, rel in DATASETS[name].items():
        path = Path(data_dir) / rel
        digest = hashlib.sha256()
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        files[key] = {
            "path": rel,
            "sha256": digest.hexdigest(),
            "bytes": path.stat().st_size,
        }
    return files


def _load_or_build(
    indexer: BaseIndexer, index_dir: Path, marker: str, corpus
) -> None:
    if (index_dir / marker).exists():
        indexer.load(index_dir)
    else:
        index_dir.mkdir(parents=True, exist_ok=True)
        indexer.build(corpus, persist_dir=index_dir)


def run_retrieval(
    dataset_name: str = "finder",
    top_k: int = TOP_K,
    dense_index_dir: str | Path = "indexes/finder",
    bm25_index_dir: str | Path = "indexes/finder_keyword",
    cache_path: str | Path | None = None,
    cleaner_name: str = CLEANER,
    query_instruction: str = "",
    retriever: str = "dense",
    hyde_model: str = "openai/gpt-4o-mini",
    expander_name: str = "identity",
    expansion_cache_path: str | Path | None = None,
    bm25_include_title: bool = False,
    top_k_pool: int | None = None,
    sparse: str = "bm25",
    sparse_model: str = SPLADE_MODEL,
    reverse_tickers: bool = False,
) -> tuple[list[QueryRun], dict]:
    """Retrieve top-k dense + BM25 results for every evaluable query.

    Args:
        dataset_name: dataset key in src.data_reader.DATASETS.
        top_k: candidates per retriever per query (task: 100).
        dense_index_dir / bm25_index_dir: persisted index locations.
        cache_path: if set and existing, runs are loaded from this JSON
            instead of re-retrieving; if set and missing, runs are written
            to it after retrieval (reuse for future experiments).
        cleaner_name: text normalization applied to BOTH documents and
            queries ("trim" reproduces the production baseline;
            "collapse_whitespace" flattens markdown tables;
            "table_normalize" strips markdown table separators;
            "lemmatize" reduces words to root form).
        query_instruction: BGE query-side prefix (dense retrieval only;
            documents and the cross-encoder reranker never get a prefix).
        retriever: "dense" (baseline) or "hyde". For "hyde", an LLM
            generates a hypothetical 10-K passage per query; the dense
            ranking is the equal-weight RRF fusion of the hypothetical-passage
            ranking and the original-query ranking (the include_original
            mitigation from the HyDE plan). BM25 always sees the original
            query. The production index is reused (nothing re-embedded).
        hyde_model: OpenRouter model id for hypothetical doc generation.
        expander_name: "identity", "deterministic", "llm_keywords", or
            "hybrid". Expands the raw query with synonyms / 10-K terms before
            passing it to both dense and BM25 retrievers.
        expansion_cache_path: cache file for LLM-based expansion
            ("llm_keywords" / "hybrid").
        bm25_include_title: whether the BM25 index was built with title
            metadata prepended to each chunk.
        top_k_pool: retrieve this many candidates per retriever before any
            fusion/truncation (default = top_k). Larger pools (e.g. 500)
            improve fusion and reranker headroom, following the 2nd-place
            solution.
        sparse: "bm25" (KeywordIndexer) or "splade" (SpladeIndexer, always
            title + text). The sparse results still land in bm25_ids /
            bm25_scores so every downstream consumer works unchanged.
        sparse_model: HuggingFace id of the SPLADE model (sparse="splade" only).
        reverse_tickers: deterministic expander also appends the ticker when
            the query names the company (e.g. "Coupang" -> "CPNG").

    Returns:
        (runs, metadata) where metadata records retrieval parameters, model
        names and dataset fingerprint for reproducibility.
    """
    ds = load_dataset(dataset_name)
    relevant = relevant_by_query(ds)
    cleaner = get_cleaner(cleaner_name)

    metadata = {
        "dataset": dataset_name,
        "dense_model": DENSE_MODEL,
        "bm25_implementation": "rank_bm25.BM25Okapi",
        "cleaner": cleaner_name,
        "query_cleaning": f"same cleaner ({cleaner_name}) applied to query text",
        "query_instruction": query_instruction,
    }
    if retriever == "hyde":
        # Only added for hyde runs so existing dense-run caches stay valid.
        metadata["retriever"] = "hyde"
        metadata["hyde"] = {
            "llm_model": hyde_model,
            "api_base": "https://openrouter.ai/api/v1",
            "prompt": "DEFAULT_FINDE_HYDE_PROMPT (10-K filing style)",
            "fusion": "equal-weight RRF k=60 over {hyde, original-query} top-100",
            "docs_cache": (
                str(Path(cache_path).parent / "hyde_docs.json")
                if cache_path
                else None
            ),
        }
    metadata["top_k_per_retriever"] = top_k
    metadata["top_k_pool"] = top_k_pool or top_k
    metadata["dense_index_dir"] = str(dense_index_dir)
    metadata["bm25_index_dir"] = str(bm25_index_dir)
    metadata["bm25_include_title"] = bm25_include_title
    metadata["expander"] = expander_name
    # Only added when non-default so existing caches stay valid.
    if sparse != "bm25":
        metadata["sparse"] = sparse
        metadata["sparse_model"] = sparse_model
    if reverse_tickers:
        metadata["reverse_tickers"] = True
    metadata["dataset_fingerprint"] = dataset_fingerprint(dataset_name)

    if cache_path is not None and Path(cache_path).exists():
        cached = json.loads(Path(cache_path).read_text())
        if cached["metadata"] != metadata:
            raise RuntimeError(
                "Cache metadata mismatch — delete the cache file or keep "
                "the same retrieval configuration: "
                f"{cache_path}"
            )
        return (
            [QueryRun(**r) for r in cached["runs"]],
            cached["metadata"],
        )

    dense = DenseIndexer(
        model_name=DENSE_MODEL, cleaner=cleaner, query_instruction=query_instruction
    )
    _load_or_build(dense, Path(dense_index_dir), "default__vector_store.json", ds.corpus)
    if sparse == "splade":
        bm25 = SpladeIndexer(model_name=sparse_model, cleaner=cleaner)
        _load_or_build(bm25, Path(bm25_index_dir), "splade_index.json", ds.corpus)
    else:
        bm25 = KeywordIndexer(cleaner=cleaner, include_title=bm25_include_title)
        _load_or_build(bm25, Path(bm25_index_dir), "keyword_index.json", ds.corpus)

    expander = None
    if expander_name != "identity":
        from src.retrieval.query_expansion import get_expander

        if expander_name in ("llm_keywords", "hybrid"):
            from src.retrieval.hyde import build_openrouter_llm

            llm = build_openrouter_llm(model=hyde_model)
            expander = get_expander(
                expander_name,
                cleaner=cleaner,
                llm=llm,
                cache_path=expansion_cache_path,
            )
            metadata["expansion_cache"] = str(expansion_cache_path) if expansion_cache_path else None
        else:
            expander = get_expander(expander_name, cleaner=cleaner, reverse_tickers=reverse_tickers)

    hyde_gen = None
    if retriever == "hyde":
        from src.diagnostics.fusion import rrf_fuse  # local: dense-only runs stay import-light
        from src.retrieval.hyde import HyDEGenerator, build_openrouter_llm

        hyde_gen = HyDEGenerator(
            llm=build_openrouter_llm(model=hyde_model),
            cleaner=cleaner,
            cache_path=(
                Path(cache_path).parent / "hyde_docs.json" if cache_path else None
            ),
        )

    pool_k = top_k_pool or top_k
    runs: list[QueryRun] = []
    # Evaluable queries only; the count of unlabelled queries is surfaced by
    # the caller so nothing is silently dropped.
    for query in ds.queries:
        if query.id_ not in relevant:
            continue
        query_input = (
            expander.expand(query.text, query_id=query.id_)
            if expander is not None
            else cleaner.clean(query.text)
        )
        if retriever == "hyde":
            # Hypothetical passage ranking fused with the original-query
            # ranking (equal-weight RRF) — the include_original mitigation:
            # a misleading hypothetical doc cannot evict query-only hits.
            hypothetical = hyde_gen.generate(query.id_, query_input)
            hyde_hits = [cid for cid, _ in dense.retrieve(hypothetical, top_k=pool_k)]
            query_hits = [cid for cid, _ in dense.retrieve(query_input, top_k=pool_k)]
            fused = rrf_fuse(
                {"hyde": hyde_hits, "query": query_hits}, top_k=top_k
            )
            dense_ids = [cid for cid, _ in fused]
            dense_scores: dict[str, float] = {}
        else:
            dense_results = dense.retrieve(query_input, top_k=pool_k)
            dense_ids = [cid for cid, _ in dense_results[:top_k]]
            dense_scores = {cid: score for cid, score in dense_results}
        bm25_results = bm25.retrieve(query_input, top_k=pool_k)
        bm25_ids = [cid for cid, _ in bm25_results[:top_k]]
        bm25_scores = {cid: score for cid, score in bm25_results}
        runs.append(
            QueryRun(
                query_id=query.id_,
                query_text=query.text,
                dense_ids=dense_ids,
                bm25_ids=bm25_ids,
                dense_scores=dense_scores,
                bm25_scores=bm25_scores,
            )
        )

    if cache_path is not None:
        Path(cache_path).parent.mkdir(parents=True, exist_ok=True)
        Path(cache_path).write_text(
            json.dumps({"metadata": metadata, "runs": [asdict(r) for r in runs]})
        )
    return runs, metadata
