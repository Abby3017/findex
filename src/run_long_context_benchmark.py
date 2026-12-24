"""Long-context benchmark: bge-m3 @ 2048 + bge-reranker-v2-m3 vs the 512 models.

Runs a (dense x rerank) experiment matrix over the 7 datasets and writes every
artifact under ``--artifacts-root`` (on Colab: a Google Drive folder) so a cut
session loses little and results can be analysed afterwards on any machine.

Dense configs (first stage, top-100, all labelled queries):
    D0 bge-base-en-v1.5 @512   baseline
    D1 bge-m3 @512             model effect
    D2 bge-m3 @2048            context effect
Rerank configs (on the best dense run per dataset, sampled labelled queries):
    R0 none | R1 bge-reranker-base @512 | R2 same + MaxP 448/224
    R3 bge-reranker-v2-m3 @512 | R4 bge-reranker-v2-m3 @2048

Artifacts (``<artifacts-root>/``):
    indexes/<dataset>__dense__<model>__L<len>__<cleaner>/   embeddings.npy (fp16)
    rerank_cache/*.jsonl            pair scores, never recomputed
    <out-dir>/benchmark.json        aggregate metrics per (dataset, dense, rerank)
    <out-dir>/per_query.csv         merged per-query rows (shards in per_query/)
    <out-dir>/raw_runs/             first-stage top-100 per query (resume source)
    <out-dir>/cost.json             build time, docs/s, latency p50/p95, memory
    <out-dir>/env.json              GPU, library versions, git SHA, fingerprints
    <out-dir>/report.md             tables: aggregate, length buckets, failure
                                    budget, pool-recall curve, bootstrap CIs

Usage (see docs/colab_runner.md for the Colab walkthrough):
    uv run python -m src.run_long_context_benchmark --calibrate --device cuda --fp16
    uv run python -m src.run_long_context_benchmark --device cuda --fp16 \\
        --embed-batch-size 16 --rerank-batch-size 8 --resume --max-minutes 55 \\
        --artifacts-root /content/drive/MyDrive/findex_runs
    uv run python -m src.run_long_context_benchmark --report-only \\
        --artifacts-root ~/Downloads/findex_runs
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from nltk.metrics.distance import edit_distance

from src.data_reader import DATA_DIR, DATASETS, Dataset, load_dataset
from src.diagnostics.retrieval_runs import relevant_by_query
from src.diagnostics.fusion import comb_sum_fuse, mm_normalize
from src.evaluate import bootstrap_ci, ndcg_at_k, recall_at_k
from src.retrieval.auto_expansion import AliasMatcher
from src.retrieval.cleaning import get_cleaner
from src.retrieval.indexing import (
    CACHE_FOLDER, DenseIndexer, KeywordIndexer, SpladeIndexer, index_dir_for, resolve_device,
)
from src.retrieval.query_expansion import DeterministicExpander
from src.retrieval.reranking import CrossEncoderReranker
from src.run_finder_rerank import detect_target_tickers, id_matches_ticker

# --------------------------------------------------------------------------- #
# Experiment matrix
# --------------------------------------------------------------------------- #
DENSE_CONFIGS: dict[str, dict] = {
    "D0": {"model": "BAAI/bge-base-en-v1.5", "max_length": 512},
    "D1": {"model": "BAAI/bge-m3", "max_length": 512},
    "D2": {"model": "BAAI/bge-m3", "max_length": 2048},
}
RERANK_CONFIGS: dict[str, dict | None] = {
    "R0": None,
    "R1": {"model": "BAAI/bge-reranker-base", "max_length": 512, "maxp_window": 0},
    "R2": {"model": "BAAI/bge-reranker-base", "max_length": 512, "maxp_window": 448, "maxp_stride": 224},
    "R3": {"model": "BAAI/bge-reranker-v2-m3", "max_length": 512, "maxp_window": 0},
    "R4": {"model": "BAAI/bge-reranker-v2-m3", "max_length": 2048, "maxp_window": 0},
}
# Small -> large so a failure surfaces early.
DATASET_ORDER = ["finqabench", "financebench", "tatqa", "convfinqa", "finqa", "finder", "multiheirtt"]
POOL_K = 100
POOL_DEPTHS = (10, 20, 30, 50, 100)
LENGTH_BUCKETS = [("<=512", 0, 512), ("513-1024", 513, 1024), ("1025-2048", 1025, 2048), (">2048", 2049, 10**9)]
# --finder-context (FinDER only): hybrid stage 1 + title-aware rerank (docs 04/05 recipe).
CTX_SUFFIX = "+ctx"  # dense id of the context-aware rows, e.g. finder|D2+ctx|R4
# --finder-general: same recipe without the hand dictionary or corpus-id filter (doc 04 section 8).
GEN_SUFFIX = "+gen"
# --unified: one setup for all 7 datasets (LLM keywords, hybrid search, year filter, title-aware rerank).
UNI_SUFFIX = "+uni"
UNI_SPLADE_SUFFIX = "+uni_splade"  # --sparse splade: SPLADE in place of BM25, the rest identical
UNI_SUFFIXES = (UNI_SUFFIX, UNI_SPLADE_SUFFIX)
SPLADE = "naver/splade-cocondenser-ensembledistil"  # reads 512 tokens at most
UNI_KEYWORDS = Path(__file__).resolve().parents[1] / "analysis" / "artifacts" / "unified" / "query_keywords.json"
YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d\d(?!\d)")
WORD_RE = re.compile(r"[a-z][a-z.&]{3,}")
GEN_ASSETS = Path(__file__).resolve().parents[1] / "analysis" / "artifacts" / "finder_general"
CTX_ALPHA = 0.20     # BM25 weight in min-max CombSUM (fixed, no sweep)
CTX_BETA = 0.10      # weight of the stage-1 score in the final blend
TOKENIZER_MODEL = "BAAI/bge-m3"  # length statistics use one tokenizer for every config


class BudgetExceeded(Exception):
    """Raised when --max-minutes is reached; the run stops at a safe point."""


@dataclass
class Deadline:
    end: float | None

    def check(self) -> None:
        if self.end is not None and time.time() >= self.end:
            raise BudgetExceeded


# --------------------------------------------------------------------------- #
# Small utilities
# --------------------------------------------------------------------------- #
def _load_json(path: Path, default):
    return json.loads(path.read_text()) if path.exists() else default


def _write_json(path: Path, obj) -> None:
    """Atomic-ish write: Drive can be cut mid-write, so rename a temp file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2))
    tmp.replace(path)


def _percentile(values: list[float], q: float) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def _dir_size(path: Path) -> int:
    return sum(f.stat().st_size for f in path.rglob("*") if f.is_file())


def _git_sha() -> str | None:
    try:
        return subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True,
            cwd=Path(__file__).resolve().parents[1],
        ).stdout.strip()
    except Exception:
        return None


def dataset_fingerprint(ds: Dataset) -> str:
    """Hash of (corpus ids, text lengths, qrels size): proves the Colab data
    copy is identical to the local one."""
    h = hashlib.sha1()
    for d in sorted(ds.corpus, key=lambda d: d.id_):
        h.update(f"{d.id_}:{len(d.text)};".encode())
    h.update(f"qrels:{len(ds.qrels)}".encode())
    return h.hexdigest()[:16]


def length_bucket(n_tokens: int | None) -> str | None:
    if n_tokens is None:
        return None
    return next(name for name, lo, hi in LENGTH_BUCKETS if lo <= n_tokens <= hi)


def gpu_peak_gb(reset: bool = False) -> float | None:
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        if reset:
            torch.cuda.reset_peak_memory_stats()
            return 0.0
        return round(torch.cuda.max_memory_allocated() / 1e9, 2)
    except Exception:
        return None


def write_env(out_dir: Path, args: argparse.Namespace, fingerprints: dict[str, str]) -> None:
    import platform

    import sentence_transformers
    import torch
    import transformers

    env = _load_json(out_dir / "env.json", {})
    env.update(
        {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "sentence_transformers": sentence_transformers.__version__,
            "transformers": transformers.__version__,
            "git_sha": _git_sha(),
            "device": resolve_device(args.device),
            "fp16": args.fp16,
            "embed_batch_size": args.embed_batch_size,
            "rerank_batch_size": args.rerank_batch_size,
            "rerank_depth": args.rerank_depth,
            "rerank_sample": args.rerank_sample,
            "seed": args.seed,
            "cleaner": args.cleaner,
        }
    )
    env.setdefault("dataset_fingerprints", {}).update(fingerprints)
    _write_json(out_dir / "env.json", env)


# --------------------------------------------------------------------------- #
# Rerank score cache
# --------------------------------------------------------------------------- #
class ScoreCache:
    """Append-only (dataset, query, doc) -> score cache for one reranker config.

    One JSONL file per (model, max_length, maxp, cleaner). A pair is never
    scored twice across configs or reruns; appends are batched for slow Drive I/O.
    """

    def __init__(self, root: Path, rcfg: dict, cleaner: str, tag: str = "") -> None:
        slug = rcfg["model"].split("/")[-1]
        # tag separates inputs that differ from plain text (e.g. "title" = title\ntext candidates).
        name = f"{slug}__L{rcfg['max_length']}__mp{rcfg.get('maxp_window', 0)}__{cleaner}"
        name += (f"__{tag}" if tag else "") + ".jsonl"
        self.path = root / name
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.scores: dict[tuple[str, str, str], float] = {}
        self._pending: list[str] = []
        if self.path.exists():
            for line in self.path.read_text().splitlines():
                if not line.strip():
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue  # torn last line from a cut session
                self.scores[(r["d"], r["q"], r["c"])] = r["s"]

    def put(self, ds: str, qid: str, cid: str, score: float) -> None:
        self.scores[(ds, qid, cid)] = score
        self._pending.append(json.dumps({"d": ds, "q": qid, "c": cid, "s": score}))

    def flush(self) -> None:
        if self._pending:
            with self.path.open("a") as f:
                f.write("\n".join(self._pending) + "\n")
            self._pending.clear()


# --------------------------------------------------------------------------- #
# FinDER context-aware pure logic (unit-tested without models)
# --------------------------------------------------------------------------- #
def fuse_stage1(dense_hits: list, bm25_hits: list, alpha: float = CTX_ALPHA,
                top_k: int = POOL_K) -> list[tuple[str, float]]:
    """Min-max CombSUM of dense and title-aware BM25 hits: (1-alpha)*dense + alpha*bm25."""
    return comb_sum_fuse({"dense": dict(dense_hits), "bm25": dict(bm25_hits)},
                         weights={"dense": 1 - alpha, "bm25": alpha}, top_k=top_k)


def filter_pool(pool: list[str], query_text: str) -> list[str]:
    """Keep candidates whose id matches a ticker named in the RAW query (else the whole pool)."""
    tickers = detect_target_tickers(query_text)
    kept = [c for c in pool if id_matches_ticker(c, tickers)] if tickers else []
    return kept or pool


def tag_companies(corpus: list, matcher: AliasMatcher) -> dict[str, set[str]]:
    """doc id -> companies named in its title. The id itself is never read."""
    by_title = {t: set(matcher.match(t, fuzzy=False)) for t in {d.metadata.get("title", "") for d in corpus}}
    return {d.id_: by_title[d.metadata.get("title", "")] for d in corpus}


def corpus_words(corpus: list) -> set[str]:
    return {w.strip(".") for d in corpus
            for w in WORD_RE.findall(f"{d.metadata.get('title', '')} {d.text}".lower())}


def typo_companies(query_text: str, matcher: AliasMatcher, known_words: set[str]) -> set[str]:
    """Companies whose one-word name is a likely misspelling away ("appl" -> AAPL).

    Words found in the corpus are real words, not typos: without that check "what"
    matches the Amazon brand "woot". Up to 5 letters may have 1 error, longer words 2.
    """
    found = set()
    for w in (w.strip(".") for w in WORD_RE.findall(query_text.lower())):
        if w in known_words:
            continue
        dist, form = min(((edit_distance(w, f), f) for f in matcher.fuzzy_forms), default=(99, ""))
        if dist <= (1 if len(w) <= 5 else 2):
            found.add(matcher.forms[form])
    return found


def query_companies(query_text: str, entities: list[str], matcher: AliasMatcher,
                    known_words: set[str]) -> set[str]:
    """Exact aliases in the GLiNER entities; else in the raw query; else likely typos."""
    return ({t for e in entities for t in matcher.match(e, fuzzy=False)}
            or set(matcher.match(query_text, fuzzy=False))
            or typo_companies(query_text, matcher, known_words))


def filter_hits(hits: list, tags: dict[str, set[str]], companies: set[str]) -> list:
    """Hits tagged with one of `companies`; all hits if `companies` is empty."""
    return [h for h in hits if tags[h[0]] & companies] if companies else hits


def corpus_years(corpus: list) -> dict[str, set[str]]:
    return {d.id_: set(YEAR_RE.findall(f"{d.metadata.get('title', '')} {d.text}")) for d in corpus}


def filter_years(hits: list, years: dict[str, set[str]], query_text: str) -> list:
    """Drop hits that mention only OTHER years than the query's; a hit with no year stays."""
    asked = set(YEAR_RE.findall(query_text))
    return [h for h in hits if not years[h[0]] or years[h[0]] & asked] if asked else hits


def blend_rank(pool: list[str], stage1: dict[str, float], rerank: dict[str, float],
               beta: float = CTX_BETA) -> list[str]:
    """(1-beta)*mm(reranker) + beta*mm(stage-1). Stage-1 is normalised over the full
    pool (as in run_finder_rerank), the reranker over the candidates it scored."""
    fs, rr = mm_normalize(stage1), mm_normalize({c: rerank[c] for c in pool})
    fused = {c: (1 - beta) * rr[c] + beta * fs.get(c, 0.0) for c in pool}
    return sorted(pool, key=lambda c: (-fused[c], c))


# --------------------------------------------------------------------------- #
# Row building / aggregation
# --------------------------------------------------------------------------- #
def make_row(
    ds_name: str, dense_id: str, rerank_id: str, qid: str, retrieved: list[str],
    relevant: set[str], pool: list[str], rel_tokens: dict[str, int], eval_k: int,
) -> dict:
    first_rank = next((r for r, c in enumerate(retrieved[:eval_k], 1) if c in relevant), None)
    pool_rank = next((r for r, c in enumerate(pool, 1) if c in relevant), None)
    tok = [rel_tokens[c] for c in relevant if c in rel_tokens]
    tok_max = max(tok) if tok else None
    row = {
        "dataset": ds_name, "dense": dense_id, "rerank": rerank_id, "query_id": qid,
        "n_relevant": len(relevant),
        f"ndcg@{eval_k}": ndcg_at_k(retrieved, relevant, eval_k),
        f"recall@{eval_k}": recall_at_k(retrieved, relevant, eval_k),
        f"mrr@{eval_k}": 1.0 / first_rank if first_rank else 0.0,
        f"hits@{eval_k}": sum(1 for c in retrieved[:eval_k] if c in relevant),
        "first_relevant_rank": first_rank,
        "pool_rank": pool_rank,  # rank of first relevant in the first-stage pool
        "rel_tokens_max": tok_max,
        "length_bucket": length_bucket(tok_max),
        "retrieved@10": " ".join(retrieved[:eval_k]),
    }
    for depth in POOL_DEPTHS:
        row[f"pool_recall@{depth}"] = sum(1 for c in pool[:depth] if c in relevant) / len(relevant)
    return row


def aggregate(rows: list[dict], eval_k: int) -> dict:
    n = len(rows)
    if not n:
        return {"n_evaluated_queries": 0}
    mean = lambda key: sum(r[key] for r in rows) / n  # noqa: E731
    return {
        "n_evaluated_queries": n,
        f"ndcg@{eval_k}": mean(f"ndcg@{eval_k}"),
        f"mrr@{eval_k}": mean(f"mrr@{eval_k}"),
        f"recall@{eval_k}": mean(f"recall@{eval_k}"),
        "pool_recall@100": mean("pool_recall@100"),
        "n_zero_hit_queries": sum(1 for r in rows if r[f"hits@{eval_k}"] == 0),
    }


class Runner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.root = Path(args.artifacts_root).expanduser()
        out = Path(args.out_dir)
        self.out_dir = out if out.is_absolute() else self.root / out
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.deadline = Deadline(time.time() + args.max_minutes * 60 if args.max_minutes else None)
        self.cleaner = get_cleaner(args.cleaner)
        self.bench: dict = _load_json(self.out_dir / "benchmark.json", {}) if args.resume else {}
        self.bench.setdefault("aggregate", {})
        self.cost: dict = _load_json(self.out_dir / "cost.json", {})
        self._indexers: dict[str, DenseIndexer] = {}
        self._rerankers: dict[str, CrossEncoderReranker] = {}
        self._tokenizer = None
        self._loaded: dict[str, str] = {}  # dense_id -> dataset whose vectors the indexer holds
        self._kw: tuple[str, KeywordIndexer | SpladeIndexer] | None = None
        # Hook: stage-1 query expander. Swap in an automated alias expander here.
        self.expand_query = DeterministicExpander(cleaner=self.cleaner).expand
        if args.finder_general:  # read now: a missing file must fail before GPU work
            self.gen_keywords, self.gen_entities, aliases = (
                json.loads((GEN_ASSETS / f).read_text())
                for f in ("query_keywords.json", "query_entities.json", "wikidata_alias_table.json"))
            self.gen_matcher = AliasMatcher(aliases)

        if args.unified:
            self.uni_keywords = json.loads(UNI_KEYWORDS.read_text())  # {dataset: {query_id: keywords}}
            if missing := [d for d in args.datasets if d not in self.uni_keywords]:
                raise SystemExit(f"No cached keywords for {missing}: run src.build_query_keywords first")

    # -- bookkeeping -------------------------------------------------------- #
    def done(self, key: str) -> bool:
        return self.args.resume and key in self.bench["aggregate"] and self._shard(key).exists()

    def _shard(self, key: str) -> Path:
        return self.out_dir / "per_query" / (key.replace("|", "__") + ".csv")

    def record(self, key: str, rows: list[dict]) -> None:
        agg = aggregate(rows, self.args.eval_k)
        self.bench["aggregate"][key] = agg
        self._shard(key).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(rows).to_csv(self._shard(key), index=False)
        _write_json(self.out_dir / "benchmark.json", self.bench)
        _write_json(self.out_dir / "cost.json", self.cost)
        print(f"[{key}] {agg}", flush=True)

    # -- models (cached across datasets: loading 2 GB repeatedly is waste) --- #
    def indexer(self, dense_id: str) -> DenseIndexer:
        if dense_id not in self._indexers:
            cfg = DENSE_CONFIGS[dense_id]
            self._indexers[dense_id] = DenseIndexer(
                model_name=cfg["model"], cleaner=self.cleaner, max_length=cfg["max_length"],
                embed_batch_size=self.args.embed_batch_size, device=self.args.device,
                fp16=self.args.fp16, persist_format="npy",
            )
        return self._indexers[dense_id]

    def reranker(self, rerank_id: str) -> CrossEncoderReranker:
        if rerank_id not in self._rerankers:
            cfg = RERANK_CONFIGS[rerank_id]
            self._rerankers[rerank_id] = CrossEncoderReranker(
                model_name=cfg["model"], max_length=cfg["max_length"], device=self.args.device,
                maxp_window=cfg.get("maxp_window", 0), maxp_stride=cfg.get("maxp_stride", 256),
                batch_size=self.args.rerank_batch_size, fp16=self.args.fp16,
            )
        return self._rerankers[rerank_id]

    def token_counts(self, ds: Dataset, ids: set[str]) -> dict[str, int]:
        """M3-tokenizer length of the cleaned text of the given chunks."""
        if self._tokenizer is None:
            from transformers import AutoTokenizer

            self._tokenizer = AutoTokenizer.from_pretrained(TOKENIZER_MODEL, cache_dir=CACHE_FOLDER)
        texts = {d.id_: self.cleaner.clean(d.text) for d in ds.corpus if d.id_ in ids}
        return {
            cid: len(self._tokenizer(t, add_special_tokens=False, truncation=False)["input_ids"])
            for cid, t in texts.items()
        }

    def ensure_index(self, ds: Dataset, dense_id: str) -> DenseIndexer:
        """Load (or build + persist) the dense index of `ds`; no-op if already held."""
        indexer = self.indexer(dense_id)
        if self._loaded.get(dense_id) == ds.name:
            return indexer
        cfg = DENSE_CONFIGS[dense_id]
        idx_dir = index_dir_for(
            ds.name, "dense", cfg["model"], cfg["max_length"], self.args.cleaner,
            root=self.root / "indexes",
        )
        cost = self.cost.setdefault(f"{ds.name}|{dense_id}", {})
        if (idx_dir / "embeddings.npy").exists():
            indexer.load(idx_dir, documents=ds.corpus)  # fails loudly on meta mismatch
            cost["loaded_from_cache"] = True
        else:
            gpu_peak_gb(reset=True)
            t0 = time.time()
            indexer.build(ds.corpus, persist_dir=idx_dir)
            build_s = time.time() - t0
            n_docs = len({d.id_ for d in ds.corpus})
            cost.update(
                build_s=round(build_s, 1), n_docs=n_docs, docs_per_s=round(n_docs / build_s, 2),
                peak_gpu_gb=gpu_peak_gb(), loaded_from_cache=False,
            )
        cost["index_mb"] = round(_dir_size(idx_dir) / 1e6, 1)
        self._loaded[dense_id] = ds.name
        return indexer

    # -- stage 1: dense ----------------------------------------------------- #
    def run_dense(self, ds: Dataset, dense_id: str, queries: list, relevant_map: dict,
                  rel_tokens: dict[str, int]) -> None:
        key = f"{ds.name}|{dense_id}|R0"
        raw_path = self.out_dir / "raw_runs" / f"{ds.name}__{dense_id}.json"
        if self.done(key) and raw_path.exists():
            print(f"[{key}] skip (done)", flush=True)
            return
        self.deadline.check()
        indexer = self.ensure_index(ds, dense_id)

        raw: dict[str, list] = {}
        latencies: list[float] = []
        rows: list[dict] = []
        for q in queries:
            t0 = time.time()
            hits = indexer.retrieve(q.text, top_k=POOL_K)
            latencies.append((time.time() - t0) * 1000)
            raw[q.id_] = hits
            pool = [c for c, _ in hits]
            rows.append(make_row(ds.name, dense_id, "R0", q.id_, pool[: self.args.eval_k],
                                 relevant_map[q.id_], pool, rel_tokens, self.args.eval_k))
        cost = self.cost.setdefault(f"{ds.name}|{dense_id}", {})
        cost.update(query_p50_ms=round(_percentile(latencies, 0.5), 1),
                    query_p95_ms=round(_percentile(latencies, 0.95), 1))
        _write_json(raw_path, raw)
        self.record(key, rows)

    def splade_index(self, ds: Dataset) -> SpladeIndexer:
        path = index_dir_for(ds.name, "splade", SPLADE, cleaner=self.args.cleaner, root=self.root / "indexes")
        splade = SpladeIndexer(SPLADE, cleaner=self.cleaner, device=self.args.device)
        if (path / "splade_index.json").exists():
            splade.load(path)
        else:
            splade.build(ds.corpus, persist_dir=path)
        return splade

    def run_dense_ctx(self, ds: Dataset, dense_id: str, queries: list, relevant_map: dict,
                      rel_tokens: dict[str, int], suffix: str = CTX_SUFFIX) -> None:
        """Stage 1 for --finder-context: expanded query -> dense + title-aware BM25
        (top-100 each) -> CombSUM(alpha=0.2). Stored as dense id `<D>+ctx`.

        `+gen` (--finder-general) expands with cached LLM keywords instead, and keeps only
        the query's company BEFORE each top-100 cut, using companies read from titles.
        `+uni` (--unified) also uses LLM keywords, and filters by year instead of company.
        `+uni_splade` is the same with SPLADE in place of BM25.

        Dense vectors already embed the title (LlamaIndex EMBED metadata mode), so the
        plain index is reused as is."""
        cid_ = dense_id + suffix
        key = f"{ds.name}|{cid_}|R0"
        raw_path = self.out_dir / "raw_runs" / f"{ds.name}__{cid_}.json"
        if self.done(key) and raw_path.exists():
            print(f"[{key}] skip (done)", flush=True)
            return
        self.deadline.check()
        indexer = self.ensure_index(ds, dense_id)
        if self._kw is None or self._kw[0] != ds.name:
            kw = KeywordIndexer(cleaner=self.cleaner, include_title=True)
            kw.build(ds.corpus)
            self._kw = (ds.name, kw)
        kw = self._kw[1]
        gen = suffix == GEN_SUFFIX
        tags = tag_companies(ds.corpus, self.gen_matcher) if gen else {}
        known_words = corpus_words(ds.corpus) if gen else set()
        in_corpus = set().union(*tags.values())  # a company with no passages must not empty the pool
        if suffix == UNI_SPLADE_SUFFIX:
            kw = self.splade_index(ds)
        years = corpus_years(ds.corpus) if suffix in UNI_SUFFIXES else {}
        raw: dict[str, list] = {}
        rows: list[dict] = []
        for q in queries:
            if suffix in UNI_SUFFIXES:
                eq = self.cleaner.clean(f"{q.text} {self.uni_keywords[ds.name][q.id_]}")
                dense, sparse = (filter_years(ix.retrieve(eq, top_k=len(ds.corpus)), years, q.text)[:POOL_K]
                                 for ix in (indexer, kw))
            elif gen:
                eq = self.cleaner.clean(f"{q.text} {self.gen_keywords[q.id_]}")
                who = query_companies(q.text, self.gen_entities[q.id_], self.gen_matcher, known_words) & in_corpus
                # shortcut: rank the whole corpus, then filter; use vector-store filters past ~100k chunks.
                dense, sparse = (filter_hits(ix.retrieve(eq, top_k=len(ds.corpus)), tags, who)[:POOL_K]
                                 for ix in (indexer, kw))
            else:
                eq = self.expand_query(q.text)
                dense, sparse = indexer.retrieve(eq, top_k=POOL_K), kw.retrieve(eq, top_k=POOL_K)
            fused = fuse_stage1(dense, sparse)
            raw[q.id_] = fused
            pool = [c for c, _ in fused]
            rows.append(make_row(ds.name, cid_, "R0", q.id_, pool[: self.args.eval_k],
                                 relevant_map[q.id_], pool, rel_tokens, self.args.eval_k))
        _write_json(raw_path, raw)
        self.record(key, rows)

    # -- stage 2: rerank ---------------------------------------------------- #
    def run_rerank(self, ds: Dataset, dense_id: str, rerank_id: str, sample: list,
                   relevant_map: dict, rel_tokens: dict[str, int], texts: dict[str, str],
                   ctx: bool = False) -> None:
        """ctx=True (--finder-context): texts are `title\ntext`, depth = whole pool, ticker
        filter before scoring, beta blend with the stage-1 score after."""
        key = f"{ds.name}|{dense_id}|{rerank_id}"
        if self.done(key):
            print(f"[{key}] skip (done)", flush=True)
            return
        self.deadline.check()
        rcfg = RERANK_CONFIGS[rerank_id]
        raw = _load_json(self.out_dir / "raw_runs" / f"{ds.name}__{dense_id}.json", {})
        reranker = self.reranker(rerank_id)
        cache = ScoreCache(self.root / "rerank_cache", rcfg, self.args.cleaner,
                           tag="title" if ctx else "")
        depth = POOL_K if ctx else self.args.rerank_depth
        rows, latencies, fresh, cached = [], [], 0, 0
        gpu_peak_gb(reset=True)
        t_start = time.time()
        try:
            for i, q in enumerate(sample):
                self.deadline.check()
                pool = [c for c, _ in raw[q.id_]][:depth]
                if dense_id.endswith(CTX_SUFFIX):  # +gen and +uni filter in stage 1
                    pool = filter_pool(pool, q.text)
                todo = [c for c in pool if (ds.name, q.id_, c) not in cache.scores]
                cached += len(pool) - len(todo)
                t0 = time.time()
                # Short texts first: less padding per batch at long windows.
                todo.sort(key=lambda c: len(texts[c]))
                for cid, s in zip(todo, reranker.score_candidates(q.text, [texts[c] for c in todo])):
                    cache.put(ds.name, q.id_, cid, s)
                fresh += len(todo)
                latencies.append((time.time() - t0) * 1000)
                if ctx:
                    ranked = blend_rank(pool, dict(raw[q.id_]),
                                        {c: cache.scores[(ds.name, q.id_, c)] for c in pool})
                else:
                    ranked = sorted(pool, key=lambda c: cache.scores[(ds.name, q.id_, c)], reverse=True)
                rows.append(make_row(ds.name, dense_id, rerank_id, q.id_, ranked[: self.args.eval_k],
                                     relevant_map[q.id_], [c for c, _ in raw[q.id_]], rel_tokens,
                                     self.args.eval_k) | {"rerank_depth": depth})
                if (i + 1) % 20 == 0:
                    cache.flush()
        finally:
            cache.flush()  # keep partial progress on BudgetExceeded / crashes
        elapsed = time.time() - t_start
        self.cost[key] = {
            "pairs_scored": fresh, "pairs_cached": cached, "rerank_s": round(elapsed, 1),
            "pairs_per_s": round(fresh / elapsed, 2) if elapsed and fresh else None,
            "query_p50_ms": round(_percentile(latencies, 0.5), 1),
            "query_p95_ms": round(_percentile(latencies, 0.95), 1),
            "peak_gpu_gb": gpu_peak_gb(), "n_queries": len(sample),
        }
        self.record(key, rows)

    def sample(self, queries: list) -> list:
        """The seeded rerank subset, identical for every config of a dataset."""
        ordered = sorted(queries, key=lambda q: q.id_)
        if len(ordered) <= self.args.rerank_sample:
            return ordered
        return sorted(random.Random(self.args.seed).sample(ordered, self.args.rerank_sample), key=lambda q: q.id_)

    def record_r0_sample(self, ds_name: str, parent: str, sample: list) -> None:
        """R0 restricted to the rerank sample = the paired baseline."""
        r0 = pd.read_csv(self._shard(f"{ds_name}|{parent}|R0"))
        r0 = r0[r0["query_id"].astype(str).isin({q.id_ for q in sample})]
        self.bench["aggregate"][f"{ds_name}|{parent}|R0_sample"] = aggregate(r0.to_dict("records"), self.args.eval_k)

    def run_finder_context(self, ds: Dataset, queries: list, relevant_map: dict,
                           rel_tokens: dict[str, int], rerank_ids: list[str],
                           suffix: str = CTX_SUFFIX) -> None:
        for dense_id in self.args.dense:
            self.run_dense_ctx(ds, dense_id, queries, relevant_map, rel_tokens, suffix)
        parent = (self.args.rerank_on + suffix if self.args.rerank_on
                  else self.best_dense(ds.name, suffix))
        if not (rerank_ids and parent):
            return
        sample = self.sample(queries)
        texts = {}
        for d in ds.corpus:
            title = self.cleaner.clean(d.metadata.get("title", "")).strip()
            body = self.cleaner.clean(d.text)
            texts[d.id_] = f"{title}\n{body}" if title else body
        self.record_r0_sample(ds.name, parent, sample)
        for rid in rerank_ids:
            self.run_rerank(ds, parent, rid, sample, relevant_map, rel_tokens, texts, ctx=True)

    def best_dense(self, ds_name: str, suffix: str = "") -> str | None:
        k = f"ndcg@{self.args.eval_k}"
        cands = {d: self.bench["aggregate"].get(f"{ds_name}|{d}{suffix}|R0", {}).get(k)
                 for d in self.args.dense}
        cands = {d: v for d, v in cands.items() if v is not None}
        return max(cands, key=cands.get) + suffix if cands else None

    # -- driver ------------------------------------------------------------- #
    def run(self) -> None:
        a = self.args
        fingerprints: dict[str, str] = {}
        try:
            for name in a.datasets:
                self.deadline.check()
                ds = load_dataset(name, data_dir=a.data_dir)
                fingerprints[name] = dataset_fingerprint(ds)
                relevant_map = relevant_by_query(ds)
                queries = [q for q in ds.queries if q.id_ in relevant_map]
                rel_ids = set().union(*relevant_map.values()) if relevant_map else set()
                rel_tokens = self.token_counts(ds, rel_ids)
                print(f"\n=== {name}: {len(ds.corpus)} chunks, {len(queries)} labelled queries "
                      f"(fingerprint {fingerprints[name]})", flush=True)
                for dense_id in a.dense:
                    self.run_dense(ds, dense_id, queries, relevant_map, rel_tokens)
                rerank_ids = [r for r in a.rerank if r != "R0"]
                parent = a.rerank_on or self.best_dense(name)
                if rerank_ids and parent:
                    sample = self.sample(queries)
                    texts = {d.id_: self.cleaner.clean(d.text) for d in ds.corpus}
                    self.record_r0_sample(name, parent, sample)
                    for rid in rerank_ids:
                        self.run_rerank(ds, parent, rid, sample, relevant_map, rel_tokens, texts)
                if a.finder_context and name == "finder":
                    self.run_finder_context(ds, queries, relevant_map, rel_tokens, rerank_ids)
                if a.finder_general and name == "finder":
                    self.run_finder_context(ds, queries, relevant_map, rel_tokens, rerank_ids, GEN_SUFFIX)
                if a.unified:
                    self.run_finder_context(ds, queries, relevant_map, rel_tokens, rerank_ids,
                                            UNI_SPLADE_SUFFIX if a.sparse == "splade" else UNI_SUFFIX)
        except BudgetExceeded:
            print(f"\nSTOPPED at --max-minutes={a.max_minutes}. Re-run the same command with "
                  "--resume to continue (finished configs and cached scores are kept).", flush=True)
        finally:
            self.bench.update(args={k: v for k, v in vars(a).items()})
            _write_json(self.out_dir / "benchmark.json", self.bench)
            _write_json(self.out_dir / "cost.json", self.cost)
            if fingerprints:
                write_env(self.out_dir, a, fingerprints)
            write_report(self.out_dir, a.eval_k)


# --------------------------------------------------------------------------- #
# Calibration: measure real throughput before committing to the full run
# --------------------------------------------------------------------------- #
def calibrate(args: argparse.Namespace) -> None:
    """Embed 256 random chunks and rerank 256 pairs at 2048 tokens for several
    batch sizes; print tokens/s and projected job times. Run this FIRST on a
    new GPU, and re-plan if the projection is >2x the estimate in the task doc."""
    out_dir = Path(args.artifacts_root).expanduser() / args.out_dir
    ds = load_dataset(args.calibrate_dataset, data_dir=args.data_dir)
    rng = random.Random(args.seed)
    cleaner = get_cleaner(args.cleaner)
    docs = rng.sample(ds.corpus, min(256, len(ds.corpus)))
    texts = [cleaner.clean(d.text) for d in docs]
    q = ds.queries[0].text
    result: dict = {"dataset": args.calibrate_dataset, "embed": {}, "rerank": {}}

    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(TOKENIZER_MODEL, cache_dir=CACHE_FOLDER)
    lens = [min(len(tok(t, add_special_tokens=False)["input_ids"]), 2048) for t in texts]
    total_tokens = sum(lens)
    print(f"{len(texts)} chunks, {total_tokens} tokens (capped at 2048)")

    import torch

    idx = DenseIndexer(model_name="BAAI/bge-m3", max_length=2048, device=args.device, fp16=args.fp16)
    st = idx.embed_model._model
    for bs in (8, 16, 32):
        try:
            gpu_peak_gb(reset=True)
            t0 = time.time()
            st.encode(texts, batch_size=bs, normalize_embeddings=True, show_progress_bar=False)
            dt = time.time() - t0
            result["embed"][bs] = {"docs_per_s": round(len(texts) / dt, 2),
                                   "tokens_per_s": round(total_tokens / dt),
                                   "peak_gpu_gb": gpu_peak_gb()}
        except torch.cuda.OutOfMemoryError:
            result["embed"][bs] = {"error": "OOM"}
            torch.cuda.empty_cache()
        print(f"embed bs={bs}: {result['embed'][bs]}", flush=True)
    del idx

    rr = CrossEncoderReranker(model_name="BAAI/bge-reranker-v2-m3", max_length=2048,
                              device=args.device, fp16=args.fp16)
    for bs in (4, 8, 16):
        try:
            rr.batch_size = bs
            gpu_peak_gb(reset=True)
            t0 = time.time()
            rr.score_pairs([(q, t) for t in texts])
            dt = time.time() - t0
            result["rerank"][bs] = {"pairs_per_s": round(len(texts) / dt, 2), "peak_gpu_gb": gpu_peak_gb()}
        except torch.cuda.OutOfMemoryError:
            result["rerank"][bs] = {"error": "OOM"}
            torch.cuda.empty_cache()
        print(f"rerank bs={bs}: {result['rerank'][bs]}", flush=True)

    best_e = max((v["tokens_per_s"], b) for b, v in result["embed"].items() if "error" not in v)
    best_r = max((v["pairs_per_s"], b) for b, v in result["rerank"].items() if "error" not in v)
    # Totals from task/task_long_context_tables.md A4.7 (M3 tokenizer, 7 corpora).
    proj = {
        "D2_index_min": round(15.8e6 / best_e[0] / 60, 1),
        "D1_index_min": round(9.7e6 / best_e[0] / 60, 1),
        "R4_26k_pairs_min": round(26_000 / best_r[0] / 60, 1),
        "R4_140k_pairs_min": round(140_000 / best_r[0] / 60, 1),
    }
    result.update(best_embed_batch_size=best_e[1], best_rerank_batch_size=best_r[1], projection=proj)
    print(f"\nRecommended: --embed-batch-size {best_e[1]} --rerank-batch-size {best_r[1]}")
    print(f"Projected (compute only, add ~50%): {proj}")
    _write_json(out_dir / "calibration.json", result)


# --------------------------------------------------------------------------- #
# Report (pure pandas over the artifacts, so it also runs on the Mac)
# --------------------------------------------------------------------------- #
def _md(df: pd.DataFrame) -> str:
    if df.empty:
        return "_no data_\n"
    cols = list(df.columns)
    fmt = lambda v: f"{v:.4f}" if isinstance(v, float) else str(v)  # noqa: E731
    lines = ["| " + " | ".join(cols) + " |", "|" + "|".join("---" for _ in cols) + "|"]
    lines += ["| " + " | ".join(fmt(v) for v in row) + " |" for row in df.itertuples(index=False)]
    return "\n".join(lines) + "\n"


def write_report(out_dir: Path, eval_k: int = 10) -> None:
    shards = sorted((out_dir / "per_query").glob("*.csv"))
    if not shards:
        return
    pq = pd.concat([pd.read_csv(p, dtype={"query_id": str}) for p in shards], ignore_index=True)
    pq.to_csv(out_dir / "per_query.csv", index=False)
    nd, rc, mr = f"ndcg@{eval_k}", f"recall@{eval_k}", f"mrr@{eval_k}"
    order = {d: i for i, d in enumerate(DATASET_ORDER)}
    L = ["# Long-context benchmark report\n", "_Generated from per_query shards; local nDCG on ~30% "
         "released qrels is a noisy proxy, not the leaderboard._\n"]

    g = pq.groupby(["dataset", "dense", "rerank"]).agg(
        n=("query_id", "count"), ndcg=(nd, "mean"), mrr=(mr, "mean"), recall=(rc, "mean"),
        pool100=("pool_recall@100", "mean"), zero_hit=(f"hits@{eval_k}", lambda s: int((s == 0).sum())),
    ).reset_index()
    # Paired baseline: first-stage rows restricted to the queries each reranker saw.
    extra = []
    for (ds_name, parent), sub in pq[pq["rerank"] != "R0"].groupby(["dataset", "dense"]):
        base = pq[(pq["dataset"] == ds_name) & (pq["dense"] == parent) & (pq["rerank"] == "R0")]
        base = base[base["query_id"].isin(set(sub["query_id"]))]
        if len(base):
            extra.append({"dataset": ds_name, "dense": parent, "rerank": "R0@sample",
                          "n": len(base), "ndcg": base[nd].mean(), "mrr": base[mr].mean(),
                          "recall": base[rc].mean(), "pool100": base["pool_recall@100"].mean(),
                          "zero_hit": int((base[f"hits@{eval_k}"] == 0).sum())})
    g = pd.concat([g, pd.DataFrame(extra)], ignore_index=True)
    g["_o"] = g["dataset"].map(order)
    g = g.sort_values(["_o", "dense", "rerank"]).drop(columns="_o")
    L += [f"## 1. Aggregate ({nd}, {mr}, {rc}, pool recall@100, zero-hit queries)\n",
          "Rerank rows use a sampled query subset: compare them with `R0@sample` (first stage "
          "on the same queries), not the full-set R0.\n", _md(g)]

    dense = pq[pq["rerank"] == "R0"]
    bucket = dense.groupby(["dataset", "dense", "length_bucket"]).agg(
        n=("query_id", "count"), ndcg=(nd, "mean")).reset_index()
    L += ["## 2. Length-stratified nDCG (dense; bucket = longest relevant chunk, M3 tokens)\n",
          "Hypothesis: D2 gains concentrate in 513-2048; flat gains = a model effect, not context.\n",
          _md(bucket)]

    def tier(r) -> str:
        p = r["pool_rank"]
        if pd.isna(p):
            return "pool miss"
        return "rank 1" if p == 1 else ("rank 2-10" if p <= 10 else "rank 11-100")

    fb = dense.assign(tier=dense.apply(tier, axis=1)).groupby(["dataset", "dense", "tier"]).size()
    fb = (fb / fb.groupby(level=[0, 1]).transform("sum")).rename("share").reset_index()
    L += ["## 3. Failure budget (dense first stage: where the first relevant chunk lands)\n", _md(fb)]

    pr = dense.groupby(["dataset", "dense"])[[f"pool_recall@{d}" for d in POOL_DEPTHS]].mean().reset_index()
    L += ["## 4. Pool recall by depth (choose the smallest depth keeping >=98% of @100)\n", _md(pr)]

    ci_rows = []
    for ds_name, sub in pq.groupby("dataset"):
        def paired(x, y):
            a = sub[(sub["dense"] == x[0]) & (sub["rerank"] == x[1])].set_index("query_id")[nd]
            b = sub[(sub["dense"] == y[0]) & (sub["rerank"] == y[1])].set_index("query_id")[nd]
            common = a.index.intersection(b.index)
            return bootstrap_ci(a[common].tolist(), b[common].tolist()) if len(common) else None

        parents = sub[sub["rerank"] != "R0"]["dense"].unique().tolist()
        pairs = [("D0->D2", ("D0", "R0"), ("D2", "R0")), ("D0->D1", ("D0", "R0"), ("D1", "R0")),
                 ("D1->D2", ("D1", "R0"), ("D2", "R0"))]
        pairs += [(f"R1->R4 (on {p})", (p, "R1"), (p, "R4")) for p in parents]
        pairs += [(f"R3->R4 (on {p})", (p, "R3"), (p, "R4")) for p in parents]
        for d in sub["dense"].unique():  # context-aware vs plain FinDER, same queries
            if d.endswith((CTX_SUFFIX, GEN_SUFFIX, *UNI_SUFFIXES)):
                base = d.split("+")[0]
                pairs += [(f"{base}->{d} {r}", (base, r), (d, r)) for r in ("R0", "R1", "R2", "R3", "R4")]
                pairs += [(f"{base} R0->{d} {r}", (base, "R0"), (d, r)) for r in ("R3", "R4")]
            if d.endswith(UNI_SPLADE_SUFFIX):
                bm25 = d.replace(UNI_SPLADE_SUFFIX, UNI_SUFFIX)
                pairs += [(f"{bm25}->{d} {r}", (bm25, r), (d, r)) for r in ("R0", "R4")]
            if d.endswith(GEN_SUFFIX):
                ctx = d.replace(GEN_SUFFIX, CTX_SUFFIX)
                pairs += [(f"{ctx}->{d} {r}", (ctx, r), (d, r)) for r in ("R0", "R3", "R4")]
        for label, x, y in pairs:
            ci = paired(x, y)
            if ci:
                ci_rows.append({"dataset": ds_name, "comparison": label, "n": ci["n_queries"],
                                "delta_ndcg": ci["delta"], "ci_lo": ci["lo"], "ci_hi": ci["hi"],
                                "significant": ci["lo"] > 0 or ci["hi"] < 0})
    L += ["## 5. Paired bootstrap (1000 resamples, 95% CI on nDCG delta)\n", _md(pd.DataFrame(ci_rows))]

    cost = _load_json(out_dir / "cost.json", {})
    if cost:
        cdf = pd.DataFrame([{"job": k.replace("|", " / "), **v} for k, v in cost.items()])
        L += ["## 6. Cost\n", _md(cdf)]
    (out_dir / "report.md").write_text("\n".join(L))
    print(f"Wrote {out_dir / 'report.md'}")


# --------------------------------------------------------------------------- #
def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--datasets", nargs="+", default=DATASET_ORDER, choices=sorted(DATASETS))
    p.add_argument("--dense", nargs="+", default=list(DENSE_CONFIGS), choices=list(DENSE_CONFIGS))
    p.add_argument("--rerank", nargs="+", default=list(RERANK_CONFIGS), choices=list(RERANK_CONFIGS))
    p.add_argument("--rerank-on", choices=list(DENSE_CONFIGS), default=None,
                   help="dense config to rerank (default: best nDCG@10 per dataset)")
    p.add_argument("--cleaner", default="trim")
    p.add_argument("--eval-k", type=int, default=10)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--fp16", action="store_true", help="half precision (needed on a T4)")
    p.add_argument("--embed-batch-size", type=int, default=4)
    p.add_argument("--rerank-batch-size", type=int, default=2)
    p.add_argument("--rerank-depth", type=int, default=30)
    p.add_argument("--rerank-sample", type=int, default=200, help="max labelled queries per dataset for R-configs")
    p.add_argument("--finder-context", action="store_true",
                   help="FinDER only: ADD context-aware rows (<D>+ctx: expanded-query dense + title BM25 "
                        "CombSUM a=0.2, title-aware reranker on the top-100, beta=0.1 blend, ticker filter)")
    p.add_argument("--finder-general", action="store_true",
                   help="FinDER only: ADD <D>+gen rows: like --finder-context but with cached LLM keywords and "
                        "GLiNER companies matched to passage titles before search (no hand dictionary, no id filter)")
    p.add_argument("--unified", action="store_true",
                   help="ADD <D>+uni rows on every dataset: cached LLM keywords, dense + title BM25, year filter "
                        "before search, title-aware rerank of the top-100, beta=0.1 blend (no company filter)")
    p.add_argument("--sparse", default="bm25", choices=["bm25", "splade"],
                   help="sparse retriever for --unified; splade rows are named <D>+uni_splade")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--artifacts-root", default=".", help="indexes/caches/results root (Drive on Colab)")
    p.add_argument("--out-dir", default="results/long_context")
    p.add_argument("--data-dir", default=str(DATA_DIR))
    p.add_argument("--resume", action="store_true", help="skip finished (dataset, config) pairs")
    p.add_argument("--max-minutes", type=float, default=None, help="stop cleanly after N minutes")
    p.add_argument("--calibrate", action="store_true", help="measure throughput and exit")
    p.add_argument("--calibrate-dataset", default="finqa")
    p.add_argument("--report-only", action="store_true", help="rebuild report.md from existing artifacts")
    return p


def main() -> None:
    args = build_parser().parse_args()
    out_dir = Path(args.artifacts_root).expanduser() / args.out_dir
    if args.report_only:
        write_report(out_dir, args.eval_k)
    elif args.calibrate:
        calibrate(args)
    else:
        Runner(args).run()


if __name__ == "__main__":
    main()
