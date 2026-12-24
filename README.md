# Finance RAG — Retrieval & Reranking Pipeline (ICAIF 2024 Challenge)

A modular, evaluation-driven Information Retrieval (IR) system built for **Task 1 (Retrieval)** of the **ICAIF 2024 Finance RAG Challenge**. The system retrieves and ranks relevant context chunks from complex SEC 10-K filings, annual reports, and financial statements containing domain-specific jargon, ticker symbols, and embedded tables, optimizing for **nDCG@10**.

> **Experimentation Showcase & Results:** For a complete overview of our engineering methodology, failure diagnostics, controlled ablations, negative results, and final benchmark numbers, start at **[`analysis/result.md`](analysis/result.md)**.

### Headline Results

| Result | Value |
|---|---|
| FinDER nDCG@10, baseline → engineered pipeline (110M models) | 0.341 → **0.574** (+68%); 0.635 with per-query oracle gate |
| Large-model dense retrieval (`bge-m3@2048`), macro over all 7 datasets | 0.403 → **0.468** nDCG@10 |
| Table-heavy datasets + `bge-reranker-v2-m3@2048` (FinQA / ConvFinQA) | +16 / +21 pp nDCG@10 over first stage |
| Same reranker on passage datasets, plain text | **Hurts** (−4 to −10 pp) → rerank is gated per dataset family |
| FinDER with no hand dictionary (LLM keywords + GLiNER company filter + title-aware rerank) | **0.564** with 110M models, **0.570** with `bge-m3` + `bge-reranker-v2-m3` |

Key lesson from the large-model benchmark ([`analysis/07`](analysis/07_long_context_embedders_and_rerankers.md)): embedding gains come mostly from the *model*, table-dataset reranking gains come from the *context window*, and the next ceiling is candidate depth (top-30 reranked), not the reranker.

Key lesson from the latest FinDER run ([`analysis/07`, section 11](analysis/07_long_context_embedders_and_rerankers.md)): once the pipeline has good keywords, a company filter and title-aware reranking, larger models add very little, and a hand-written dictionary is no longer needed. FinDER scores use 64 labelled queries, so gaps of 1 pp are noise.

---

## 1. System Architecture

The retrieval pipeline is designed around a two-stage hybrid architecture with full diagnostic instrumentation separating **Stage-1 candidate pool coverage (`Pool Recall@100`)** from **Stage-2 top-10 ranking precision (`nDCG@10`, `MRR@10`, `Recall@10`)**:

```text
User Query
   │
   ├──► [Stage 1: Query Processing & Hybrid Candidate Generation]
   │      ├── Text Normalization (identity / trim / collapse_whitespace / table_normalize / lemmatize)
   │      ├── Query Enrichment (LLM Keywords / Deterministic Entity & Jargon Expander / HyDE)
   │      ├── Company Detection (GLiNER + Wikidata aliases + edit distance) ──► search only that company
   │      ├── Dense Bi-Encoder Retrieval (LlamaIndex + HuggingFace bge-base-en-v1.5 or bge-m3)
   │      ├── Title-Aware Sparse Retrieval (BM25Okapi over title + body text; SPLADE optional)
   │      └── Hybrid Fusion (Min-Max Normalized CombSUM or Reciprocal Rank Fusion)
   │
   └──► [Stage 2: Context-Aware Reranking & Selection Gate]
          ├── Bidirectional Entity / Ticker Candidate Filtering
          ├── Title-Aware Cross-Encoder Reranking (bge-reranker-base or bge-reranker-v2-m3)
          ├── Optional MaxP Sliding-Window Scoring (for long-context passages > 512 tokens)
          ├── Stage-1 + Stage-2 Score Interpolation
          └── Validation Gate ──► Final Top-10 Ranked Chunks
```

### Core Engineering Modules (`src/`)

```text
financeRag/
├── analysis/                            # Experimentation showcase, deep dives & results
│   ├── result.md                        # Executive overview & showcase hub
│   ├── 01_dataset_and_evaluation_methodology.md
│   ├── 02_baseline_and_failure_diagnostics.md
│   ├── 03_preprocessing_and_representation_ablations.md
│   ├── 04_query_expansion_and_hyde.md
│   ├── 05_hybrid_fusion_and_reranking_pipeline.md
│   ├── 06_long_context_maxp_and_validation_gating.md
│   ├── 07_long_context_embedders_and_rerankers.md   # bge-m3 / reranker-v2-m3 on all 7 datasets
│   ├── artifacts/long_context/          # raw benchmark outputs (per-query CSV, cost, env, report)
│   ├── artifacts/finder_general/        # inputs + report of the FinDER run without a hand dictionary
│   ├── figures/long_context/            # figures + paired-bootstrap table for doc 07
│   └── phoenix_tracing.md               # Phoenix local tracing: usage, storage, viewing, model-swap results
├── src/
│   ├── data_reader.py                   # Typed dataset & JSONL/TSV loaders via LlamaIndex
│   ├── evaluate.py                      # nDCG@k, Recall@k, MRR@k & evaluation harness
│   ├── retrieval/
│   │   ├── cleaning.py                  # Pluggable text cleaners (trim, table_normalize, lemmatize, ...)
│   │   ├── indexing.py                  # BaseIndexer, DenseIndexer (BGE) & KeywordIndexer (BM25)
│   │   ├── query_expansion.py           # Deterministic entity/jargon expander & LLM keyword expander
│   │   ├── auto_expansion.py            # Company alias tables (LLM / Wikidata), alias matching, abbreviation mining
│   │   ├── hyde.py                      # Hypothetical Document Embeddings (10-K generator + RRF)
│   │   └── reranking.py                 # CrossEncoderReranker with MaxP sliding-window support
│   ├── diagnostics/
│   │   ├── retrieval_runs.py            # First-stage multi-retriever execution & run serialization
│   │   ├── fusion.py                    # RRF and Min-Max Normalized CombSUM hybrid fusion
│   │   ├── coverage.py                  # Candidate union recall & retriever complementarity metrics
│   │   └── failure_records.py           # Automated missing-relevant-document failure extractor
│   ├── run_baseline.py                  # CLI: single-dataset dense retrieval + optional reranking
│   ├── run_benchmark.py                 # CLI: multi-dataset passage retrieval benchmark sweep
│   ├── run_finder_diagnostics.py        # CLI: Stage-1 hybrid fusion, expansion & coverage diagnostics
│   ├── run_finder_rerank.py             # CLI: Stage-2 title-aware reranking, MaxP & validation gating
│   ├── run_long_context_benchmark.py    # CLI: large-model benchmark + FinDER --finder-context / --finder-general
│   ├── extract_query_entities.py        # CLI: GLiNER company names in queries (separate Python 3.12 venv)
│   ├── run_phoenix_eval.py              # CLI: Phoenix tracing + per-query qrels evaluation (local UI)
│   ├── run_experiment_comparison.py     # CLI: side-by-side comparison table across diagnostic runs
│   ├── plot_eval_analysis.py            # CLI: diagnostic visualizations & failure breakdowns
│   └── plot_long_context_analysis.py    # CLI: figures + paired stats for the large-model benchmark
├── task/
│   └── task_finder.md                   # Diagnostic specification & failure taxonomy
└── pyproject.toml                       # Project dependencies managed with uv (Python 3.14)
```

---

## 2. Setup & Installation

This project uses **Python 3.14** and **[uv](https://docs.astral.sh/uv/)** for dependency and environment management.

```bash
# Install all runtime and development dependencies
uv sync
```

Verify that all seven datasets (`finder`, `finqabench`, `financebench`, `tatqa`, `finqa`, `convfinqa`, `multiheirtt`) load cleanly:

```bash
uv run python -m src.data_reader
```

---

## 3. How to Run the Pipelines

### 3.1 Single-Dataset Baseline (`src.run_baseline`)

Run a quick end-to-end check (load corpus $\rightarrow$ build/load dense index $\rightarrow$ retrieve top-$k$ $\rightarrow$ optionally rerank $\rightarrow$ evaluate `nDCG@10` and `Recall@10`):

```bash
# Dense retrieval baseline on finqabench (smallest dataset)
uv run python -m src.run_baseline --dataset finqabench

# Dense retrieval + cross-encoder reranking over top-100 candidates
uv run python -m src.run_baseline \
  --dataset finder \
  --cleaner trim \
  --reranker cross_encoder \
  --rerank-top-k 100
```

### 3.2 Multi-Dataset Passage Benchmark Sweep (`src.run_benchmark`)

Evaluate `DenseIndexer` or `KeywordIndexer` (BM25) with and without cross-encoder reranking across `finder`, `finqabench`, and `financebench`:

```bash
# Dense retrieval sweep (with and without reranker)
uv run python -m src.run_benchmark --indexer dense

# Sparse keyword (BM25) retrieval sweep (with and without reranker)
uv run python -m src.run_benchmark --indexer keyword
```

### 3.3 Stage-1 Hybrid Retrieval, Query Expansion & Diagnostics (`src.run_finder_diagnostics`)

Run first-stage experiments comparing Dense, BM25, Candidate Union, RRF, and Min-Max CombSUM with configurable text cleaners, query expanders, and HyDE:

```bash
# Baseline diagnostics (Dense vs. BM25 vs. Union vs. RRF)
uv run python -m src.run_finder_diagnostics --dataset finder

# Full Stage-1 pipeline: Title-Aware BM25 + Deterministic Expansion + CombSUM (alpha=0.20)
uv run python -m src.run_finder_diagnostics \
  --dataset finder \
  --bm25-include-title \
  --expander deterministic \
  --combsum-alpha 0.20

# Run with HyDE (requires OPEROUTER_API_KEY in environment)
uv run python -m src.run_finder_diagnostics \
  --dataset finder \
  --retriever hyde
```

### 3.3b Phoenix Tracing & Per-Query Evaluation (`src.run_phoenix_eval`)

Traces the dense stage with Arize Phoenix (one RETRIEVER span per query with
its top-10 docs + scores, plus auto-captured embedding spans) and attaches
qrels-based per-query nDCG@10 / recall@10 / hit annotations, viewable in the
Phoenix UI. Everything is stored locally — see `docs/phoenix_tracing.md` for
full usage, where data lives (`phoenix_data/phoenix.db`, gitignored), how to
reopen the UI, and when to delete it:

```bash
# Any config; --expander llm_keywords --llm-model openai/gpt-6-luna for the
# LLM variant (needs OPEROUTER_API_KEY; expansions are cached per query id)
uv run python -m src.run_phoenix_eval --dataset finder --persist-dir indexes/finder \
  [--expander deterministic|llm_keywords --llm-model openai/gpt-6-luna \
   --expansion-cache results/finder_analysis/llm_expansion_gpt6luna/expanded_queries.json]

# View traces + annotations in the local UI (spans persist between runs)
PHOENIX_WORKING_DIR=phoenix_data uv run phoenix serve   # -> http://localhost:6006
```

### 3.4 Stage-2 Context-Aware Reranking, MaxP & Validation Gating (`src.run_finder_rerank`)

Rerank cached Stage-1 candidate pools (`dense`, `bm25`, `rrf`, or `combsum`) with title-aware candidate formatting, company/ticker filtering, MaxP sliding windows, and Stage-1 score interpolation:

```bash
# FinDER production pipeline: CombSUM pool + Title-Aware Reranker + Company Filter + 0.1 Score Fusion
uv run python -m src.run_finder_rerank \
  --dataset finder \
  --pool combsum \
  --combsum-alpha 0.20 \
  --include-title \
  --company-filter \
  --fusion-weight 0.1

# Long-chunk dataset (finqabench) with MaxP sliding-window reranking (448 window / 224 stride)
uv run python -m src.run_finder_rerank \
  --dataset finqabench \
  --pool combsum \
  --include-title \
  --maxp-window 448 \
  --maxp-stride 224 \
  --fusion-weight 0.1
```

### 3.5 FinDER Without a Hand Dictionary, on Large Models (`src.run_long_context_benchmark`)

LLM keywords, a company filter applied before the search, and a title-aware `bge-reranker-v2-m3`. The keywords and GLiNER company names are cached in `analysis/artifacts/finder_general/` for the 64 labelled queries, so no API key is needed. It needs a GPU; the Colab steps are in `docs/colab_runner.md` (Cell 7c):

```bash
uv run python -m src.run_long_context_benchmark \
  --datasets finder --dense D2 --rerank R3 --rerank-on D2 --finder-general \
  --device cuda --fp16 --embed-batch-size 16 --rerank-batch-size 4 --resume
```

---

## 4. Analysis, Experiments & Results

All experimental results, architectural decisions, failure analyses, and step-by-step ablations are documented in the **[`analysis/`](analysis/result.md)** directory:

- **[Executive Overview & Results Hub (`analysis/result.md`)](analysis/result.md)** — High-level summary of the project, progression tables, architecture evolution, and key takeaways.
- **[01 — Dataset Architecture & Evaluation Methodology](analysis/01_dataset_and_evaluation_methodology.md)** — Deep dive into the 7 financial datasets, domain challenges, and our multi-metric diagnostic framework.
- **[02 — Baselines, The Reranker Paradox & Candidate Coverage Diagnostics](analysis/02_baseline_and_failure_diagnostics.md)** — Initial 5-variant sweep, solving why naive reranking hurt dense retrieval while helping BM25, and auditing missing pool documents.
- **[03 — Preprocessing, Text Normalization & Representation Ablations](analysis/03_preprocessing_and_representation_ablations.md)** — Controlled ablations on `collapse_whitespace`, `bge_prefix`, `table_normalize`, and `lemmatize`.
- **[04 — Query Expansion, Metadata Symmetry & HyDE](analysis/04_query_expansion_and_hyde.md)** — Title-aware BM25, HyDE (`gpt-4o-mini`), deterministic expansion, LLM keywords, BM25 vs. SPLADE, and the baseline without hand-written lists.
- **[05 — Hybrid Score Fusion (CombSUM) & Context-Aware Reranking](analysis/05_hybrid_fusion_and_reranking_pipeline.md)** — Replacing equal-weight RRF with Min-Max CombSUM ($\alpha$ sweep), title-aware cross-encoder scoring, score interpolation ($\beta$ sweep), and company/ticker filtering.
- **[06 — Long-Context MaxP Windowing, Cross-Dataset Transfer & Validation Gating](analysis/06_long_context_maxp_and_validation_gating.md)** — Overcoming the 512-token cross-encoder limit with MaxP (448/224), cross-dataset transfer, and validation gating.

- **[07 — Large Embedder & Reranker Benchmark (BGE-M3 @ 2048, Reranker-v2-M3)](analysis/07_long_context_embedders_and_rerankers.md)** — Factorial model-vs-context study on all 7 datasets, paired-bootstrap CIs, failure budget, reranking ceiling and cost on a T4, plus the FinDER follow-up without a hand dictionary (section 11). Regenerate figures with `uv run python -m src.plot_long_context_analysis`. The benchmark runner itself lives on branch `worktree-long-context-colab`.

## Improvements

1. Using VectorIndexAutoRetriever to filter by metadata along with search query
2. Using 2 cross-encoder, lighter one for first 50 and second expensive one for top 10.
3. using different re -ranker for each corpora
4. how to do table extraction -- keep text about table, keep col header for each row