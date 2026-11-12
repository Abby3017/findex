# Finance RAG — Retrieval & Reranking Pipeline (ICAIF 2024 Challenge)

A modular, evaluation-driven Information Retrieval (IR) system built for **Task 1 (Retrieval)** of the **ICAIF 2024 Finance RAG Challenge**. The system retrieves and ranks relevant context chunks from complex SEC 10-K filings, annual reports, and financial statements containing domain-specific jargon, ticker symbols, and embedded tables, optimizing for **nDCG@10**.

> **Experimentation Showcase & Results:** For a complete overview of our engineering methodology, failure diagnostics, controlled ablations, negative results, and final benchmark numbers, start at **[`analysis/result.md`](analysis/result.md)**.

---

## 1. System Architecture

The retrieval pipeline is designed around a two-stage hybrid architecture with full diagnostic instrumentation separating **Stage-1 candidate pool coverage (`Pool Recall@100`)** from **Stage-2 top-10 ranking precision (`nDCG@10`, `MRR@10`, `Recall@10`)**:

```text
User Query
   │
   ├──► [Stage 1: Query Processing & Hybrid Candidate Generation]
   │      ├── Text Normalization (identity / trim / collapse_whitespace / table_normalize / lemmatize)
   │      ├── Query Enrichment (Deterministic Entity & Jargon Expander / HyDE / LLM Keywords)
   │      ├── Dense Bi-Encoder Retrieval (LlamaIndex + HuggingFace BAAI/bge-base-en-v1.5)
   │      ├── Title-Aware Sparse Retrieval (BM25Okapi over title + body text)
   │      └── Hybrid Fusion (Min-Max Normalized CombSUM or Reciprocal Rank Fusion)
   │
   └──► [Stage 2: Context-Aware Reranking & Selection Gate]
          ├── Bidirectional Entity / Ticker Candidate Filtering
          ├── Title-Aware Cross-Encoder Reranking (BAAI/bge-reranker-base)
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
│   └── 06_long_context_maxp_and_validation_gating.md
├── src/
│   ├── data_reader.py                   # Typed dataset & JSONL/TSV loaders via LlamaIndex
│   ├── evaluate.py                      # nDCG@k, Recall@k, MRR@k & evaluation harness
│   ├── retrieval/
│   │   ├── cleaning.py                  # Pluggable text cleaners (trim, table_normalize, lemmatize, ...)
│   │   ├── indexing.py                  # BaseIndexer, DenseIndexer (BGE) & KeywordIndexer (BM25)
│   │   ├── query_expansion.py           # Deterministic entity/jargon expander & LLM keyword expander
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
│   ├── run_experiment_comparison.py     # CLI: side-by-side comparison table across diagnostic runs
│   └── plot_eval_analysis.py            # CLI: diagnostic visualizations & failure breakdowns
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
  --fusion combsum \
  --combsum-alpha 0.20

# Run with HyDE (requires OPEROUTER_API_KEY in environment)
uv run python -m src.run_finder_diagnostics \
  --dataset finder \
  --retriever hyde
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

---

## 4. Analysis, Experiments & Results

All experimental results, architectural decisions, failure analyses, and step-by-step ablations are documented in the **[`analysis/`](analysis/result.md)** directory:

- **[Executive Overview & Results Hub (`analysis/result.md`)](analysis/result.md)** — High-level summary of the project, progression tables, architecture evolution, and key takeaways.
- **[01 — Dataset Architecture & Evaluation Methodology](analysis/01_dataset_and_evaluation_methodology.md)** — Deep dive into the 7 financial datasets, domain challenges, and our multi-metric diagnostic framework.
- **[02 — Baselines, The Reranker Paradox & Candidate Coverage Diagnostics](analysis/02_baseline_and_failure_diagnostics.md)** — Initial 5-variant sweep, solving why naive reranking hurt dense retrieval while helping BM25, and auditing missing pool documents.
- **[03 — Preprocessing, Text Normalization & Representation Ablations](analysis/03_preprocessing_and_representation_ablations.md)** — Controlled ablations on `collapse_whitespace`, `bge_prefix`, `table_normalize`, and `lemmatize`.
- **[04 — Query Expansion, Metadata Symmetry & HyDE](analysis/04_query_expansion_and_hyde.md)** — Title-aware BM25, HyDE (`gpt-4o-mini`), LLM keyword expansion failure modes, and deterministic entity/jargon expansion.
- **[05 — Hybrid Score Fusion (CombSUM) & Context-Aware Reranking](analysis/05_hybrid_fusion_and_reranking_pipeline.md)** — Replacing equal-weight RRF with Min-Max CombSUM ($\alpha$ sweep), title-aware cross-encoder scoring, score interpolation ($\beta$ sweep), and company/ticker filtering.
- **[06 — Long-Context MaxP Windowing, Cross-Dataset Transfer & Validation Gating](analysis/06_long_context_maxp_and_validation_gating.md)** — Overcoming the 512-token cross-encoder limit with MaxP (448/224), cross-dataset transfer, and validation gating.
