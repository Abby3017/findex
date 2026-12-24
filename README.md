# Finance RAG — Retrieval & Reranking Pipeline (ICAIF 2024 Challenge)

A modular, evaluation-driven Information Retrieval (IR) system built for **Task 1 (Retrieval)** of the **ICAIF 2024 Finance RAG Challenge**. The system retrieves and ranks relevant context chunks from complex SEC 10-K filings, annual reports, and financial statements containing domain-specific jargon, ticker symbols, and embedded tables, optimizing for **nDCG@10**.

> **Experimentation Showcase & Results:** For a complete overview of our engineering methodology, failure diagnostics, controlled ablations, negative results, and final benchmark numbers, start at **[`analysis/result.md`](analysis/result.md)**.

### Results by Dataset

nDCG@10 on the labelled queries. The baseline is dense search with `bge-base-en-v1.5`, scored on the same queries as our result.

| Dataset | Type | Queries | Baseline | Best so far | How |
|---|---|---:|---:|---:|---|
| FinDER | short analyst queries | 64 | 0.341 | **0.570** | full automatic pipeline (below) |
| FinQABench | passages | 30 | 0.896 | **0.959** | `bge-m3` search |
| FinanceBench | passages | 45 | 0.774 | **0.827** | `bge-m3` search |
| ConvFinQA | tables | 126 | 0.239 | **0.549** | `bge-m3` + `bge-reranker-v2-m3` |
| TAT-QA | tables | 200 | 0.269 | **0.481** | `bge-m3` + `bge-reranker-v2-m3` |
| FinQA | tables | 200 | 0.222 | **0.463** | `bge-m3` + `bge-reranker-v2-m3` |
| MultiHiertt | multi-table | 200 | 0.063 | **0.121** | `bge-m3` + `bge-reranker-v2-m3` |

The FinQABench and FinanceBench gains are within noise at this sample size. The other five are not. Next, the automatic pipeline runs with one fixed setup on all seven datasets.

### An Automatic Pipeline That Matches the Hand-Written One

We first built a dictionary of company names and finance terms by hand, after reading the FinDER queries. It showed how far good query expansion could go: 0.574. The goal was then to reach that score with nothing written by hand.

| Query expansion on FinDER | Written by hand? | Final nDCG@10 |
|---|---|---:|
| None | no | 0.513 |
| Alias and abbreviation tables, built automatically | no | 0.503 |
| LLM keywords, `gpt-4o-mini` (with SPLADE) | no | 0.550 |
| **LLM keywords, `gpt-6-luna`** | no | **0.564** |
| **LLM keywords, `gpt-6-luna`, larger models** | no | **0.570** |
| Hand-written dictionary | yes | 0.574 |

With 64 queries, a gap this small is noise, so **the automatic version is on par with the hand-written one**. The dictionary only covers 20 companies, while LLM keywords can be generated for any query. HyDE, where an LLM writes a sample passage to search with, also helped search (recall in the top 100 rose from 0.839 to 0.895), but we did not take it through reranking. Details: [LLM keywords and automatic tables](analysis/04_query_expansion_and_hyde.md#7-experiment-3d-bm25-or-splade-and-which-expansion-to-carry-forward), [the baseline without hand-written lists](analysis/04_query_expansion_and_hyde.md#8-the-baseline-we-carry-forward-no-hand-written-lists), [the run on larger models](analysis/07_long_context_embedders_and_rerankers.md#11-follow-up-the-full-finder-pipeline-on-the-large-models).

### What We Learned

- **Good keywords, filtering and titles matter more than model size on FinDER.** Larger models moved the score from 0.564 to 0.570.
- **Tables need a long reading window.** Reranking with 2,048 tokens instead of 512 adds about 10 points on FinQA and ConvFinQA ([doc 07](analysis/07_long_context_embedders_and_rerankers.md#41-separating-model-from-context-in-the-reranker)).
- **A reranker needs context.** On plain text it lowered the FinDER score. In the full pipeline, with titles and a company filter, the same model raises it.

---

## 1. System Architecture

Search runs in two stages: first collect 100 good candidates, then rank them carefully. We measure each stage on its own, so we know whether a miss comes from search or from ranking.

```text
User query
   │
   ├──► LLM keywords ──────────► formal 10-K terms added to the search query
   ├──► GLiNER ────────────────► company named in the query  ─┐ metadata filter: search only
   └──► Year in the query ─────► year asked for              ─┘ matching passages, else search all
   │
   ▼
Stage 1: hybrid search
   ├── Dense   bge-m3                     × 0.8 ─┐
   └── Sparse  BM25 or SPLADE, with title × 0.2 ─┴──► score fusion (CombSUM) ──► top 100
   │
   ▼
Stage 2: reranking
   ├── bge-reranker-v2-m3 reads title + text with the original query
   └── 0.9 × reranker score + 0.1 × search score ──► top 10
```

| Part | What it does | Read more |
|---|---|---|
| **LLM keywords** | Turns "Capex guidance" into the words a filing uses. Replaces the hand-written dictionary. | [Doc 04, section 7](analysis/04_query_expansion_and_hyde.md#7-experiment-3d-bm25-or-splade-and-which-expansion-to-carry-forward) |
| **GLiNER** | Finds the company in the query. An alias table maps names like "AWS" to the ticker, and edit distance fixes typos like "appl". Used where passages carry a company, which today means FinDER. | [Doc 04, section 8](analysis/04_query_expansion_and_hyde.md#how-the-filter-works), [doc 07, section 11](analysis/07_long_context_embedders_and_rerankers.md#why-the-filter-moved-before-the-search) |
| **Year filter** | Drops a passage only if it mentions other years and not the one asked for. New, and part of the seven-dataset run. | `docs/colab_runner.md`, Cell 7d |
| **BM25 or SPLADE** | Exact-word search next to dense search. SPLADE also matches related words. They tie so far, so BM25 is the default because it is cheaper, and both are being compared on all seven datasets. | [Doc 04, section 7](analysis/04_query_expansion_and_hyde.md#7-experiment-3d-bm25-or-splade-and-which-expansion-to-carry-forward) |
| **Score fusion** | Combines both searches by score instead of rank. | [Doc 05](analysis/05_hybrid_fusion_and_reranking_pipeline.md) |
| **Reranker** | Reads the query and passage together. The larger model reads up to 2,048 tokens, enough for most tables. | [Doc 07](analysis/07_long_context_embedders_and_rerankers.md) |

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
│   ├── artifacts/unified/               # LLM keywords for all 7 datasets
│   ├── figures/long_context/            # figures + paired-bootstrap table for doc 07
│   └── phoenix_tracing.md               # Phoenix local tracing: usage, storage, viewing, model-swap results
├── src/
│   ├── data_reader.py                   # Typed dataset & JSONL/TSV loaders via LlamaIndex
│   ├── evaluate.py                      # nDCG@k, Recall@k, MRR@k & evaluation harness
│   ├── retrieval/
│   │   ├── cleaning.py                  # Pluggable text cleaners (trim, table_normalize, lemmatize, ...)
│   │   ├── indexing.py                  # DenseIndexer (BGE), KeywordIndexer (BM25) & SpladeIndexer (SPLADE)
│   │   ├── query_expansion.py           # Deterministic entity/jargon expander & LLM keyword expander
│   │   ├── auto_expansion.py            # Company alias tables (LLM / Wikidata), alias matching, abbreviation mining
│   │   ├── hyde.py                      # Hypothetical Document Embeddings (10-K generator + RRF)
│   │   └── reranking.py                 # Cross-encoder reranking
│   ├── diagnostics/
│   │   ├── retrieval_runs.py            # First-stage multi-retriever execution & run serialization
│   │   ├── fusion.py                    # RRF and Min-Max Normalized CombSUM hybrid fusion
│   │   ├── coverage.py                  # Candidate union recall & retriever complementarity metrics
│   │   └── failure_records.py           # Automated missing-relevant-document failure extractor
│   ├── run_baseline.py                  # CLI: single-dataset dense retrieval + optional reranking
│   ├── run_benchmark.py                 # CLI: multi-dataset passage retrieval benchmark sweep
│   ├── run_finder_diagnostics.py        # CLI: Stage-1 hybrid fusion, expansion & coverage diagnostics
│   ├── run_finder_rerank.py             # CLI: Stage-2 title-aware reranking & validation gating
│   ├── run_long_context_benchmark.py    # CLI: large-model benchmark + one setup for all datasets (--unified, --sparse splade)
│   ├── extract_query_entities.py        # CLI: GLiNER company names in queries (separate Python 3.12 venv)
│   ├── build_query_keywords.py          # CLI: LLM search keywords for every labelled query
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

### 3.4 Stage-2 Context-Aware Reranking & Validation Gating (`src.run_finder_rerank`)

Rerank cached Stage-1 candidate pools (`dense`, `bm25`, `rrf`, or `combsum`) with title-aware candidate formatting, company/ticker filtering, and Stage-1 score interpolation:

```bash
# FinDER production pipeline: CombSUM pool + Title-Aware Reranker + Company Filter + 0.1 Score Fusion
uv run python -m src.run_finder_rerank \
  --dataset finder \
  --pool combsum \
  --combsum-alpha 0.20 \
  --include-title \
  --company-filter \
  --fusion-weight 0.1
```

### 3.5 FinDER Without a Hand Dictionary, on Large Models (`src.run_long_context_benchmark`)

LLM keywords, a company filter applied before the search, and a title-aware `bge-reranker-v2-m3`. The keywords and GLiNER company names are cached in `analysis/artifacts/finder_general/` for the 64 labelled queries, so no API key is needed. It needs a GPU; the Colab steps are in `docs/colab_runner.md` (Cell 7c):

```bash
uv run python -m src.run_long_context_benchmark \
  --datasets finder --dense D2 --rerank R3 --rerank-on D2 --finder-general \
  --device cuda --fp16 --embed-batch-size 16 --rerank-batch-size 4 --resume
```

### 3.6 One Setup for All Seven Datasets (`--unified`)

The same steps and weights on every dataset, with BM25 or SPLADE as the sparse search (Colab Cells 7d and 7e):

```bash
uv run python -m src.run_long_context_benchmark \
  --dense D2 --rerank R4 --rerank-on D2 --unified [--sparse splade] \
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
- **[06 — Long Passages, Cross-Dataset Transfer & Validation Gating](analysis/06_long_context_maxp_and_validation_gating.md)** — Working around the 512-token limit of the small reranker, cross-dataset transfer, and validation gating.

- **[07 — Large Embedder & Reranker Benchmark (BGE-M3 @ 2048, Reranker-v2-M3)](analysis/07_long_context_embedders_and_rerankers.md)** — Factorial model-vs-context study on all 7 datasets, paired-bootstrap CIs, failure budget, reranking ceiling and cost on a T4, plus the FinDER follow-up without a hand dictionary (section 11). Regenerate figures with `uv run python -m src.plot_long_context_analysis`. The benchmark runner itself lives on branch `worktree-long-context-colab`.

## Improvements

1. Using VectorIndexAutoRetriever to filter by metadata along with search query
2. Using 2 cross-encoder, lighter one for first 50 and second expensive one for top 10.
3. using different re -ranker for each corpora
4. how to do table extraction -- keep text about table, keep col header for each row