# Finance RAG Challenge — Retrieval Engineering & Experimentation Showcase

> **Portfolio & Engineering Overview:** This directory documents the end-to-end research, diagnostic instrumentation, failure analysis, and iterative architecture engineering for **Task 1 (Information Retrieval)** of the **ICAIF 2024 Finance RAG Challenge**.
>
> Rather than treating RAG as black-box prompt tuning, this project demonstrates an **evaluation-driven engineering workflow**: building reproducible baselines, decomposing errors into candidate-pool recall vs. ranking precision, running controlled single-variable ablations, logging negative results, and systematically raising retrieval quality from **0.3414 to 0.5738 nDCG@10 (+68% relative gain)**—and **0.6347 nDCG@10** with validation gating—on the hardest benchmark dataset (`FinDER`) using lightweight open-weight models (`110M` bi-encoder + `110M` cross-encoder).
>
> **Latest result:** one automatic setup, the same on all seven datasets, raises average nDCG@10 from **0.401 to 0.619** ([details](#one-setup-for-all-seven-datasets)).
>
> **On `FinDER` alone,** a version with no hand-written dictionary reaches **0.570 nDCG@10** on `FinDER`, about the same as the 0.574 that needed one ([Phase 6 follow-up](#phase-6-large-embedder--reranker-benchmark-on-all-7-datasets)).

---

## Table of Contents

1. [Project Scope & Problem Statement](#1-project-scope--problem-statement)
2. [Engineering & Evaluation Methodology](#2-engineering--evaluation-methodology)
3. [Executive Summary of Results](#3-executive-summary-of-results)
4. [Experiment Chronology & Deep-Dive Index](#4-experiment-chronology--deep-dive-index)
   - [Phase 0 & 1: Data Architecture, Baselines & Failure Diagnostics](#phase-0--1-data-architecture-baselines--failure-diagnostics)
   - [Phase 2: Preprocessing & Representation Ablations (What Failed & Why)](#phase-2-preprocessing--representation-ablations-what-failed--why)
   - [Phase 3: Bridging the Financial Vocabulary Gap (HyDE vs. LLM vs. Deterministic Maps)](#phase-3-bridging-the-financial-vocabulary-gap-hyde-vs-llm-vs-deterministic-maps)
   - [Phase 4: Hybrid Score Fusion (CombSUM) & Context-Aware Reranking](#phase-4-hybrid-score-fusion-combsum--context-aware-reranking)
   - [Phase 5: Long-Context MaxP Windowing, Cross-Dataset Transfer & Validation Gating](#phase-5-long-context-maxp-windowing-cross-dataset-transfer--validation-gating)
   - [Phase 6: Large Embedder & Reranker Benchmark on All 7 Datasets](#phase-6-large-embedder--reranker-benchmark-on-all-7-datasets)
   - [One Setup for All Seven Datasets](#one-setup-for-all-seven-datasets)
5. [Summary of Key Engineering Decisions](#5-summary-of-key-engineering-decisions)
6. [Architecture Evolution: Baseline vs. Final Pipeline](#6-architecture-evolution-baseline-vs-final-pipeline)
7. [Gap Analysis vs. Competition Leaderboard & Next Steps](#7-gap-analysis-vs-competition-leaderboard--next-steps)

---

## 1. Project Scope & Problem Statement

The **ICAIF 2024 Finance RAG Challenge** evaluates Retrieval-Augmented Generation systems across **seven financial datasets** totaling **32,225 pre-chunked corpus passages** and **4,669 evaluation queries** drawn from SEC 10-K filings, annual reports, and earnings releases.

- **Evaluated Task (Task 1 — Retrieval):** Given a financial query, retrieve and rank the **top 10** most relevant document chunks from the dataset's corpus.
- **Primary Evaluation Metric:** **nDCG@10** (Normalized Discounted Cumulative Gain at rank 10). Only the top 10 results count, and higher ranks receive logarithmic discounting (`1 / log2(rank + 1)`).
- **Development Constraint:** Competition organizers released **binary relevance labels (`qrels`) for ~30% of queries** (2,490 query-document pairs across all 7 datasets). All local evaluation metrics serve as high-signal diagnostic proxies on the labeled split.

### The Core Domain Challenges

1. **Severe Lexical & Semantic Asymmetry:** Queries in `FinDER` look like terse analyst search strings with stock tickers, typos, and shorthand jargon (*"MSFT remaining performance obligation"*, *"JnJ Mgmt overview"*, *"Which region contributes the most to the revenue of APPL?"*), whereas 10-K passages use formal GAAP terminology (*"executive officers of the registrant"*, *"purchases of property and equipment"*).
2. **Document Anonymity ("The Company" Problem):** Inside a 10-K filing chunk, the text almost always refers to the issuer as *"the Company"* rather than repeating *"Microsoft"* or *"Coupang"*. Company and section identity often live exclusively in the document's `title` metadata (`CPNG Farfetch Acquisition`, `ADBE OVERVIEW`).
3. **Cross-Company Contamination:** Because all 20 companies in `FinDER` (13,867 chunks) share identical 10-K boilerplate headers (*"Item 7. MD&A"*, *"Revenue Recognition"*, *"Share Repurchases"*), a retriever or reranker that loses company context ranks the wrong company's 10-K chunk at the top.
4. **Long Passages vs. Model Truncation:** While `FinDER` chunks average ~134 tokens, `FinQABench` chunks reach ~1,891 tokens at the 95th percentile—well beyond the 512-token hard positional limit of standard cross-encoders (`BAAI/bge-reranker-base`).

---

## 2. Engineering & Evaluation Methodology

A recurring mistake in RAG development is changing prompts, chunking, embeddings, and rerankers simultaneously while watching a single aggregate score. When the score drops, it is impossible to tell whether the first-stage retriever missed the document or the second-stage reranker demoted it.

To prevent blind iteration, we instrumented a **multi-metric diagnostic harness** before modifying any retrieval logic:

| Metric | Role in Our Engineering Workflow |
|---|---|
| **nDCG@10** | **Primary target metric** (matches Kaggle leaderboard). Measures both top-10 presence and exact rank ordering. |
| **MRR@10** | **Rank-1 precision signal.** Monotonic transform (`1 / rank`) of nDCG for single-relevant-doc queries. |
| **Recall@10** | **Top-10 coverage signal.** Measures whether relevant documents reach the top-10 window at all, regardless of order. |
| **Pool Recall@100** | **First-stage diagnostic ceiling.** Measures the fraction of ground-truth relevant chunks present in the top-100 candidate pool fed to the reranker. No reranker can recover a document missed at this stage. |
| **Union Pool Recall** | **Multi-retriever ceiling.** Measures total recall across the deduplicated union of Dense top-100 + BM25 top-100 (`~172` docs/query) to quantify true lexical-semantic complementarity. |

Every query error is automatically bucketed into a **3-Tier Failure Budget**:
- **Tier (a) First-Stage Recall Failure:** Relevant chunk is outside the top-100 pool (`Pool Recall@100` loss — unfixable by any reranker).
- **Tier (b) Ranking Failure:** Relevant chunk is inside the top-100 pool (`rank 11..100`) but fails to reach the top 10.
- **Tier (c) Ordering Polish:** Relevant chunk is inside the top 10 (`rank 2..10`) but not at rank 1.

> **Deep Dive:** Read [**01 — Dataset Architecture & Evaluation Methodology**](./01_dataset_and_evaluation_methodology.md) for the complete 7-dataset inventory, qrels cardinality breakdown, and failure classification taxonomy.

---

## 3. Executive Summary of Results

Our empirical investigation focused deeply on the three **Passage Retrieval** benchmarks (`FinDER`, `FinQABench`, `FinanceBench`), using `FinDER` (the largest and hardest passage corpus at 13,867 chunks) as our primary diagnostic testbed, and then verifying cross-dataset transfer on `FinQABench` and `FinanceBench`.

### Table 3.1 — End-to-End Progression on `FinDER` (64 Evaluable Queries, 103 Ground-Truth Pairs)

| Stage / Experiment | Category | Dense R@100 | BM25 R@100 | Union Pool Recall | First-Stage nDCG@10 | Final Pipeline nDCG@10 | Final Recall@10 | Failing Queries (Pool Misses) | Status |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| **0. Baseline (`trim`)** | Baseline | 0.8385 | 0.5234 | 0.8815 | 0.3414 | 0.3414 | 0.4969 | 12 / 64 | Baseline |
| **Naive Dense + Reranker** | Baseline | 0.8385 | — | — | 0.3414 | 0.2660 | 0.3625 | 12 / 64 | Rejected (−7.54 pp) |
| **Naive Hybrid RRF (k=60)** | Baseline | 0.8385 | 0.5234 | 0.8815 | 0.2694 | 0.2694 | 0.4102 | 12 / 64 | Rejected (−7.20 pp) |
| `collapse_whitespace` | Cleaning | 0.8385 | 0.5234 | 0.8815 | 0.3414 | 0.3414 | 0.4969 | 12 / 64 | No-op (Rejected) |
| `bge_prefix` (query instruction) | Representation | 0.8164 | 0.5234 | 0.8594 | 0.3451 | 0.3451 | 0.5203 | 13 / 64 | Pool Regressed (Rejected) |
| `table_normalize` (`#`/`\|` strip) | Cleaning | 0.8385 | 0.5234 | 0.8659 | 0.3500 | 0.3500 | 0.5125 | 12 / 64 | Neutral Pool (Optional) |
| `lemmatize` (WordNet) | Cleaning | 0.8281 | 0.5156 | 0.8672 | 0.3661 | 0.3661 | 0.4969 | 13 / 64 | Pool Regressed (Rejected) |
| **HyDE (`gpt-4o-mini` + RRF)** | Query Gen | 0.8945 | 0.5234 | 0.9219 | 0.3457 | 0.3457 | 0.5297 | 10 / 64 | Useful with no hand work (Step 2 scored higher) |
| **Step 1: Title-Aware BM25** | Indexing Fix | 0.8385 | **0.5570** | 0.8815 | 0.3645 | 0.3645 | 0.4969 | 12 / 64 | **Adopted** |
| **Step 2: Deterministic Expansion** | Query Expansion | **0.9344** | **0.6802** | **0.9708** | 0.3829 | 0.3829 | 0.5714 | **6 / 64** | **Adopted** |
| LLM Expansion v1 (8–12 kw) | Query Expansion | 0.9128 | 0.7148 | 0.9349 | 0.3507 | 0.3507 | 0.5417 | 8 / 64 | Close to Step 2 on recall, no hand work |
| LLM Expansion v2 (5–8 kw) | Query Expansion | 0.8932 | 0.7122 | 0.9180 | 0.3471 | 0.3471 | 0.5312 | 10 / 64 | Below v1 |
| **Step 3: CombSUM Fusion (α=0.20)** | Hybrid Fusion | 0.9344 | 0.6802 | 0.9708 | **0.3869** | 0.3869 | 0.5870 | 6 / 64 | **Adopted** (R@100=0.9474) |
| **Step 4: Title Rerank + 0.1 Fusion**| Reranking | 0.9344 | 0.6802 | 0.9708 | 0.3869 | **0.5537** | **0.7482** | 6 / 64 | **Adopted** (+16.68 pp) |
| **Step 5: + Company/Ticker Filter** | Post-Filter | 0.9344 | 0.6802 | 0.9708 | 0.3869 | **0.5738** | **0.7690** | 6 / 64 | **Adopted** (+2.01 pp) |
| Step 6: + MaxP Windowing (448/224)| Long-Context | 0.9344 | 0.6802 | 0.9708 | 0.3869 | 0.5714 | 0.7846 | 6 / 64 | Dataset-Specific |
| **Step 7: + Validation Gate** | Selection Gate | 0.9344 | 0.6802 | 0.9708 | 0.3869 | **0.6347** | **0.8237** | 6 / 64 | **Upper Bound (+29.33 pp)** |
| **No hand dictionary, 110M models** (`gpt-6-luna` keywords + GLiNER filter) | General pipeline | 0.8971 | 0.8451 | 0.9544 | 0.4312 | **0.5640** | 0.7404 | — | **Adopted as the general baseline** |
| **No hand dictionary, large models** (`bge-m3` + `reranker-v2-m3`, filter before search) | General pipeline | — | — | — | 0.5049 | **0.5699** | 0.7599 | — | **Best general result** ([07, section 11](./07_long_context_embedders_and_rerankers.md)) |

### Table 3.2 — Cross-Dataset Generalization (`FinDER`, `FinQABench`, `FinanceBench`)

| Pipeline Stage | FinDER nDCG@10 | FinDER Recall@10 | FinQABench nDCG@10 | FinQABench Recall@10 | FinanceBench nDCG@10 | FinanceBench Recall@10 |
|---|---:|---:|---:|---:|---:|---:|
| **Original Dense Baseline** | 0.3414 | 0.4969 | 0.8964 | 0.9667 | 0.7660 | 1.0000 |
| **Original Naive Dense + Reranker** | 0.2660 | 0.3625 | 0.8280 | 0.9333 | 0.5480 | 0.7000 |
| **Step 2: Deterministic Expansion** | 0.3767 | 0.5714 | 0.9105 | 1.0000 | 0.7735 | 1.0000 |
| **Step 3: CombSUM Hybrid (α=0.20)** | 0.3869 | 0.5870 | **0.9231** | **1.0000** | **0.7876** | **1.0000** |
| **Step 4: Title Rerank + 0.1 Fusion** | 0.5537 | 0.7482 | 0.8413 | 0.9667 | 0.7499 | 0.9778 |
| **Step 5: + Company Filter (FinDER)** | **0.5738** | **0.7690** | — | — | — | — |
| **Step 6: + MaxP (448/224)** | 0.5714 | 0.7846 | 0.8590 | 0.9667 | 0.6552 | 0.9778 |
| **Step 7: Dataset-Level Gate (No Test Labels)** | **0.5738** | **0.7690** | **0.9231** | **1.0000** | **0.7876** | **1.0000** |
| **Step 7: Per-Query Validation Gate (Oracle)** | **0.6347** | **0.8237** | **0.9587** | **1.0000** | **0.8933** | **1.0000** |

### Table 3.3 — Phase 6: Large Models Across All 7 Datasets (nDCG@10, local qrels)

D0 = `bge-base@512`, D1 = `bge-m3@512`, D2 = `bge-m3@2048`. Reranker columns are the best of `bge-reranker-v2-m3@2048` (R4) and the first stage, evaluated on the same sampled queries (see [07](./07_long_context_embedders_and_rerankers.md)).

| Dataset | D0 | D2 | Dense gain | First stage → +R4 rerank (same queries) |
|---|---:|---:|---:|---|
| FinQABench | 0.896 | 0.959 | +6.2 pp | 0.959 → 0.877 (rerank hurts) |
| FinanceBench | 0.774 | 0.827 | +5.3 pp | 0.827 → 0.729 (rerank hurts) |
| FinDER | 0.341 | 0.433 | +9.2 pp | 0.433 → 0.392 (rerank hurts) |
| TAT-QA | 0.273 | 0.307 | +3.4 pp | 0.334 → **0.481** |
| FinQA | 0.231 | 0.332 | +10.1 pp | 0.300 → **0.463** |
| ConvFinQA | 0.239 | 0.341 | +10.2 pp | 0.341 → **0.549** |
| MultiHiertt | 0.067 | 0.079 (D1: 0.089) | +1.3 pp | 0.083 (D1) → 0.121 |
| **Macro (7)** | **0.403** | **0.468** | **+6.5 pp** | |

---

## 4. Experiment Chronology & Deep-Dive Index

Each phase of our engineering process is documented in a dedicated deep-dive report linked below. Each report details the hypothesis, technical mechanism, mathematical formulation, variations tested, failure cases inspected, and architectural conclusion.

---

### Phase 0 & 1: Data Architecture, Baselines & Failure Diagnostics

- **Deep Dive 1:** [**01 — Dataset Architecture & Evaluation Methodology**](./01_dataset_and_evaluation_methodology.md)
- **Deep Dive 2:** [**02 — Baselines, The Reranker Paradox & Candidate Coverage Diagnostics**](./02_baseline_and_failure_diagnostics.md)

**What we did:**
We benchmarked five standard retrieval architectures across `FinDER`, `FinQABench`, and `FinanceBench`:
1. Dense retrieval (`BAAI/bge-base-en-v1.5`, top-100)
2. Dense + Cross-Encoder Reranker (`BAAI/bge-reranker-base`, top-100 → top-10)
3. Sparse Keyword retrieval (`BM25Okapi`, alphanumeric tokenizer, top-100)
4. Sparse BM25 + Cross-Encoder Reranker
5. Equal-Weight Reciprocal Rank Fusion (`RRF`, `k=60`) over Dense + BM25

**What we discovered (and why it surprised us):**
- **Discovery 1 — The "Reranker Paradox":** Adding `bge-reranker-base` on top of Dense retrieval **degraded every single dataset** (`FinDER` −7.5 pp, `FinQABench` −6.8 pp, `FinanceBench` −21.8 pp). Yet the **exact same reranker massively improved BM25** (`FinDER` +11.8 pp / +88%, `FinanceBench` +31.1 pp / +157%).
  - *Engineering Diagnosis:* This proved the reranker model was not broken—its scoring was noisy due to **missing document title metadata** and **512-token truncation**. A noisy ranker improves a very weak ordering (BM25) but damages a strong ordering (Dense).
- **Discovery 2 — Why BM25 & Equal-Weight RRF Failed on `FinDER`:** We initially hypothesized BM25 would excel on `FinDER`'s ticker and jargon queries. Instead, BM25 achieved only **0.5234 Pool Recall@100** (vs. **0.8385** for Dense) because queries use tickers (`MSFT`, `CPNG`) while passage bodies use prose (`Microsoft`, `Coupang`, `the Company`). Equal-weight RRF polluted the strong Dense ranking with noisy BM25 ranks, dropping `nDCG@10` from 0.3414 to 0.2694.
- **Discovery 3 — Decomposing the Headroom:** Using `Pool Recall@100`, we proved that `FinQABench` and `FinanceBench` already had **100% candidate pool recall** at Stage 1 (zero retrieval failures; 100% of remaining loss was ranking). `FinDER`, by contrast, suffered a bimodal failure distribution: **12 of 64 queries (25 relevant doc instances)** missed the top-100 candidate pool entirely.

---

### Phase 2: Preprocessing & Representation Ablations (What Failed & Why)

- **Deep Dive 3:** [**03 — Preprocessing, Text Normalization & Prefix Ablations**](./03_preprocessing_and_representation_ablations.md)

**What we did:**
Before reaching for complex LLMs or new models, we tested four low-cost text-cleaning and representation hypotheses on `FinDER` (keeping all other variables frozen):
1. **`collapse_whitespace`:** Normalizing multi-space and newline runs in documents and queries.
2. **`bge_prefix`:** Prepending BGE's asymmetric query instruction (`"Represent this sentence for searching relevant passages: "`) to queries at retrieval time.
3. **`table_normalize`:** Stripping embedded markdown table delimiters (`####`, `|`) so cell values become clean tokens.
4. **`lemmatize`:** Reducing verbs and nouns to WordNet root forms while protecting uppercase tickers (`MSFT`, `JNJ`) and numbers.

**Why we tried them & how they worked:**
- **`collapse_whitespace` → Exact No-Op (0.00 pp change):** Direct corpus inspection revealed only 77 of 13,867 chunks (0.6%) changed at all, and 0.0% changed their token sequence because markdown tables in `FinDER` use `#` and `|` delimiters rather than whitespace runs.
- **`bge_prefix` → Net Negative for Pool Recall (−2.21 pp Dense R@100):** While top-10 ranking nudged up slightly (+0.37 pp nDCG@10), deep pool recall dropped from 0.8385 to 0.8164. BGE's instruction prefix is trained for natural-language sentences; applying it to terse keyword queries (`"CPNG free cash flow"`) shifted query vectors away from unprefixed passage vectors.
- **`table_normalize` → Helpful for Top-10 (+0.86 pp Dense nDCG@10), Neutral on Pool Recall:** Stripping `####` subword noise sharpened the top 10 but recovered zero missing documents from the 12 failing queries, and was a 100% no-op for BM25 (whose regex tokenizer `[a-z0-9]+` already ignored punctuation).
- **`lemmatize` → Best Standalone First-Stage nDCG (+2.47 pp to 0.3661), Hurts Reranker Pool (−1.04 pp R@100):** Merging morphological variants helped top-page ranking, but lowercasing destroyed entity case distinctions (*"Apple"* vs. *"apple"*) and narrowed deep candidate diversity.

**Takeaway:** Token-level surface cleaning cannot bridge a conceptual vocabulary gap (`"Who runs berkshire"` ↔ `"Executive officers of Berkshire Hathaway"`).

---

### Phase 3: Bridging the Financial Vocabulary Gap (HyDE vs. LLM vs. Deterministic Maps)

- **Deep Dive 4:** [**04 — Query Expansion, Metadata Symmetry & HyDE**](./04_query_expansion_and_hyde.md)

**What we did:**
Having proven that surface normalization cannot recover the 25 missing relevant documents on `FinDER`, we targeted the **structural metadata bug** and the **query-corpus vocabulary gap** across four experiments:
1. **Step 1 — Title-Aware BM25 (`include_title=True`):** Prepending `metadata["title"]` to each chunk before BM25 tokenization to match LlamaIndex's `DenseIndexer` behavior.
2. **HyDE (Hypothetical Document Embeddings):** Prompting `openai/gpt-4o-mini` to write a realistic 10-K excerpt for each query, embedding the hypothetical passage, and fusing it with the original query via RRF (`include_original=True`).
3. **Step 2 — Deterministic Entity & Jargon Expansion:** A curated, zero-hallucination lookup map covering all 20 `FinDER` company aliases/tickers/typos (`APPL` → `AAPL Apple Inc.`, `JnJ` → `Johnson & Johnson JNJ`) and high-frequency financial jargon (`Capex` → `capital expenditures purchases of property and equipment`, `Mgmt` → `management executive officers of the registrant`, `headcount` → `workforce employees`).
4. **LLM Keyword Expansion (v1 loose prompt & v2 constrained prompt):** Prompting `gpt-4o-mini` to append 10-K line items and synonyms per query.

**How they worked:**
- **Title-Aware BM25** immediately lifted BM25 `Recall@100` by **+3.36 pp** (0.5234 → 0.5570) at zero runtime cost.
- **HyDE** was our first breakthrough above the dense baseline, lifting Dense `Recall@100` by **+5.60 pp** (0.8385 → 0.8945) and fully fixing 4 zero-hit queries (`q00034`, `q00123`, `q00204`, `q00210`). However, we caught a subtle regression on multi-document queries (`q00165`, 12 relevant docs) where a single hypothetical passage narrowed topical diversity.
- **Deterministic Expansion scored highest at this stage:**
  - Dense `Recall@100` jumped **+9.59 pp** (`0.8385 → 0.9344`).
  - BM25 `Recall@100` jumped **+15.68 pp** over baseline (`0.5234 → 0.6802`).
  - Deduplicated Union Pool Recall reached **0.9708** (up from 0.8815).
  - Failing queries dropped in half from **12 → 6**, and missing document instances dropped by **72% (25 → 7)**.
- **LLM keywords came close to the dictionary without any hand work:** They helped sparse BM25 more (+3.46 pp), and their Dense Recall@100 was 2.16 pp (v1) and 4.12 pp (v2) below deterministic expansion. The dictionary has an advantage here: it was written after reading these same 64 queries, where one query is worth about 1.6 pp of recall. Inspecting the cached JSON outputs revealed two classic LLM failure modes: (1) injecting generic 10-K section headers (*"Risk Factors"*, *"Management's Discussion and Analysis"*) that diluted the dense vector, and (2) entity hallucination (generating *"NVIDIA Corporation NVDA"* on a query about *Visa*).
- **A stronger LLM closed most of the gap:** With `gpt-6-luna` keywords and a GLiNER company filter, the full pipeline on the same 110M models scores **0.564**, against 0.574 with the dictionary (doc 04, sections 7 and 8). We carry this version forward because a hand-written list does not transfer to a new corpus.

---

### Phase 4: Hybrid Score Fusion (CombSUM) & Context-Aware Reranking

- **Deep Dive 5:** [**05 — Hybrid Score Fusion (CombSUM) & Context-Aware Reranking**](./05_hybrid_fusion_and_reranking_pipeline.md)

**What we did:**
With first-stage candidate coverage reaching **97.1% union recall**, we rebuilt the fusion and reranking stages from the ground up:
1. **Step 3 — Min-Max Normalized CombSUM Fusion (`α` sweep):** Replaced rank-only equal-weight RRF with score-aware convex combination (`fused = (1 - α) * dense_norm + α * bm25_norm`), sweeping `α ∈ {0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50}`.
2. **Step 4 — Title-Aware Cross-Encoder Reranking + Score Interpolation (`β` sweep):** Fixed the reranker context starvation by prepending `title\n` to candidate passages (`BAAI/bge-reranker-base`, `max_length=512`), and swept first-stage score fusion weights `β ∈ {0.0, 0.1, 0.2, 0.3, 0.5}`.
3. **Step 5 — Reranker Input Ablations & Bidirectional Company Filtering:** Tested whether the cross-encoder prefers raw or expanded queries, whether stripping table markdown helps reranking, and added a deterministic company/ticker filter matching query entities against `corpus_id` prefixes.

**How they worked:**
- **CombSUM (`α = 0.20`) beat RRF by +9.87 pp nDCG@10 (`0.3869 vs. 0.2882`) and +3.91 pp Recall@100 (`0.9474 vs. 0.9083`):** Because Dense retrieval is much stronger than BM25 (0.93 vs. 0.68 recall), weighting normalized scores 80/20 preserves dense similarity magnitudes while allowing high-confidence BM25 hits to boost candidates into the top 100.
- **Prepending `title\n` to reranker inputs produced a +22.62 pp nDCG@10 swing (`0.3135 → 0.5397`):** This directly confirmed and resolved our Phase 1 Reranker Paradox. Once the cross-encoder could see `MSFT...` or `CPNG...` in the title instead of bare `"the Company"` prose, it transformed from a liability (−7.34 pp) into our single largest ranking gain (+15.28 pp over Stage 1).
- **Blending 10% First-Stage Score (`0.9 * rerank_norm + 0.1 * combsum_norm`)** lifted `nDCG@10` further to **0.5537** and cut zero-hit queries from 16 to 13 by breaking cross-encoder ties with global bi-encoder/BM25 consensus.
- **Asymmetric Query Routing + Company Filtering lifted `nDCG@10` to 0.5738:** We discovered that passing keyword-expanded queries into the cross-encoder *hurt* fused precision (`0.5537 → 0.5337`) because appended synonyms diluted token-level cross-attention. Keeping the raw query for the reranker while applying deterministic **company/ticker filtering** eliminated cross-company false positives (`BRK.A` and `META` passages on `Microsoft` queries), lifting `FinDER` `nDCG@10` to **0.5738** (`Recall@10 = 0.7690`, zero-hit queries down from 29 at baseline to 11).

---

### Phase 5: Long-Context MaxP Windowing, Cross-Dataset Transfer & Validation Gating

- **Deep Dive 6:** [**06 — Long-Context MaxP Windowing, Cross-Dataset Transfer & Validation Gating**](./06_long_context_maxp_and_validation_gating.md)

**What we did:**
Finally, we addressed the 512-token cross-encoder context limit and tested how our entire pipeline generalizes across `FinDER`, `FinQABench`, and `FinanceBench`:
1. **Step 6 — MaxP Sliding-Window Reranking (448-token window, 224-token stride):** Split long candidate passages into overlapping windows under the 512-token limit, giving `bge-reranker-base` an effective **2,048+ token view** and taking the maximum window score per document (`MaxP`).
2. **Step 7 — Validation Gating (Per-Query Oracle vs. Dataset-Level Routing):** Evaluated a selection gate that chooses between first-stage CombSUM and second-stage Fused Reranking based on validation performance.

**How they worked:**
- **MaxP behavior is strictly governed by corpus length distributions:**
  - On **`FinQABench`** (long chunks: 15% > 512 tokens, p95 ≈ 1,891 tokens), MaxP improved fused `nDCG@10` from **0.8413 → 0.8590** (+1.77 pp) by rescuing answers buried past token 512.
  - On **`FinDER`** (short chunks: mean 134 tokens, only 2.6% > 512 tokens), MaxP was neutral (**0.5738 vs. 0.5714**).
  - On **`FinanceBench`** (moderate chunks: mean 352 tokens), MaxP **hurt** (`0.7499 → 0.6552`) because isolated sub-windows with generic financial phrasing outscored the holistic passage.
- **First-Stage Improvements Generalized Across Every Dataset:** Title-aware BM25 + deterministic expansion + CombSUM (`α=0.20`) improved first-stage `nDCG@10` across the board:
  - `FinDER`: `0.3414 → 0.3869` (+4.55 pp)
  - `FinQABench`: `0.8964 → 0.9231` (+2.67 pp, with **1.0000 Recall@10**)
  - `FinanceBench`: `0.7660 → 0.7876` (+2.16 pp, with **1.0000 Recall@10**)
- **Validation Gating Unlocks Massive Headroom:**
  - Using a **Dataset-Level Validation Gate** (zero test-time label leakage; routes each dataset to its validation winner), we achieve **0.5738** on `FinDER`, **0.9231** on `FinQABench`, and **0.7876** on `FinanceBench`.
  - Using a **Per-Query Oracle Gate** (measuring the exact upper bound of a query-level confidence router), scores reach **0.6347** on `FinDER` (+29.33 pp over baseline), **0.9587** on `FinQABench` (+6.23 pp), and **0.8933** on `FinanceBench` (+12.73 pp).

---

### Phase 6: Large Embedder & Reranker Benchmark on All 7 Datasets

- **Deep Dive 7:** [**07 — Large Embedder & Reranker Benchmark (BGE-M3 @ 2048, Reranker-v2-M3)**](./07_long_context_embedders_and_rerankers.md)

**What we did:**
Extended the study from 3 passage datasets to all 7 (including the four table-heavy sets) with a factorial design that separates *model* from *context window*: dense `D0→D1→D2` (`bge-base@512` → `bge-m3@512` → `bge-m3@2048`) and rerank `R1→R3→R4` (`reranker-base@512` → `reranker-v2-m3@512` → `reranker-v2-m3@2048`) plus MaxP (`R2`). Ran on a Colab T4 with paired bootstrap CIs, a failure budget and a cost ledger.

**What we found:**
- **Model beats window for embeddings:** ~83% of the +6.5 pp macro dense gain is the model (D0→D1); the 2048 window adds +1.1 pp macro but roughly halves first-stage misses on FinQA/ConvFinQA, and *hurts* MultiHiertt (−0.9 pp, significant).
- **Reranking flips sign by dataset family:** +4 to +21 pp on table datasets (all significant), −4 to −29 pp on passage datasets. A stronger reranker (R3/R4) narrows but does not remove the passage loss — our Phase 5 prediction that it would was **wrong**.
- **Table gains are a context effect, passage gains a model effect:** R1→R3 is ~0 on tables but +7–15 pp on FinDER/FinanceBench; R3→R4 is +10 pp on FinQA/ConvFinQA and ~0 on passages.
- **The remaining ceiling is candidate depth:** on ConvFinQA, R4 Recall@10 equals pool recall@30 (0.675) while depth 100 would allow 0.818.
- **Cost:** `MaxP + small reranker` gives 91% of R4's table gain at about half the latency (~720 ms vs ~1,380 ms per 30 candidates on a T4).

**Follow-up on FinDER (doc 07, section 11):** we put the full pipeline on the large models without the hand dictionary: LLM keywords, BM25, a GLiNER company filter applied before the search, and a title-aware reranker. It scores **0.570 nDCG@10** with R3, against 0.433 for plain `bge-m3` (+13.7 pp, 95% CI +5.6 to +21.6).
- The reranker loss on FinDER came from the setup, not the model. The same reranker costs 3.8 pp on plain text and adds 6.5 pp in the full pipeline.
- The large models add little here: the closest 110M-model run scores 0.564, and the hand dictionary on the small models is still the highest at 0.574.
- This is 64 queries on one dataset, and the company list comes from the FinDER ids.

---

### One Setup for All Seven Datasets

- **Full tables and analysis:** [**07, section 12**](./07_long_context_embedders_and_rerankers.md#12-follow-up-one-setup-for-all-seven-datasets)

**What we did:**
We ran one fixed pipeline on every dataset, once with BM25 and once with SPLADE. Nothing is hand-written or set per dataset:
1. `gpt-6-luna` keywords are added to the search query.
2. `bge-m3@2048` and BM25 (or SPLADE) are fused with CombSUM, 0.8 / 0.2.
3. If the query names a year, passages that mention only other years are dropped. Passages with no year stay.
4. `bge-reranker-v2-m3@2048` scores the top 100 with the original query and the title where there is one, blended 0.9 / 0.1 with the search score.

There is no company filter here, because few queries outside `FinDER` name a company.

nDCG@10, with every column scored on the same queries:

| Dataset | Queries | Baseline (`bge-base`) | Previous best, setup per dataset | One setup, before rerank | **One setup, BM25** | One setup, SPLADE | BM25 vs. previous best (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| FinQA | 200 | 0.222 | 0.463 | 0.364 | **0.629** | 0.580 | +0.166 [+0.120, +0.213] |
| ConvFinQA | 126 | 0.239 | 0.549 | 0.391 | **0.681** | 0.650 | +0.132 [+0.073, +0.189] |
| TAT-QA | 200 | 0.269 | 0.481 | 0.347 | **0.523** | 0.502 | +0.043 [+0.009, +0.080] |
| MultiHiertt | 200 | 0.063 | 0.121 | 0.075 | **0.180** | 0.148 | +0.059 [+0.039, +0.081] |
| FinanceBench | 45 | 0.774 | 0.827 | 0.869 | 0.897 | **0.903** | +0.069 [+0.015, +0.121] |
| FinDER | 64 | 0.341 | **0.570** | 0.441 | 0.542 | 0.544 | -0.027 [-0.054, -0.005] |
| FinQABench | 30 | 0.896 | **0.959** | 0.950 | 0.877 | 0.877 | -0.081 [-0.145, -0.029] |
| **Average** | | 0.401 | 0.567 | 0.491 | **0.619** | 0.601 | |

**What we found:**
- **One setup beats seven hand-picked ones on average,** 0.619 against 0.567, and on five of the seven datasets.
- **BM25 is the default.** It beats SPLADE by 2 to 5 pp on all four table datasets, and every one of those gaps is significant. The two are about equal on the passage datasets. SPLADE reads only the first 512 tokens, which may be the reason, but we have not tested it.
- **More relevant passages reach the reranker.** On the table datasets, pool recall@100 rises:

| Dataset | Plain `bge-m3` | One setup, BM25 | One setup, SPLADE |
|---|---:|---:|---:|
| FinQA | 0.755 | 0.950 | 0.855 |
| ConvFinQA | 0.817 | 0.952 | 0.905 |
| TAT-QA | 0.790 | 0.895 | 0.845 |
| MultiHiertt | 0.155 | 0.227 | 0.191 |

**What did not work:**
- **`FinDER` lost 2.7 pp** against the version with a company filter. That version also used the 512-token reranker, so the filter is the main difference but not the only one.
- **Reranking still hurts `FinQABench`,** 0.950 to 0.877. We kept it on: switching it off for one dataset because of 30 queries would be tuning to the labels.
- **`MultiHiertt` is still weak.** 77% of its relevant passages never reach the reranker.

**Limits:** the earlier reranked table runs read 30 passages and this one reads 100, so the gain comes from better search and deeper reranking together. On three of the four table datasets both were needed ([07, section 12](./07_long_context_embedders_and_rerankers.md#12-follow-up-one-setup-for-all-seven-datasets)), but we did not measure how much each one adds. All seven datasets are financial, so this says nothing yet about other domains. The run is `--unified` in `src/run_long_context_benchmark.py` (Colab Cells 7d and 7e).

---

## 5. Summary of Key Engineering Decisions

| Engineering Question | What We Tested | Outcome & Architectural Rule Learned |
|---|---|---|
| **Why did the reranker initially hurt dense retrieval?** | Dense ± Reranker vs. BM25 ± Reranker across 3 datasets | **Context Starvation:** The reranker lacked `title` metadata (`"the Company"` problem) and truncated long chunks at 512 tokens. Always give the reranker at least as much metadata context as the first-stage retriever. |
| **Does surface text cleaning fix retrieval misses?** | `collapse_whitespace`, `table_normalize`, `lemmatize`, `bge_prefix` | **No for Pool Recall:** Surface normalization can sharpen top-10 ordering (+0.86 to +2.47 pp), but recovers zero missing documents when the gap is entity/jargon vocabulary mismatch. |
| **Dictionary vs. LLM for query expansion?** | Deterministic 20-company/jargon map vs. `gpt-4o-mini` keywords (v1/v2) vs. HyDE | **About equal in the final score, so use the LLM:** The dictionary gave the best recall (+9.59 pp Dense R@100), but it was written from these queries and covers 20 companies. `gpt-6-luna` keywords reach 0.564 to 0.570 final nDCG@10 against 0.574, with no hand work. |
| **Should the reranker see the expanded query?** | Raw query vs. Deterministic-expanded query in `CrossEncoderReranker` | **Asymmetric Query Routing:** Expand queries for Stage 1 (broad recall), but pass the **clean original query** to Stage 2 (precise cross-attention). |
| **How should asymmetric retrievers be fused?** | Equal-weight RRF (`k=60`) vs. Min-Max CombSUM (`α` sweep `0.00..0.50`) | **Score-Based Weighted Fusion:** When Dense is much stronger than BM25 (`0.93` vs `0.68` recall), Min-Max CombSUM (`α=0.20`) beats rank-only RRF by +9.87 pp nDCG@10. |
| **Does sliding-window MaxP help everywhere?** | 448-token window / 224 stride across `FinDER`, `FinQABench`, `FinanceBench` | **Gated by Chunk Length:** Only enable MaxP when corpus p95 length significantly exceeds the reranker's positional limit (`FinQABench`). Otherwise, windowing introduces local false-positive noise. |
| **Is the gain from a bigger model or a longer window?** | Factorial `D0/D1/D2` and `R1/R3/R4` over 7 datasets with paired CIs | **Vary one factor at a time:** embeddings gain mostly from the model; table-dataset reranking gains from context (R3→R4 +10 pp, R1→R3 ≈ 0). A combined swap would have hidden this. |
| **Should rerankers run on every dataset?** | Plain R1–R4 vs first stage, same sampled queries | **No — gate by dataset family.** Rerank table datasets (+4 to +21 pp); skip or use the title-aware variant on passage datasets (−4 to −29 pp). |
| **Is a longer embedding window always better?** | D1 (512) vs D2 (2048) | **No.** Only when chunks are long *and* single-topic (FinQA/ConvFinQA). MultiHiertt degrades; keep D1 there. |
| **Where should the company filter go?** | After the top-100 cut vs. before the search, same keywords, `bge-base` | **Before the search.** Pool recall@100 rises from 0.915 to 0.958, because other companies no longer fill the pool. A wrong company cannot be repaired later, so search everything when no company is found. |
| **How should company names be matched?** | Hand list vs. GLiNER + Wikidata aliases + edit distance | **Map both sides to one company.** The right company is found on 62 of 64 queries, against 56. Edit distance needs limits: 1 error up to 5 letters, 2 above, and only for words not in the corpus. |
| **BM25 or SPLADE?** | The same setup with each, on all 7 datasets | **BM25.** It is 2 to 5 pp better on the four table datasets, about equal on the rest, and cheaper. |
| **One setup, or one per dataset?** | One fixed pipeline vs. the earlier best per dataset | **One setup.** Average 0.619 vs. 0.567, with nothing tuned per dataset. |
| **Do larger models help once the pipeline is right?** | 110M models vs. `bge-m3` + `bge-reranker-v2-m3` on `FinDER` | **Very little here:** 0.564 vs. 0.570. The keywords, filter and title-aware reranking matter more than model size. |

---

## 6. Architecture Evolution: Baseline vs. Final Pipeline

### Initial Naive Pipeline (`FinDER` nDCG@10: `0.3414` Dense / `0.2660` Reranked)

```text
Raw Query ──► BGE-base Dense Index (title + text) ──► Top-100 ──┐
                                                                ├──► Equal-Weight RRF (0.2694)
Raw Query ──► BM25 Index (text only — title bug!) ──► Top-100 ──┘
                    │
                    ▼
        Cross-Encoder Reranker (text only — no title, 512-tok cut) ──► 0.2660 nDCG@10
```

### Final Engineered Pipeline (`FinDER` nDCG@10: `0.5738` Production / `0.6347` Gated)

```text
Raw Query ("JnJ Mgmt overview")
   │
   ├──► [Stage 1: Deterministic Entity & Jargon Expander]
   │    ("JnJ Mgmt overview Johnson & Johnson JNJ management executive officers of the registrant")
   │       │
   │       ├──► Dense Retriever (BGE-base, title + text) ──► Top-100 (Min-Max Normalized × 0.80) ─┐
   │       │                                                                                      ├──► CombSUM Pool (R@100 = 0.9474)
   │       └──► Title-Aware BM25 (title + text)          ──► Top-100 (Min-Max Normalized × 0.20) ─┘
   │                                                                                                     │
   └──► [Stage 2: Clean Raw Query Routing + Bidirectional Company/Ticker Filter] ◄───────────────────────┘
           │
           ▼
        Title-Aware Cross-Encoder (bge-reranker-base on "title\ntext", optional MaxP for long corpora)
           │
           ▼
        Score Interpolation (0.90 × Reranker_Norm + 0.10 × CombSUM_Norm) + Validation Gate
           │
           ▼
        Final Ranked Top-10 Chunks (0.5738 Un-gated / 0.6347 Gated nDCG@10)
```

### Current General Pipeline, No Hand-Written Dictionary (`FinDER` nDCG@10: `0.5699`)

```text
Raw Query ("Any other concentration risks observed from Nvidia`s financials?")
   │
   ├──► LLM keywords (gpt-6-luna, cached) ──► expanded query for the search
   ├──► GLiNER + Wikidata aliases ──► company (NVDA)
   │       └── nothing found: edit distance for typos ("appl" → AAPL), else search every company
   ▼
Search only that company's passages (tagged from their titles)
   ├── Dense bge-m3 ──► Top-100 × 0.80 ─┐
   └── Title-Aware BM25 ──► Top-100 × 0.20 ─┴──► CombSUM Top-100 (R@100 = 0.9271, nDCG@10 = 0.5049)
   ▼
Title-Aware Cross-Encoder (bge-reranker-v2-m3 @ 512, raw query)
   ▼
0.90 × Reranker_Norm + 0.10 × CombSUM_Norm ──► Top-10 (0.5699 nDCG@10)
```

The company list still comes from the `FinDER` ids, and only `FinDER` and `FinanceBench` have titles, so the company filter is not yet proven on another corpus. The version without it [runs on all seven](#one-setup-for-all-seven-datasets).

---

## 7. Gap Analysis vs. Competition Leaderboard & Next Steps

The **2nd-place solution** in the ICAIF 2024 Finance RAG Challenge reported a `FinDER` local validation score of **~0.658 nDCG@10** using heavyweight models (`dunzhang/stella_en_1.5B_v5` 1.5B-parameter embedder + `BAAI/bge-reranker-v2.5-gemma2-lightweight` 9B-parameter LLM reranker) and top-500 candidate depth.

Our modular architecture reaches **0.5738 nDCG@10** (and **0.6347** with per-query gating) using **10×–80× smaller models** (`110M` `bge-base-en-v1.5` + `110M` `bge-reranker-base`) and top-100 depth.

> **Update (Phase 6):** the proposed drop-in model upgrade was run — see [Table 3.3](#table-33--phase-6-large-models-across-all-7-datasets-ndcg10-local-qrels) and [07](./07_long_context_embedders_and_rerankers.md). `bge-m3@2048` lifted FinDER dense-only to 0.433 (vs 0.387 hybrid stage-1), but plain `bge-reranker-v2-m3` still hurts passage datasets. With the full pipeline on top, the large models reach 0.570 on FinDER without the hand dictionary, about the same as the 110M models. A bigger backbone alone (step 1) is therefore unlikely to close the gap.

### Concrete Next Steps to Close the Final ~8 pp Gap

1. **Backbone Model Scaling (partly done):** `bge-m3` and `bge-reranker-v2-m3` were tested in Phase 6 and add little on `FinDER`. Still untested: swap `bge-base-en-v1.5` (`110M`) for `BAAI/bge-large-en-v1.5` (`335M`) or `dunzhang/stella_en_1.5B_v5` (`1.5B`).
2. **Label-Free Confidence Gating:** Replace the per-query oracle gate with a test-time confidence router based on Stage-1 score entropy (e.g., invoke the cross-encoder only when the top-1 vs. top-5 CombSUM score margin is below a calibrated threshold `τ`, or when a company filter matches).
3. **Tabular & Multi-Hop Extension (partly done):** The hybrid pipeline now [runs on all four table datasets](#one-setup-for-all-seven-datasets). Still open: `MultiHiertt`, where most relevant passages miss the top 100. Options are matching word by word with the ColBERT mode of `bge-m3` (considered, not tested yet), and indexing table rows with their headers.
4. **Company Filter Beyond `FinDER`:** The pipeline without the filter now runs everywhere. Still open: build the company list from the documents instead of the ids, and test the filter on `FinanceBench`, which also has titles.
5. **Ranking Failures on `FinDER`:** 10 of the 13 zero-hit queries have a relevant passage in the pool that is ranked below 10. Inspect these before changing any model.
