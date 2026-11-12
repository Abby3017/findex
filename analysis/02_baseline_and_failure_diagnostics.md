# 02 — Phase 1: Baselines, The Reranker Paradox & Candidate Coverage Diagnostics

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 01 — Dataset & Evaluation Methodology](./01_dataset_and_evaluation_methodology.md)

---

## 1. Objective of Phase 1

Before introducing custom query expanders, prompt engineering, or complex fusion rules, we established a rigorous baseline across all three Passage Retrieval datasets (`FinDER`, `FinQABench`, `FinanceBench`) and built diagnostic tooling to answer five foundational questions:
1. How strong is out-of-the-box dense bi-encoder retrieval (`BAAI/bge-base-en-v1.5`) across the three datasets?
2. Does sparse lexical retrieval (`BM25Okapi`) rescue `FinDER`'s ticker and jargon queries?
3. Does a cross-encoder reranker (`BAAI/bge-reranker-base`) improve top-10 ranking over the top-100 candidates?
4. Does standard equal-weight Reciprocal Rank Fusion (`RRF`, `k=60`) combine the best of Dense and BM25?
5. Where exactly does `FinDER` lose its missing 16.1% pool recall?

---

## 2. The 5-Variant Baseline Sweep

We ran five standard retrieval configurations on the local qrels split (`src/run_benchmark.py`):

| # | Variant | FinDER nDCG@10 | FinQABench nDCG@10 | FinanceBench nDCG@10 | FinDER MRR@10 | FinQABench MRR@10 | FinanceBench MRR@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Dense (`BAAI/bge-base-en-v1.5`)** | **0.3414** | **0.8964** | **0.7660** | **0.302** | **0.872** | **0.709** |
| 2 | Dense + Cross-Encoder Reranker | 0.2660 | 0.8280 | 0.5480 | 0.232 | 0.796 | 0.514 |
| 3 | Keyword (`BM25Okapi`, alphanumeric) | 0.1336 | 0.8010 | 0.1980 | — | — | — |
| 4 | Keyword (`BM25`) + Cross-Encoder Reranker | 0.2520 | 0.8280 | 0.5090 | 0.227 | 0.796 | 0.485 |
| 5 | Hybrid RRF (Dense + BM25, equal weight, `k=60`) | 0.2694 | 0.8820 | 0.4960 | — | — | — |

### Stage-1 Coverage vs. Top-10 Precision (Dense Baseline)

| Dataset | Evaluable Queries | Mean nDCG@10 | Mean Recall@10 | Pool Recall@100 (Reranker Ceiling) | Zero-Hit@10 Queries | Queries Missing Docs from Top-100 Pool |
|---|---:|---:|---:|---:|---:|---:|
| `finqabench` | 30 | 0.8964 | 0.9667 | **1.0000** | 1 / 30 | **0 / 30** |
| `financebench` | 45 | 0.7660 | 1.0000 | **1.0000** | 0 / 45 | **0 / 45** |
| `finder` | 64 | 0.3414 | 0.4969 | **0.8385** | 29 / 64 | **12 / 64 (8 zero-hit@100)** |

---

## 3. Solving "The Reranker Paradox" (Experiments 2 vs. 4)

At first glance, **Experiment 2 (Dense + Reranker)** looks disastrous: adding `BAAI/bge-reranker-base` over the top-100 dense candidates **reduced `nDCG@10` on every dataset**:
- `FinDER`: `0.3414 → 0.2660` (**−7.54 pp**)
- `FinQABench`: `0.8964 → 0.8280` (**−6.84 pp**)
- `FinanceBench`: `0.7660 → 0.5480` (**−21.80 pp**, while `Recall@10` collapsed from `1.00 → 0.70` despite `Pool Recall@100 = 1.00`!)

Many teams stop here and conclude *"cross-encoders don't work on financial text."*

However, comparing **Experiment 2 (Dense + Reranker)** against **Experiment 4 (BM25 + Reranker)** revealed the true mechanism:

| Dataset | BM25 Alone | BM25 + Reranker | Δ on BM25 | Dense Alone | Dense + Reranker | Δ on Dense |
|---|---:|---:|---:|---:|---:|---:|
| `finder` | 0.1336 | 0.2520 | **+0.1184 (+88%)** | 0.3414 | 0.2660 | **−0.0754 (−22%)** |
| `financebench` | 0.1980 | 0.5090 | **+0.3110 (+157%)** | 0.7660 | 0.5480 | **−0.2180 (−28%)** |
| `finqabench` | 0.8010 | 0.8280 | **+0.0270 (+3%)** | 0.8964 | 0.8280 | **−0.0684 (−8%)** |

### Why would the exact same reranker help BM25 by +157% while hurting Dense by −28%?

This asymmetry is the classic signature of a **partially blind (noisy) oracle**:
$$\text{Ranking Quality}(\text{Dense}) > \text{Ranking Quality}(\text{Misconfigured Reranker}) > \text{Ranking Quality}(\text{BM25})$$

Specifically, we identified two root causes degrading the cross-encoder's view of the candidate passages:
1. **Missing `title` Metadata (`FinDER`):** `DenseIndexer` (via LlamaIndex `SimpleVectorStore`) automatically formatted nodes with `title: <title>\nkind: corpus\n\n<text>` before embedding. Our initial reranker passed only `(query, doc.text)`. Because 10-K passages refer to the issuer as `"the Company"`, the reranker could not tell whether a passage about revenue recognition belonged to *Microsoft*, *Apple*, or *Berkshire Hathaway*!
2. **Hard 512-Token Truncation (`FinQABench` & `FinanceBench`):** `bge-reranker-base` truncates inputs at 512 tokens. In `FinQABench` (where p95 chunk length is 8,034 characters ≈ 1,891 tokens), the sentence answering the query often sat past token 512, causing the cross-encoder to score only the preamble.

> **Verification:** When we later fixed these exact issues in Phase 4 & 5 (prepending `title\n` + score interpolation + MaxP windowing), `FinDER` reranked `nDCG@10` surged from `0.2660` to **`0.5738`** (+30.78 pp).

---

## 4. Deep-Dive Diagnostics on `FinDER` (Tasks 2 & 3)

Why did `FinDER` achieve only **0.8385 Dense Recall@100** and **0.5234 BM25 Recall@100**? We built a dedicated diagnostic suite (`src/diagnostics/`) to inspect the 64 labeled `FinDER` queries (103 ground-truth query-document pairs).

### 4.1 Task 2: Missing-Relevant-Documents Audit

Out of 64 evaluable queries (103 relevant document instances):
- **12 queries (18.75%)** missed at least one relevant document from the Dense top-100 candidate pool (`q00010, q00022, q00027, q00034, q00042, q00048, q00123, q00165, q00182, q00187, q00204, q00210`).
- **25 of 103 relevant document instances (24.27% micro / 16.15% macro)** were absent from the Dense top-100 pool.

Inspecting the most frequently missed document titles immediately exposed the failure patterns:

| Missing Document Title | Missing Instances | Query Example | Root Cause |
|---|---:|---|---|
| `JNJ 2023 Annual Report 19` | 6 | `q00165`: *"JnJ Mgmt overview"* | **Entity + Jargon Mismatch:** Query uses informal `"JnJ"` and `"Mgmt"`; passage title uses `"JNJ"` and body lists executive committee bios. |
| `JNJ Executive officers of the registrant` | 5 | `q00165`: *"JnJ Mgmt overview"* | **Lexical Mismatch:** 10-K uses formal SEC Item 10 header *"Executive officers of the registrant"*, never *"Mgmt overview"*. |
| `V Table of Contents` | 3 | `q00048`: *"any highlights from Visa 2023"* | **Granularity / Semantic Mismatch:** Broad query vs. structural table of contents chunk. |
| `ORCL Workforce` | 2 | `q00042`: *"Updates on Oracle's headcount"* | **Lexical Mismatch:** Query asks for *"headcount"*; Oracle's 10-K calls the section *"Workforce"* and *"employees"*. |
| `CPNG Farfetch Acquisition` | 1 | `q00022`: *"CPNG free cash flow"* | **Metadata Bug in BM25 + Acronym Gap:** Ticker `"CPNG"` is only in `title`, while query asks for `"CPNG free cash flow"`. |
| `LIN Sale of GIST business` | 1 | `q00027`: *"asset divestitures Linde"* | **Lexical Mismatch:** Query says *"asset divestitures Linde"*; passage says *"LIN Sale of GIST business"*. |
| `AAPL Apple Inc. \| 2023 Form 10-K \| 47` | 1 | `q00123`: *"Which region contributes the most to the revenue of APPL?"* | **Ticker Typo:** Query misspells Apple's ticker as `"APPL"` instead of `"AAPL"`. |

---

### 4.2 Task 3: Candidate Coverage & Dense vs. BM25 Complementarity

We next evaluated Dense (`E0`), BM25 (`E1`), the deduplicated Candidate Union (`E2`, averaging 172.1 chunks/query), and Equal-Weight RRF (`E3`):

| Retrieval Configuration | Recall@10 | Recall@20 | Recall@50 | Recall@100 | Pool Recall (Full Set) | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| **E0: Dense BGE (`bge-base-en-v1.5`)** | **0.4969** | **0.6055** | **0.7747** | **0.8385** | 0.8385 | **0.3414** |
| **E1: BM25 (`BM25Okapi`, text-only)** | 0.2109 | 0.2891 | 0.4336 | 0.5234 | 0.5234 | 0.1336 |
| **E2: Dense + BM25 Candidate Union** | 0.4422 | 0.5437 | 0.7188 | N/A | **0.8815** | 0.2972 |
| **E3: Hybrid RRF (equal weight, `k=60`)** | 0.4102 | 0.4695 | 0.6758 | 0.8177 | 0.8177 | 0.2694 |

#### Breakdown Over All 103 Ground-Truth `(query, doc)` Pairs on `FinDER`

| Recovery Bucket | Instance Count (out of 103) | Share (%) | Engineering Interpretation |
|---|---:|---:|---|
| **Recovered by BOTH Dense and BM25** | 41 | 39.81% | Easy exact + semantic matches. |
| **Recovered EXCLUSIVELY by Dense** | 37 | 35.92% | Semantic matches where surface terms differ. |
| **Recovered EXCLUSIVELY by BM25** | 4 | **3.88%** | Rescued 4 queries (`q00022`, `q00034`, `q00182`, `q00010`), lifting union recall from `0.8385 → 0.8815` (+4.30 pp). |
| **Missed by BOTH Dense and BM25** | 21 | **20.39%** | **The Shared Blind Spot:** When a query says `"APPL"` or `"JnJ Mgmt"`, *neither* retriever bridges the gap! |

### Why Naive BM25 & Equal-Weight RRF Failed

1. **Architectural Metadata Asymmetry Bug:** Investigating why BM25 missed so many ticker queries revealed that `KeywordIndexer` only tokenized `doc.text`, **silently dropping `doc.metadata["title"]`**. Because company tickers (`CPNG`, `ADBE`, `LIN`) appear primarily in `title`, BM25 was searching with one hand tied behind its back.
2. **Equal-Weight RRF Dilution:** Because Dense (`R@100 = 0.8385`) was vastly more accurate than raw BM25 (`R@100 = 0.5234`), giving BM25 rank 1 the exact same RRF vote (`1 / (60 + 1)`) as Dense rank 1 pushed relevant dense-only documents out of the top 10 (and even out of the top 100: RRF `R@100 = 0.8177` < Dense `0.8385`).

---

**Next Deep Dive:** [**03 — Phase 2: Preprocessing, Text Normalization & Representation Ablations →**](./03_preprocessing_and_representation_ablations.md)
