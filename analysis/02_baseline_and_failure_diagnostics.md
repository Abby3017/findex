# 02: Phase 1, Baselines, the Reranker Paradox and Candidate Coverage Diagnostics

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 01: Dataset & Evaluation Methodology](./01_dataset_and_evaluation_methodology.md)

---

Phase 1 set baselines on the three passage datasets (`FinDER`, `FinQABench`, `FinanceBench`) before any query expansion or custom fusion, and built the diagnostics to explain the results. Two findings drove the next phases. First, the cross-encoder reranker hurt dense retrieval while helping BM25, because it was scoring passages without their title and truncating long ones at 512 tokens. Second, `FinDER` loses 16.1% of its relevant documents before reranking even starts, and most of those are missed by both dense and BM25 retrieval.

The phase set out to answer five questions:

1. How strong is off-the-shelf dense retrieval (`BAAI/bge-base-en-v1.5`) on each dataset?
2. Does sparse retrieval (`BM25Okapi`) rescue `FinDER`'s ticker and jargon queries?
3. Does a cross-encoder (`BAAI/bge-reranker-base`) over the top 100 candidates improve the top 10?
4. Does equal-weight Reciprocal Rank Fusion (`RRF`, `k=60`) combine the strengths of dense and BM25?
5. Where does `FinDER` lose its missing 16.1% pool recall?

---

## 1. The five-variant baseline sweep

Five standard configurations, run on the local qrels split with `src/run_benchmark.py`:

| # | Variant | FinDER nDCG@10 | FinQABench nDCG@10 | FinanceBench nDCG@10 | FinDER MRR@10 | FinQABench MRR@10 | FinanceBench MRR@10 |
|---|---|---:|---:|---:|---:|---:|---:|
| 1 | **Dense (`BAAI/bge-base-en-v1.5`)** | **0.3414** | **0.8964** | **0.7660** | **0.302** | **0.872** | **0.709** |
| 2 | Dense + Cross-Encoder Reranker | 0.2660 | 0.8280 | 0.5480 | 0.232 | 0.796 | 0.514 |
| 3 | Keyword (`BM25Okapi`, alphanumeric) | 0.1336 | 0.8010 | 0.1980 | n/a | n/a | n/a |
| 4 | Keyword (`BM25`) + Cross-Encoder Reranker | 0.2520 | 0.8280 | 0.5090 | 0.227 | 0.796 | 0.485 |
| 5 | Hybrid RRF (Dense + BM25, equal weight, `k=60`) | 0.2694 | 0.8820 | 0.4960 | n/a | n/a | n/a |

Plain dense retrieval won on every dataset. The next table splits its score into first-stage coverage and top-10 precision:

| Dataset | Evaluable Queries | Mean nDCG@10 | Mean Recall@10 | Pool Recall@100 (Reranker Ceiling) | Zero-Hit@10 Queries | Queries Missing Docs from Top-100 Pool |
|---|---:|---:|---:|---:|---:|---:|
| `finqabench` | 30 | 0.8964 | 0.9667 | **1.0000** | 1 / 30 | **0 / 30** |
| `financebench` | 45 | 0.7660 | 1.0000 | **1.0000** | 0 / 45 | **0 / 45** |
| `finder` | 64 | 0.3414 | 0.4969 | **0.8385** | 29 / 64 | **12 / 64 (8 zero-hit@100)** |

On `FinQABench` and `FinanceBench` every relevant chunk is already in the dense top 100, so all remaining loss there is ranking. `FinDER` has both kinds of loss.

---

## 2. The Reranker Paradox (experiments 2 vs. 4)

Adding `BAAI/bge-reranker-base` over the dense top 100 lowered nDCG@10 on every dataset:

- `FinDER`: `0.3414 → 0.2660` (−7.54 pp)
- `FinQABench`: `0.8964 → 0.8280` (−6.84 pp)
- `FinanceBench`: `0.7660 → 0.5480` (−21.80 pp), with `Recall@10` dropping from `1.00` to `0.70` even though `Pool Recall@100 = 1.00`

Taken alone, this would suggest cross-encoders do not work on financial text. The same reranker on BM25 candidates told a different story:

| Dataset | BM25 Alone | BM25 + Reranker | Δ on BM25 | Dense Alone | Dense + Reranker | Δ on Dense |
|---|---:|---:|---:|---:|---:|---:|
| `finder` | 0.1336 | 0.2520 | **+0.1184 (+88%)** | 0.3414 | 0.2660 | **−0.0754 (−22%)** |
| `financebench` | 0.1980 | 0.5090 | **+0.3110 (+157%)** | 0.7660 | 0.5480 | **−0.2180 (−28%)** |
| `finqabench` | 0.8010 | 0.8280 | **+0.0270 (+3%)** | 0.8964 | 0.8280 | **−0.0684 (−8%)** |

### Why the same reranker helped BM25 and hurt dense

A noisy ranker improves an ordering that is worse than it and damages one that is better. Here the ordering quality was:

$$\text{Ranking Quality}(\text{Dense}) > \text{Ranking Quality}(\text{Misconfigured Reranker}) > \text{Ranking Quality}(\text{BM25})$$

Two problems made the reranker noisy:

1. **It never saw the title (`FinDER`).** `DenseIndexer` (through LlamaIndex `SimpleVectorStore`) embeds each node as `title: <title>\nkind: corpus\n\n<text>`. The first reranker passed only `(query, doc.text)`. Since 10-K passages call the issuer "the Company", the reranker could not tell whether a revenue-recognition passage belonged to Microsoft, Apple or Berkshire Hathaway.
2. **It truncated at 512 tokens (`FinQABench`, `FinanceBench`).** `bge-reranker-base` cuts inputs at 512 tokens. In `FinQABench` the p95 chunk is 8,034 characters (about 1,891 tokens), and the answering sentence was often past token 512, so the model scored only the preamble.

> **Verification:** `FinDER` reranked `nDCG@10` rose from `0.2660` to `0.5738` (+30.78 pp) once the title was prepended to the reranker input (`title\n`), with a 0.1 stage-1 score blend, deterministic query expansion and a company filter (docs 04 and 05). MaxP windowing, the fix for the truncation issue, lifted `FinQABench` by 1.77 pp and was neutral on `FinDER` (0.5714, doc 06).

---

## 3. `FinDER` diagnostics (tasks 2 and 3)

`FinDER` reached only 0.8385 dense Recall@100 and 0.5234 BM25 Recall@100. A diagnostic suite (`src/diagnostics/`) inspected its 64 labeled queries (103 relevant query-document pairs) to find out why.

### 3.1 Task 2: missing relevant documents

- 12 queries (18.75%) missed at least one relevant document from the dense top 100: `q00010, q00022, q00027, q00034, q00042, q00048, q00123, q00165, q00182, q00187, q00204, q00210`.
- 25 of 103 relevant document instances (24.27% micro, 16.15% macro) were absent from the dense top 100.

The most frequently missed titles show the failure patterns:

| Missing Document Title | Missing Instances | Query Example | Root Cause |
|---|---:|---|---|
| `JNJ 2023 Annual Report 19` | 6 | `q00165`: *"JnJ Mgmt overview"* | Entity + jargon mismatch: query uses informal `"JnJ"` and `"Mgmt"`; passage title uses `"JNJ"` and the body lists executive committee bios. |
| `JNJ Executive officers of the registrant` | 5 | `q00165`: *"JnJ Mgmt overview"* | Lexical mismatch: the 10-K uses the formal SEC Item 10 header *"Executive officers of the registrant"*, never *"Mgmt overview"*. |
| `V Table of Contents` | 3 | `q00048`: *"any highlights from Visa 2023"* | Granularity / semantic mismatch: broad query vs. a table-of-contents chunk. |
| `ORCL Workforce` | 2 | `q00042`: *"Updates on Oracle's headcount"* | Lexical mismatch: query asks for *"headcount"*; Oracle's 10-K says *"Workforce"* and *"employees"*. |
| `CPNG Farfetch Acquisition` | 1 | `q00022`: *"CPNG free cash flow"* | BM25 metadata bug + acronym gap: ticker `"CPNG"` appears only in `title`. |
| `LIN Sale of GIST business` | 1 | `q00027`: *"asset divestitures Linde"* | Lexical mismatch: query says *"asset divestitures Linde"*; passage says *"LIN Sale of GIST business"*. |
| `AAPL Apple Inc. \| 2023 Form 10-K \| 47` | 1 | `q00123`: *"Which region contributes the most to the revenue of APPL?"* | Ticker typo: `"APPL"` instead of `"AAPL"`. |

### 3.2 Task 3: candidate coverage and dense vs. BM25 complementarity

We compared dense (`E0`), BM25 (`E1`), the deduplicated candidate union (`E2`, 172.1 chunks per query on average) and equal-weight RRF (`E3`):

| Retrieval Configuration | Recall@10 | Recall@20 | Recall@50 | Recall@100 | Pool Recall (Full Set) | nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| **E0: Dense BGE (`bge-base-en-v1.5`)** | **0.4969** | **0.6055** | **0.7747** | **0.8385** | 0.8385 | **0.3414** |
| **E1: BM25 (`BM25Okapi`, text-only)** | 0.2109 | 0.2891 | 0.4336 | 0.5234 | 0.5234 | 0.1336 |
| **E2: Dense + BM25 Candidate Union** | 0.4422 | 0.5437 | 0.7188 | N/A | **0.8815** | 0.2972 |
| **E3: Hybrid RRF (equal weight, `k=60`)** | 0.4102 | 0.4695 | 0.6758 | 0.8177 | 0.8177 | 0.2694 |

Split over all 103 relevant `(query, doc)` pairs:

| Recovery Bucket | Instance Count (out of 103) | Share (%) | Interpretation |
|---|---:|---:|---|
| Recovered by both dense and BM25 | 41 | 39.81% | Easy exact and semantic matches. |
| Recovered only by dense | 37 | 35.92% | Semantic matches where surface terms differ. |
| Recovered only by BM25 | 4 | **3.88%** | Rescued 4 queries (`q00022`, `q00034`, `q00182`, `q00010`), lifting union recall from `0.8385 → 0.8815` (+4.30 pp). |
| Missed by both | 21 | **20.39%** | Shared blind spot: for queries like `"APPL"` or `"JnJ Mgmt"`, neither retriever bridges the gap. |

### Why naive BM25 and equal-weight RRF failed

1. **BM25 ignored the title.** `KeywordIndexer` tokenized only `doc.text` and dropped `doc.metadata["title"]`. Company tickers (`CPNG`, `ADBE`, `LIN`) appear mainly in the title, so BM25 could not match them.
2. **Equal-weight RRF diluted the stronger retriever.** Dense (`R@100 = 0.8385`) was far better than raw BM25 (`R@100 = 0.5234`), yet BM25 rank 1 got the same RRF vote (`1 / (60 + 1)`) as dense rank 1. That pushed relevant dense-only documents out of the top 10, and some out of the top 100 (RRF `R@100 = 0.8177` < dense `0.8385`).

---

**Next:** [03: Phase 2, Preprocessing, Text Normalization and Representation Ablations →](./03_preprocessing_and_representation_ablations.md)
