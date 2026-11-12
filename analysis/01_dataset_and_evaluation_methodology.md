# 01 — Dataset Architecture, Domain Challenges & Evaluation Methodology

[← Back to Executive Overview (`result.md`)](./result.md)

---

## 1. Challenge Context & The Seven Datasets

The **ICAIF 2024 Finance RAG Challenge** consolidates seven benchmark datasets covering real-world financial retrieval scenarios across SEC Form 10-K filings, annual reports, and quarterly earnings releases.

All inputs are pre-chunked JSONL documents (`corpus.jsonl` and `queries.jsonl`), paired with a **30% subset of binary ground-truth relevance judgments (`*_qrels.tsv`)** for local development and model selection. The final submission (`sample_submission_.csv`) requires **10 rank-ordered `corpus_id` predictions for each of the 4,669 evaluated queries**.

### Verified Inventory Across All 7 Datasets

Every file was programmatically audited via `src/data_reader.py` during Phase 0 exploration:

| Category | Dataset | Corpus Chunks | Total Queries | Qrels Pairs (30% Labels) | Corpus p95 Length (chars) | % Tabular Chunks | Query Style & Domain Challenge |
|---|---|---:|---:|---:|---:|---:|---|
| **Passage Retrieval** | `finder` | 13,867 | 216 | 103 (64 queries) | 1,442 | 0.0% | Terse search queries w/ tickers, typos & shorthand jargon (*"MSFT Capex"*, *"JnJ Mgmt overview"*) |
| **Passage Retrieval** | `finqabench` | 92 | 100 | 30 (30 queries) | 8,034 | 0.0% | Factual search queries over long 10-K passages (up to ~2,000 tokens) |
| **Passage Retrieval** | `financebench` | 180 | 150 | 59 (45 queries) | 3,041 | 0.0% | Natural-language financial analyst questions over 10-K filings |
| **Tabular + Text** | `tatqa` | 2,756 | 1,663 | 498 | 5,215 | 84.0% | Numerical reasoning over hybrid markdown tables and prose |
| **Tabular + Text** | `finqa` | 2,789 | 1,147 | 344 | 6,753 | 36.1% | Multi-step numerical calculations over earnings reports |
| **Tabular + Text** | `convfinqa` | 2,066 | 421 | 126 | 6,774 | 37.3% | Multi-turn conversational queries over earnings tables |
| **Tabular + Text** | `multiheirtt` | 10,475 | 974 | 1,330 | 6,870 | 65.5% | Multi-hop reasoning across hierarchical tables and sections |
| **Total** | **7 Datasets** | **32,225** | **4,671** | **2,490** | — | — | **4,669 evaluated queries in `sample_submission_.csv`** |

### Data Integrity & Structural Quirks Discovered

1. **Kaggle Archive Layout Quirk:** Each `.jsonl` dataset entry in the raw Kaggle bundle is structured as a directory containing the inner `corpus.jsonl` or `queries.jsonl` file. All loading is routed through `src/data_reader.py` so paths are never hardcoded.
2. **Duplicate Corpus IDs:** A small number of duplicate `_id` records exist in raw JSONL files (e.g., 4 duplicates in `FinDER`, reducing 13,867 raw lines to 13,863 unique indexed nodes). Our indexers deterministically deduplicate by keeping the first occurrence.
3. **Evaluated Query Alignment:** Cross-referencing `queries.jsonl` against `sample_submission_.csv` confirmed zero ID collisions across datasets, while identifying 3 non-evaluated queries (`FinDER` `q00029`, `q00097`; `FinanceBench` `qd2abb228`).
4. **Unlabeled Queries Are Excluded, Never Treated as Zero:** In `FinDER`, 64 of 216 queries have released qrels; the remaining 152 have held-out leaderboard labels. Our evaluation pipeline (`src/evaluate.py`) strictly filters evaluation to queries present in `qrels` so unlabeled queries are never silently penalized as false positives.

---

## 2. Why `FinDER` Is the Ultimate Diagnostic Testbed

Among the three text-based 10-K passage retrieval datasets (`FinDER`, `FinQABench`, `FinanceBench`), **`FinDER` is by far the hardest**:
- **75×–150× Larger Search Space:** `FinDER` has **13,867 chunks** across 20 S&P 500 companies (`AAPL`, `ADBE`, `AMZN`, `BRK.A`, `CPNG`, `GOOGL`, `JNJ`, `JPM`, `LIN`, `META`, `MSFT`, `NVDA`, `ORCL`, `PG`, `TSLA`, `UNH`, `V`, `WMT`, `XOM`, etc.), compared to only 92 chunks in `FinQABench` and 180 in `FinanceBench`.
- **The `"the Company"` Metadata Trap:** When 10-K reports are chunked into ~134-token passages, the body text almost universally says *"the Company"* or *"the Registrant"*. The company identity (`MSFT`, `CPNG`, `JNJ`) and filing section (`Executive officers of the registrant`, `Farfetch Acquisition`) live inside `_id` (`ADBE20230004`) and `title` (`ADBE OVERVIEW`). Any component (BM25 or Cross-Encoder) that ignores `title` is blind to which company the passage describes.
- **Multi-Document Relevance:** Unlike `FinQABench` (where 30/30 labeled queries have exactly 1 relevant document), `FinDER` has up to **12 ground-truth relevant chunks per query** (103 relevant instances across 64 queries):

| Dataset | Evaluable Queries | Single-Doc Queries | Multi-Doc Queries (Max Relevant Docs) | Total Qrels Pairs |
|---|---:|---:|---:|---:|
| `finqabench` | 30 | 30 / 30 (100%) | 0 (max 1) | 30 |
| `financebench` | 45 | 31 / 45 (69%) | 14 (max 2) | 59 |
| `finder` | 64 | 46 / 64 (72%) | 18 (max 12) | 103 |

---

## 3. Evaluation Framework: Why One Metric Is Not Enough

The Kaggle leaderboard evaluates **nDCG@10**:

$$\mathrm{DCG}@10 = \sum_{i=1}^{10} \frac{\mathrm{rel}_i}{\log_2(i + 1)}, \qquad \mathrm{nDCG}@10 = \frac{\mathrm{DCG}@10}{\mathrm{IDCG}@10}$$

Because relevance judgments are binary ($\mathrm{rel}_i \in \{0, 1\}$), $\mathrm{IDCG}@10 = \sum_{i=1}^{\min(|R|, 10)} \frac{1}{\log_2(i + 1)}$, where $|R|$ is the number of ground-truth relevant chunks for that query.

### The Diagnostic Blind Spot of `nDCG@10` Alone

Suppose a pipeline achieves `nDCG@10 = 0.341`. Why did it lose the remaining `0.659` points?
- Did the first-stage retriever fail to find the relevant chunk in its top-100 candidates? If so, **no cross-encoder reranker on earth can fix it**.
- Did the first-stage retriever place the relevant chunk at rank 25, waiting for a reranker to promote it into the top 10?
- Or did the relevant chunk land at rank 3 instead of rank 1?

To separate these regimes cleanly, we track four complementary metrics in every experiment:

1. **nDCG@10 (Primary Target):** Rewards both top-10 retrieval and pushing relevant chunks as close to rank 1 as possible.
2. **MRR@10 (Mean Reciprocal Rank):** $\frac{1}{\mathrm{rank}_{\text{first}}}$ if $\mathrm{rank}_{\text{first}} \le 10$ else $0$. Steeper than nDCG (`1/2 = 0.50` vs. `1/log2(3) = 0.63`); diagnoses top-1 precision on single-doc queries.
3. **Recall@10:** $\frac{|R \cap \mathrm{Top}_{10}|}{|R|}$. Pure top-10 coverage without position discounting.
4. **Pool Recall@100 & Union Pool Recall (First-Stage Ceiling):**
   - `Pool Recall@100` measures $\frac{|R \cap \mathrm{Top}_{100}|}{|R|}$ for a single retriever or fused list.
   - `Union Pool Recall` measures $\frac{|R \cap (\mathrm{Top}_{100}^{\text{Dense}} \cup \mathrm{Top}_{100}^{\text{BM25}})|}{|R|}$ over the entire deduplicated candidate union (averaging ~172 chunks per query on `FinDER`) without artificial truncation.

---

## 4. Failure Taxonomy & Diagnostic Schema

In accordance with our engineering plan (`task/task_finder.md`), we built automated diagnostic generators (`finder_retrieval_failures.jsonl`, `finder_query_level_metrics.csv`, `finder_candidate_union.jsonl`) that isolate every missing relevant document along with its exact `dense_rank`, `bm25_rank`, `document_title`, and `document_text`.

Each retrieval failure is analyzed against two complementary lenses:

### Lens 1: Stage-Level Failure Budget
- **Category (a) — First-Stage Pool Miss (`rank > 100`):** Unreachable by second-stage reranking. Requires query expansion, metadata indexing, or better embeddings.
- **Category (b) — Candidate Ranking Miss (`10 < rank ≤ 100`):** Present in the candidate pool, but ranked outside the top-10 window. Prime target for hybrid score fusion and cross-encoder reranking.
- **Category (c) — Top-10 Ordering Loss (`1 < rank ≤ 10`):** Already in the top 10, but discounted by $\log_2(\mathrm{rank}+1)$. Target for cross-encoder precision and company filtering.

### Lens 2: Domain Root-Cause Taxonomy
1. **Lexical Mismatch:** Query and filing use different terminology (`Capex` vs. `purchases of property and equipment`, `headcount` vs. `workforce`).
2. **Entity Resolution Mismatch:** Ticker symbols, common misspellings, or informal company names (`APPL`, `JnJ`, `berkshire`, `Google`) fail to resolve to formal filing identifiers (`AAPL`, `Johnson & Johnson`, `BRK.A`, `Alphabet Inc.`).
3. **Context Loss (Metadata Stripping):** Crucial disambiguating context lives in `metadata["title"]` while the passage body only says `"the Company"`.
4. **Semantic / Granularity Mismatch:** Broad query intent (*"any highlights from Visa 2023"*) vs. highly specific tabular or footnote chunks.
5. **Model Context Truncation:** Relevant answer lies past token 512 in long chunks (`FinQABench`).

---

**Next Deep Dive:** [**02 — Baselines, The Reranker Paradox & Candidate Coverage Diagnostics →**](./02_baseline_and_failure_diagnostics.md)
