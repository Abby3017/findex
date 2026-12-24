# 01: Dataset Architecture, Domain Challenges and Evaluation Methodology

[← Back to Executive Overview (`result.md`)](./result.md)

---

This document covers the seven challenge datasets, the data quirks found while loading them, and the metrics and failure taxonomy used in every later experiment. The finding that shaped the rest of the project: `FinDER` is the hardest passage dataset, because company identity lives in the chunk title while the body says "the Company". It became the main diagnostic testbed, and every experiment reports pool recall alongside nDCG@10 so that retrieval misses and ranking misses can be told apart.

## 1. Challenge context and the seven datasets

The ICAIF 2024 Finance RAG Challenge combines seven benchmark datasets built from SEC 10-K filings, annual reports and quarterly earnings releases. Inputs are pre-chunked JSONL files (`corpus.jsonl`, `queries.jsonl`) with binary relevance judgments (`*_qrels.tsv`) for 30% of the labels, which we use for local development and model selection. A submission (`sample_submission_.csv`) gives 10 ranked `corpus_id` predictions for each of the 4,669 evaluated queries.

### Inventory

All files were audited with `src/data_reader.py` during Phase 0:

| Category | Dataset | Corpus Chunks | Total Queries | Qrels Pairs (30% Labels) | Corpus p95 Length (chars) | % Tabular Chunks | Query Style & Domain Challenge |
|---|---|---:|---:|---:|---:|---:|---|
| Passage Retrieval | `finder` | 13,867 | 216 | 103 (64 queries) | 1,442 | 0.0% | Terse search queries w/ tickers, typos & shorthand jargon (*"MSFT Capex"*, *"JnJ Mgmt overview"*) |
| Passage Retrieval | `finqabench` | 92 | 100 | 30 (30 queries) | 8,034 | 0.0% | Factual search queries over long 10-K passages (up to ~2,000 tokens) |
| Passage Retrieval | `financebench` | 180 | 150 | 59 (45 queries) | 3,041 | 0.0% | Natural-language financial analyst questions over 10-K filings |
| Tabular + Text | `tatqa` | 2,756 | 1,663 | 498 | 5,215 | 84.0% | Numerical reasoning over hybrid markdown tables and prose |
| Tabular + Text | `finqa` | 2,789 | 1,147 | 344 | 6,753 | 36.1% | Multi-step numerical calculations over earnings reports |
| Tabular + Text | `convfinqa` | 2,066 | 421 | 126 | 6,774 | 37.3% | Multi-turn conversational queries over earnings tables |
| Tabular + Text | `multiheirtt` | 10,475 | 974 | 1,330 | 6,870 | 65.5% | Multi-hop reasoning across hierarchical tables and sections |
| **Total** | **7 Datasets** | **32,225** | **4,671** | **2,490** | n/a | n/a | **4,669 evaluated queries in `sample_submission_.csv`** |

### Data quirks found during loading

1. In the Kaggle bundle, each `.jsonl` entry is a directory holding the real `corpus.jsonl` or `queries.jsonl`. All loading goes through `src/data_reader.py`, so no path is hardcoded.
2. A few `_id` values are duplicated in the raw files. `FinDER` has 4, so its 13,867 raw lines become 13,863 indexed nodes. The indexers keep the first occurrence.
3. Cross-checking `queries.jsonl` against `sample_submission_.csv` found no ID collisions across datasets and 3 queries that are not evaluated (`FinDER` `q00029`, `q00097`; `FinanceBench` `qd2abb228`).
4. Unlabeled queries are excluded from local scoring, not counted as zero. In `FinDER`, 64 of 216 queries have released qrels and the other 152 are held out for the leaderboard. `src/evaluate.py` only scores queries present in `qrels`.

---

## 2. Why `FinDER` is the diagnostic testbed

Of the three passage datasets (`FinDER`, `FinQABench`, `FinanceBench`), `FinDER` is the hardest, for three reasons.

Its search space is 75 to 150 times larger: 13,867 chunks across 20 listed US companies (`AAPL`, `ADBE`, `AMZN`, `BRK.A`, `CPNG`, `DAL`, `GOOGL`, `HD`, `JNJ`, `JPM`, `LIN`, `META`, `MSFT`, `NFLX`, `NVDA`, `ORCL`, `PG`, `TSLA`, `UNH`, `V`), against 92 chunks in `FinQABench` and 180 in `FinanceBench`.

The chunk body rarely names the company. Once a 10-K is cut into ~134-token passages, the text says "the Company" or "the Registrant". The company (`MSFT`, `CPNG`, `JNJ`) and the filing section (`Executive officers of the registrant`, `Farfetch Acquisition`) appear only in `_id` (`ADBE20230004`) and `title` (`ADBE OVERVIEW`). Any component, BM25 or cross-encoder, that ignores `title` cannot tell which company a passage describes.

Queries often have several relevant chunks. Every labeled `FinQABench` query has exactly one relevant document, while a `FinDER` query can have up to 12 (103 relevant pairs across 64 queries):

| Dataset | Evaluable Queries | Single-Doc Queries | Multi-Doc Queries (Max Relevant Docs) | Total Qrels Pairs |
|---|---:|---:|---:|---:|
| `finqabench` | 30 | 30 / 30 (100%) | 0 (max 1) | 30 |
| `financebench` | 45 | 31 / 45 (69%) | 14 (max 2) | 59 |
| `finder` | 64 | 46 / 64 (72%) | 18 (max 12) | 103 |

---

## 3. Evaluation metrics

The Kaggle leaderboard scores nDCG@10:

$$\mathrm{DCG}@10 = \sum_{i=1}^{10} \frac{\mathrm{rel}_i}{\log_2(i + 1)}, \qquad \mathrm{nDCG}@10 = \frac{\mathrm{DCG}@10}{\mathrm{IDCG}@10}$$

With binary relevance ($\mathrm{rel}_i \in \{0, 1\}$), $\mathrm{IDCG}@10 = \sum_{i=1}^{\min(|R|, 10)} \frac{1}{\log_2(i + 1)}$, where $|R|$ is the number of relevant chunks for the query.

### What nDCG@10 alone cannot tell you

A pipeline scoring `nDCG@10 = 0.341` loses `0.659` somewhere. The relevant chunk may be missing from the first-stage top 100, in which case no reranker can recover it. It may sit at rank 25, where a reranker could promote it. Or it may be at rank 3 instead of rank 1. To separate these cases, every experiment tracks four metrics:

1. **nDCG@10**, the target. Rewards getting relevant chunks into the top 10 and as close to rank 1 as possible.
2. **MRR@10**: $\frac{1}{\mathrm{rank}_{\text{first}}}$ if $\mathrm{rank}_{\text{first}} \le 10$ else $0$. It falls faster than nDCG (`1/2 = 0.50` vs. `1/log2(3) = 0.63`), so it shows top-1 precision on single-doc queries.
3. **Recall@10**: $\frac{|R \cap \mathrm{Top}_{10}|}{|R|}$, top-10 coverage with no position discount.
4. **Pool Recall@100 and Union Pool Recall**, the first-stage ceiling.
   - `Pool Recall@100` is $\frac{|R \cap \mathrm{Top}_{100}|}{|R|}$ for one retriever or a fused list.
   - `Union Pool Recall` is $\frac{|R \cap (\mathrm{Top}_{100}^{\text{Dense}} \cup \mathrm{Top}_{100}^{\text{BM25}})|}{|R|}$ over the full deduplicated union (about 172 chunks per query on `FinDER`), without truncation.

---

## 4. Failure taxonomy

Following the plan in `task/task_finder.md`, we wrote diagnostic generators (`finder_retrieval_failures.jsonl`, `finder_query_level_metrics.csv`, `finder_candidate_union.jsonl`) that record each missing relevant document with its `dense_rank`, `bm25_rank`, `document_title` and `document_text`. Each failure is classified two ways.

### Lens 1: where in the pipeline it was lost

- **(a) First-stage pool miss (`rank > 100`).** A reranker cannot reach it. Needs query expansion, metadata indexing or better embeddings.
- **(b) Candidate ranking miss (`10 < rank ≤ 100`).** In the pool but outside the top 10. Target for score fusion and cross-encoder reranking.
- **(c) Top-10 ordering loss (`1 < rank ≤ 10`).** In the top 10 but discounted by $\log_2(\mathrm{rank}+1)$. Target for cross-encoder precision and company filtering.

### Lens 2: why it was lost

1. Lexical mismatch: query and filing use different terms (`Capex` vs. `purchases of property and equipment`, `headcount` vs. `workforce`).
2. Entity resolution mismatch: tickers, misspellings or informal names (`APPL`, `JnJ`, `berkshire`, `Google`) do not match the filing's identifiers (`AAPL`, `Johnson & Johnson`, `BRK.A`, `Alphabet Inc.`).
3. Context loss from metadata stripping: the disambiguating context is in `metadata["title"]` and the body only says "the Company".
4. Semantic or granularity mismatch: a broad query (*"any highlights from Visa 2023"*) against a narrow table or footnote chunk.
5. Model context truncation: the answer sits past token 512 in a long chunk (`FinQABench`).

---

**Next:** [02: Baselines, the Reranker Paradox and Candidate Coverage Diagnostics →](./02_baseline_and_failure_diagnostics.md)
