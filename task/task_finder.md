# RAG Retrieval Diagnostics — Finder Dataset

## Objective

Investigate why the Finder dataset achieves only **0.839 pool Recall@100**, compared with **1.000 on other datasets**.

The immediate goal is to identify why relevant financial documents are missing from the candidate retrieval pool.

Do not change the existing retrieval implementation yet. First build diagnostic tooling and establish the baseline.

---

# Task 2: Generate a Missing-Relevant-Documents Diagnostic Dataset

## Goal

Identify queries for which the retrieval candidate pool fails to retrieve all ground-truth relevant documents.

Generate a structured diagnostic dataset that allows us to inspect individual retrieval failures.

## Requirements

### 1. Identify failed queries

For every evaluation query:

- Retrieve its ground-truth relevant document IDs.
- Retrieve its candidate document IDs.
- Identify relevant documents missing from the candidate pool.
- Preserve the original query and document metadata.

A query is considered a retrieval failure if at least one ground-truth relevant document is absent from the candidate pool.

### 2. Diagnostic output schema

Generate a JSONL or CSV file with the following fields:

| Field | Description |
|---|---|
| query_id | Unique query identifier |
| query_text | Original query |
| relevant_doc_ids | Ground-truth relevant document IDs |
| retrieved_doc_ids | Candidate pool document IDs |
| missing_doc_ids | Relevant documents not retrieved |
| dense_rank | Dense retrieval rank of each relevant document, null if absent |
| bm25_rank | BM25 retrieval rank of each relevant document, null if absent |
| document_title | Title of the missing relevant document |
| document_text | Original document body |
| relevance_score | Ground-truth relevance grade |
| failure_type | Manually assigned failure category |

If a query has multiple missing relevant documents, preserve each missing document as a separate diagnostic record while retaining the query-level information.

### 3. Failure classification taxonomy

Provide a field for manual classification using the following categories:

1. **Lexical mismatch**
   - Query and document express the same concept using different terminology.
   - Example: `capital expenditure` vs `purchases of property and equipment`.

2. **Semantic mismatch**
   - The embedding model fails to capture the financial relationship between query and document.

3. **Entity resolution**
   - Company names, ticker symbols, subsidiaries or business segments are not correctly associated.

4. **Temporal mismatch**
   - Query and document refer to different reporting periods or fiscal years.

5. **Granularity mismatch**
   - Relevant information is distributed across chunks or sections.

6. **Context loss**
   - Important context from document titles, section headings or surrounding paragraphs is missing.

7. **Corpus coverage**
   - The relevant information does not exist in the indexed corpus.

8. **Annotation issue**
   - Ground-truth relevance labels may be incorrect or incomplete.

9. **Other / Unknown**
   - Failures that cannot be assigned to the above categories.

Do not automatically assign definitive failure categories based only on embedding scores. Allow manual inspection and classification.

### 4. Summary report

Generate a summary containing:

- Total number of queries.
- Number of queries with at least one missing relevant document.
- Total ground-truth relevant documents.
- Total missing relevant documents.
- Percentage of queries affected.
- Most frequently missing document titles.
- Distribution of missing documents by relevance grade.
- Distribution of manually assigned failure categories.

### 5. Deliverables

- `finder_retrieval_failures.jsonl`
- `finder_retrieval_failures.csv`
- `finder_failure_summary.md`

---

# Task 3: Evaluate Candidate Retrieval Coverage

## Goal

Determine whether BM25 retrieves relevant financial documents that BGE dense retrieval misses.

Compare individual retrieval methods and their candidate-pool union.

## 1. Retrieval configurations

Evaluate the following configurations using the same evaluation queries and ground-truth relevance judgments.

### E0: Dense retrieval

- Model: `BAAI/bge-base-en-v1.5`
- Retrieve top 100 documents per query.

### E1: BM25 retrieval

- Use the existing BM25 implementation.
- Retrieve top 100 documents per query.

### E2: Dense + BM25 candidate union

For each query:

- Retrieve top 100 dense candidates.
- Retrieve top 100 BM25 candidates.
- Merge both result sets.
- Deduplicate by document ID.
- Preserve the original retrieval rank and source.

Do not apply reranking or RRF to this experiment.

The objective is to measure candidate coverage, not ranking quality.

### E3: Existing Hybrid RRF

Evaluate the current equal-weight RRF implementation separately for comparison.

Preserve the existing configuration and do not optimize parameters yet.

## 2. Metrics

Calculate the following metrics for each configuration:

- Recall@10
- Recall@20
- Recall@50
- Recall@100
- nDCG@10

Use the existing relevance grades and evaluation implementation.

For candidate union, calculate Recall@100 over the entire deduplicated candidate set, even if the union contains more than 100 documents.

Clearly distinguish:

- Recall@100 for the top 100 documents of a ranked retrieval system.
- Pool Recall for the entire union of candidate sets.

Do not truncate the candidate union to 100 documents before calculating pool Recall.

## 3. Query-level diagnostics

For each query, capture:

| Field | Description |
|---|---|
| query_id | Query identifier |
| query_text | Original query |
| relevant_doc_count | Number of ground-truth relevant documents |
| dense_recall@100 | Dense retrieval recall |
| bm25_recall@100 | BM25 retrieval recall |
| union_recall | Recall over deduplicated candidate union |
| dense_missing_ids | Relevant documents missed by dense retrieval |
| bm25_missing_ids | Relevant documents missed by BM25 |
| union_missing_ids | Relevant documents missed by both |

This should allow us to identify:

- Relevant documents retrieved by both systems.
- Relevant documents retrieved only by dense retrieval.
- Relevant documents retrieved only by BM25.
- Relevant documents missed by both systems.

## 4. Summary comparison table

Generate a report in this format:

| Retrieval configuration | Recall@10 | Recall@20 | Recall@50 | Recall@100 | nDCG@10 |
|---|---:|---:|---:|---:|---:|
| Dense BGE | | | | | |
| BM25 | | | | | |
| Dense + BM25 union | | | | N/A* | |
| Hybrid RRF | | | | | |

*For the union, report pool Recall separately because its candidate count can exceed 100.*

## 5. Additional analysis

Calculate:

- Percentage of relevant documents recovered exclusively by dense retrieval.
- Percentage recovered exclusively by BM25.
- Percentage recovered by both.
- Percentage missed by both.
- Average candidate pool size after deduplication.
- Percentage increase in recall from adding BM25 candidates.

Generate a query-level breakdown to identify which financial queries benefit most from lexical retrieval.

## 6. Deliverables

- `finder_retrieval_comparison.csv`
- `finder_query_level_metrics.csv`
- `finder_candidate_union.jsonl`
- `finder_candidate_recall_report.md`

---

# Implementation constraints

1. Reuse existing evaluation datasets, query IDs, document IDs and qrels.
2. Do not modify the original dataset or ground-truth relevance labels.
3. Do not change the existing embedding model or indexing configuration.
4. Do not introduce query expansion, reranking or new embedding models.
5. Preserve reproducibility and existing experiment configurations.
6. Record retrieval parameters, model names and dataset versions.
7. Ensure document deduplication uses stable document IDs.
8. Keep the implementation modular so future experiments can reuse the diagnostic outputs.
9. Validate the metric calculations against the existing evaluation pipeline.
10. Do not silently treat missing documents or missing relevance judgments as non-relevant.

# Expected outcome

At the end of these tasks, we should be able to answer:

1. Which queries are responsible for the missing 16.1% of Finder pool recall?
2. What types of financial retrieval challenges cause these failures?
3. Does BM25 recover relevant documents that BGE misses?
4. Are the failures caused by query representation, document representation, corpus coverage or evaluation?
5. Should the next experiment focus on query formatting, document enrichment, hybrid retrieval or embedding model adaptation?

**Primary success criterion:** Establish a reproducible baseline and identify the dominant causes of missing relevant documents before making retrieval architecture changes.