# 04. Phase 3: Bridging the Vocabulary Gap with Metadata, HyDE, LLM Expansion and Deterministic Maps

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 03, Preprocessing and Representation Ablations](./03_preprocessing_and_representation_ablations.md)

---

## 1. Objective of Phase 3

Phase 2 showed that text cleaning cannot recover the 25 missing relevant documents on `FinDER`. Phase 3 went after the two causes found in the Task 2/3 failure audit:

1. BM25 lost the title metadata. `KeywordIndexer` ignored `doc.metadata["title"]`, so company tickers (`CPNG`, `ADBE`, `LIN`) and section headers were invisible to lexical search.
2. Queries and filings use different words. Queries use tickers, typos (`APPL`) and analyst shorthand (`Capex`, `Mgmt`, `headcount`, `Who runs berkshire`), while 10-K filings use formal company names and GAAP terms.

The experiments:

- Title-aware BM25 (Step 1, `include_title=True`).
- HyDE: a hypothetical 10-K passage from `gpt-4o-mini`, fused with the original query by RRF.
- Deterministic expansion (Step 2): a hand-written alias and jargon dictionary for the 20 FinDER companies.
- LLM keyword expansion: `gpt-4o-mini` writes 10-K synonym keywords, with a loose prompt (v1, 8 to 12 keywords) and a constrained one (v2, 5 to 8).
- Automatic expansion: alias and abbreviation tables built from the data, with no hand-written list.

### Master comparison table: Phase 3 experiments on `FinDER`

| Experiment | Paradigm | Dense R@10 | Dense R@100 | Dense nDCG@10 | BM25 R@100 | Union Pool Recall | CombSUM R@100 | Failing Queries | Missing Doc Instances | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| Baseline (`trim`) | None | 0.4969 | 0.8385 | 0.3414 | 0.5234 | 0.8815 | n/a | 12 | 25 | Baseline |
| Step 1: Title-Aware BM25 | Metadata symmetry | 0.4969 | 0.8385 | 0.3414 | **0.5570** | 0.8815 | 0.8333 | 12 | 25 | Adopted (+3.36 pp BM25) |
| HyDE (`gpt-4o-mini` + RRF) | Generative passage | 0.5297 | 0.8945 | 0.3457 | 0.5234 | 0.9219 | n/a | 10 | 22 | Not adopted: below the dictionary on 64 queries |
| Step 2: Deterministic Expansion | Hand-written entity/jargon map | **0.5714** | **0.9344** | **0.3767** | **0.6802** | **0.9708** | **0.9474** | **6** | **7** | Ceiling: best score, but hand-written and does not scale |
| LLM Expansion v1 (loose) | Generative keywords | 0.5417 | 0.9128 | 0.3507 | **0.7148** | 0.9349 | 0.9232 | 8 | 16 | Not adopted: below the dictionary on 64 queries |
| LLM Expansion v2 (strict) | Generative keywords | 0.5312 | 0.8932 | 0.3471 | 0.7122 | 0.9180 | 0.9089 | 10 | 18 | Not adopted: below the dictionary on 64 queries |
| Auto Expansion (aliases + mined abbreviations) | Automated tables | n/a | 0.8419 | 0.3686 | 0.4596 | 0.8641 | 0.8159 | n/a | n/a | Rejected: no jargon coverage (section 6) |

The dictionary was written after reading these same 64 queries, so its lead over HyDE and LLM keywords is partly fitted to the test set. HyDE and LLM keywords need no human effort and land a few points below it. Section 7 comes back to LLM keywords as the general option.

---

## 2. Step 1: Title-aware BM25

### Diagnosis

LlamaIndex's `DenseIndexer` embeds each `Document` node with its metadata and text serialized together:

```text
title: CPNG Farfetch Acquisition
kind: corpus

<chunk text>
```

The original `KeywordIndexer` (`src/retrieval/indexing.py`) tokenized only `cleaner.clean(doc.text)` and dropped `doc.metadata["title"]`. 10-K chunk bodies call the company "the Company", so BM25 could not match a query containing `CPNG` or `Farfetch` against the chunk title.

### Change and effect

`KeywordIndexer` got an `include_title: bool = True` flag that tokenizes `f"{title}\n{text}"`.

- BM25 recall at 100 rose 3.36 pp, from 0.5234 to 0.5570, at no extra compute cost.
- RRF nDCG@10 rose 1.67 pp, from 0.2694 to 0.2861, because chunks whose title matched the company and section now scored higher in BM25.
- Union pool recall stayed at 0.8815. The documents BM25 newly found through the title were already in the dense top 100, since dense retrieval already saw the title. Finding documents that both retrievers missed needed expansion on the query side.

---

## 3. Experiment 3A: HyDE (Hypothetical Document Embeddings)

### Idea

HyDE (Gao et al., 2022) asks an LLM to write a passage that would answer the query, then searches with the embedding of that passage. The numbers in the passage may be invented, but its wording is close to the filings: "net cash provided by operating activities less capital expenditures" in place of "FCF".

### Implementation (`src/retrieval/hyde.py`)

Two changes from the default recipe:

1. Default HyDE prompts produce encyclopedia-style text. Our system prompt asks for a 10-K excerpt: *"Write a short excerpt from a company's 10-K annual report that directly answers the question. Include the relevant financial statement line items, figures, and company context."*
2. If the passage drifts off topic, searching with it alone loses hits the raw query would have found. We fuse the original query top 100 and the HyDE top 100 with equal-weight RRF (`k=60`, `include_original=True`).

All 64 responses from `openai/gpt-4o-mini` (`temperature=0`) are cached in `hyde_docs.json`. The total cost was about $0.01.

### Results

HyDE was the first experiment to beat the dense baseline by a clear margin:

- Dense recall at 100 rose 5.60 pp, from 0.8385 to 0.8945.
- Union pool recall rose 4.04 pp, from 0.8815 to 0.9219.
- 4 of the 12 failing baseline queries went from recall 0.000 to 1.000: `q00034`, `q00123` (the LLM resolved the typo "APPL" to "Apple Inc. (AAPL)"), `q00204` ("Capex guidance Alphabet") and `q00210` ("Who runs berkshire").
- Two more failing queries improved: `q00042` (0.333 to 0.667) and `q00187` (0.000 to 0.333).

### Regression on the multi-document query `q00165`

`q00165` ("JnJ Mgmt overview") has 12 relevant chunks covering different executive officers and committees. HyDE dropped its dense recall at 100 from 0.083 to 0.000. A single hypothetical paragraph follows one narrow storyline, so its nearest neighbours cluster around that paragraph and miss the spread of 12 different chunks.

---

## 4. Step 2: Deterministic entity and jargon expansion

### Hypothesis

The queries HyDE fixed were mostly simple vocabulary swaps: `APPL` to Apple, `Capex` to capital expenditures, `berkshire` to Berkshire Hathaway, `headcount` to workforce. `FinDER` covers 20 companies and a recurring set of 10-K accounting concepts. Could a fixed synonym table get HyDE's recall gains with no LLM call, no hallucination risk and no narrowing on multi-document queries?

### Implementation (`src/retrieval/query_expansion.py: DeterministicExpander`)

A word-boundary-matched dictionary with two layers:

1. Entity aliases for all 20 `FinDER` companies. Tickers, names, subsidiaries and common typos map to canonical forms (`"APPL"` to `"AAPL Apple Inc."`, `"JnJ"` to `"Johnson & Johnson JNJ"`, `"GOOGL"` / `"Google"` to `"Alphabet Inc. GOOGL GOOG"`, `"berkshire"` to `"Berkshire Hathaway BRK.A BRK.B"`, `"Coupang"` and `"CPNG"` both ways, `"Linde"` and `"LIN"` both ways).
2. Financial jargon mapped to 10-K wording:
   - `"capex"` to `"capital expenditures purchases of property and equipment additions to property and equipment"`
   - `"mgmt"` / `"who runs"` to `"management executive officers of the registrant directors corporate governance"`
   - `"headcount"` to `"workforce employees number of employees headcount"`
   - `"share repurchase"` / `"buyback"` to `"stock repurchase share repurchases treasury stock"`
   - `"free cash flow"` / `"fcf"` to `"free cash flow operating cash flow less capital expenditures"`
   - `"divestitures"` to `"divestitures sale of business dispositions cash divested"`

The expander appends matches to the query (`f"{query} {added_terms}"`) and keeps the user's original words.

The table was written by reading the 64 labelled queries and covers only the 20 FinDER companies. It does not scale to a new corpus, so we treat its score as the ceiling for a general pipeline (section 8) and do not use it there.

### Results

| Metric | Baseline (`trim`) | Step 1 (Title BM25) | HyDE (`gpt-4o-mini`) | Step 2 (Deterministic Expansion) | Change vs. baseline |
|---|---:|---:|---:|---:|---:|
| Dense `Recall@100` | 0.8385 | 0.8385 | 0.8945 | **0.9344** | +9.59 pp |
| BM25 `Recall@100` | 0.5234 | 0.5570 | 0.5234 | **0.6802** | +15.68 pp |
| Union Pool Recall | 0.8815 | 0.8815 | 0.9219 | **0.9708** | +8.93 pp |
| Dense `Recall@10` | 0.4969 | 0.4969 | 0.5297 | **0.5714** | +7.45 pp |
| Dense `nDCG@10` | 0.3414 | 0.3414 | 0.3457 | **0.3767** | +3.53 pp |
| Failing Queries (out of 64) | 12 | 12 | 10 | **6** | −50% |
| Missing Relevant Instances (out of 103) | 25 | 25 | 22 | **7** | −72% (18 of 25 recovered) |
| Missed by Both Retrievers (%) | 20.39% | 20.39% | 18.45% | **3.88%** | −16.51 pp |

The share of relevant documents missed by both dense and BM25 fell from 20.39% (21/103) to 3.88% (4/103). On `q00165` ("JnJ Mgmt overview"), where HyDE fell to 0/12, the dictionary recovered 10 of the 12 relevant chunks.

---

## 5. Experiment 3B: LLM keyword expansion (`gpt-4o-mini` v1 and v2)

To see whether an LLM could add useful synonyms beyond the dictionary, we built `LLMKeywordExpander` (`gpt-4o-mini`, cached to `expanded_queries.json`) and ran two prompts on top of Step 2:

- v1 (loose prompt): 8 to 12 financial keywords, synonyms, ticker and company aliases, and 10-K line-item names.
- v2 (constrained prompt), written after reading the v1 failures: 5 to 8 specific accounting terms, with unrelated companies and generic 10-K section headers forbidden.

### Results: BM25 gained 3.2 to 3.5 pp, dense recall fell 2.2 to 4.1 pp

| Expansion Variant | Dense R@100 | BM25 R@100 | Union Pool Recall | Dense nDCG@10 | Failing Queries | Missing Doc Instances |
|---|---:|---:|---:|---:|---:|---:|
| Deterministic only (Step 2) | **0.9344** | 0.6802 | **0.9708** | **0.3767** | **6** | **7** |
| LLM Expansion v1 (8 to 12 keywords) | 0.9128 (−2.16 pp) | **0.7148** (+3.46 pp) | 0.9349 (−3.59 pp) | 0.3507 | 8 (+2) | 16 (+9) |
| LLM Expansion v2 (5 to 8 keywords) | 0.8932 (−4.12 pp) | 0.7122 (+3.20 pp) | 0.9180 (−5.28 pp) | 0.3471 | 10 (+4) | 18 (+11) |

Both variants stay a few points below the dictionary on these 64 queries, and still well above the no-expansion baseline on dense recall at 100 (0.8385), without any hand-written list.

### What the cached outputs show

| Query | LLM keywords (excerpt) | What went wrong |
|---|---|---|
| `q00048`: *"any highlights from Visa 2023"* | `"...NVIDIA Corporation NVDA..."` | Entity hallucination. The LLM added NVIDIA to a Visa query, which pulled the dense query embedding toward `NVDA` 10-K chunks. |
| `q00165`: *"JnJ Mgmt overview"* | `"Risk Factors, Company Strategy, Management Responsibilities"` | Generic section headers. Every 10-K has "Risk Factors" and "Company Strategy", and adding them diluted the "executive officers" signal. |
| `q00027`: *"asset divestitures Linde"* | `"Linde AG, property plant and equipment, investments, segment reporting"` | Accounting distractors. "property, plant and equipment" and "segment reporting" pulled dense retrieval toward CapEx and segment notes, away from the GIST divestiture note. |
| `q00022`: *"CPNG free cash flow"* | `"net cash used in investing activities, cash flow statement, financial performance"` | Dilution. Generic "financial performance" wording weakened the FCF signal. |

### Why BM25 gained while dense lost

In BM25 a generic term like "financial performance" has a low IDF weight and does not remove exact matches on rare terms. A dense bi-encoder pools the whole query into one 768-dimensional vector, so every added word moves that vector toward the average of all the words. Eight generic 10-K terms move it away from the target passage.

At this stage we kept the dictionary for stage 1. Section 7 retests LLM keywords with a stronger model, because they are the option that works on a new corpus.

---

## 6. Experiment 3C: Building the expansion automatically

The dictionary covers only the 20 companies in the test set. This experiment tried to replace it with two tables built from the data.

### Method

1. Company names from the corpus tickers. Every FinDER `corpus_id` starts with a ticker (`MSFT20230014` is Microsoft), which gives the 20 tickers without a hand list. One LLM call (`openai/gpt-6-luna`) returned the names each company goes by, saved as `alias_table.json`. For example, `GOOGL` maps to Alphabet and Google.
2. Abbreviations mined from the filings. Filings often define their own shorthand, as in "capital expenditures (CapEx)". We scanned all 13,867 passages for that pattern, checked that the abbreviation's letters match the preceding words (a Schwartz-Hearst style check), and kept pairs seen at least 3 times. That gave 35 entries, such as `pcaob` and `gdpr`.
3. At query time the expander looks for a known company in the query (exact match first, then fuzzy, so the typo `APPL` still finds `AAPL`) and appends the ticker and company names. Legal suffixes like "Inc." and "Corporation" are dropped because every company's filings contain them. An all-caps abbreviation found in the mined table gets its long form appended. The original query always stays.

### Example

`Capex guidance Alphabet`: `Alphabet` is in the alias table, so the matcher picks `GOOGL` and the query becomes `Capex guidance Alphabet GOOGL Alphabet Google`. `Capex` is not all caps and was never mined, so it is left alone.

The dictionary adds "capital expenditures purchases of property and equipment" to the same query, which is the wording the 10-K uses. The automatic version only repeats company names the query already has. Two more real outputs: `APPL risk factors` becomes `APPL risk factors AAPL Apple`, and `PCAOB findings at Apple` gets "public company accounting oversight board" plus the Apple names.

### Results on FinDER

All runs use the Phase 3 setup (`bge-base-en-v1.5`, title-aware BM25, top-100 pools, CombSUM at the fixed alpha of 0.20, no tuning) on the 64 labelled queries. The dictionary and no-expansion rows reproduced the earlier numbers exactly.

| Expansion | Dense nDCG@10 | Dense R@100 | BM25 R@100 | Union R@100 | CombSUM nDCG@10 | Final fused nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.3414 | 0.8385 | 0.5570 | 0.8815 | 0.3753 | 0.5179 |
| Hand dictionary (Step 2) | 0.3767 | 0.9344 | 0.6802 | 0.9708 | 0.3869 | 0.5738 |
| Auto: aliases + abbreviations | 0.3686 | 0.8419 | 0.4596 | 0.8641 | 0.3713 | 0.5033 |
| Auto: aliases only | 0.3607 | 0.8419 | 0.4596 | 0.8641 | 0.3655 | not run |
| Auto: abbreviations only | 0.3492 | 0.8385 | 0.5570 | 0.8815 | 0.3753 | not run |

"Final fused" is the Phase 4 pipeline: title in the reranker input, a 10% blend of the first-stage score, the company filter, and the raw query sent to the reranker.

The automatic version raised dense nDCG@10 over no expansion (0.3686 against 0.3414), but BM25 recall at 100 dropped from 0.557 to 0.460 and the final score fell below the no-expansion run (0.5033 against 0.5179), well short of the dictionary (0.5738).

### Why it fell short

- The dictionary's gains came from jargon: capex, mgmt, headcount, "who runs", divestitures and free cash flow. Filings rarely define those words in the "long form (ABBR)" pattern, so the mined table does not have them. It holds mostly regulators and legal terms.
- Alias expansion mostly repeats the query. Adding `Microsoft` to a query that says `MSFT` shifts BM25 weight toward the company name and away from the topic words.
- The losses are on the jargon queries. Against the dictionary, first-stage nDCG@10 is worse on 15 queries, better on 15 and tied on 34. The largest drops are `Who runs berkshire` (1.0 to 0), `TSLA Capex guidance in 2024` (1.0 to 0) and `Updates on Oracle's headcount` (0.77 to 0). In the final fused ranking the automatic version is worse on 15 queries, better on 3 and tied on 46.

---

## 7. Experiment 3D: BM25 or SPLADE, and which expansion to carry forward

The hand dictionary covers 20 companies and was written after reading these 64 queries, so it will not carry to a new corpus. This section looks for a stage 1 that needs no hand-written list. It asks two questions on the 64 labelled FinDER queries: does SPLADE beat BM25 as the sparse retriever, and which automatic expansion helps most (none, the automatic tables of section 6, or LLM keywords)?

### Setup

`SpladeIndexer` in `src/retrieval/indexing.py` encodes `title\ntext` for every chunk with a sentence-transformers `SparseEncoder` on mps. Each passage becomes a weighted bag of BERT vocabulary terms, including terms that are not in the text, and the score is the dot product of query and passage vectors. The index is a scipy sparse matrix cached under `indexes/`. The model is `naver/splade-cocondenser-ensembledistil`, selected with `--splade-model`. We checked that its vectors match the model card formula computed by hand (maximum difference 0.0). The same encoder runs on queries and passages, so the query side costs a full BERT pass. The model reads at most 512 tokens, which truncates 410 of the 13,863 FinDER passages (3.0%), 46 of 180 on FinanceBench and 13 of 92 on FinQABench.

We tried `opensearch-project/opensearch-neural-sparse-encoding-v2-distill` first and dropped it. It had lower pool recall (CombSUM recall at 100 of 0.9141 against 0.9453 for naver, measured with the hand dictionary) and a lower no-expansion final score (0.4946 against 0.5003 without a filter).

Everything else is fixed: `bge-base-en-v1.5`, top 100 per retriever, min-max CombSUM with the sparse weight at 0.20, and the reranker setup of docs 05 and 06 (title in the input, raw query, beta 0.1, no MaxP). The company filter is GLiNER2 plus the Wikidata alias table (section 8). The keyword rows read the cached LLM keywords of section 5 (`gpt-6-luna` and `gpt-4o-mini`). Nothing was tuned.

### Results on FinDER

"Sparse R@100" is the sparse retriever on its own. "Union R@100" is the share of relevant chunks inside the dense top 100 plus the sparse top 100. The last two columns are the final fused nDCG@10 with the company filter, and without it.

| Expansion | Sparse | Dense R@100 | Sparse R@100 | Union R@100 | CombSUM R@100 | CombSUM nDCG@10 | Final, filter | Zero-hit | Final, no filter |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| None | BM25 | 0.8385 | 0.5570 | 0.8815 | 0.8333 | 0.3753 | 0.5129 | 20 | 0.4973 |
| None | SPLADE | 0.8385 | 0.7669 | 0.8776 | 0.8359 | 0.3616 | 0.5065 | 21 | 0.5003 |
| Auto: aliases + abbreviations | BM25 | 0.8419 | 0.4596 | 0.8641 | 0.8159 | 0.3713 | 0.5033 | 21 | 0.4955 |
| Auto: aliases + abbreviations | SPLADE | 0.8419 | 0.8021 | 0.8854 | 0.8438 | 0.3880 | 0.5098 | 20 | 0.5060 |
| LLM keywords, `gpt-4o-mini` | SPLADE | 0.9128 | 0.8906 | 0.9531 | 0.9310 | 0.4421 | 0.5495 | 15 | 0.5356 |
| LLM keywords, `gpt-6-luna` | BM25 | 0.8971 | 0.8451 | 0.9544 | 0.9154 | 0.4312 | **0.5640** | 14 | 0.5409 |
| LLM keywords, `gpt-6-luna` | SPLADE | 0.8971 | 0.8516 | 0.9609 | 0.9219 | 0.4268 | 0.5611 | 14 | 0.5458 |

Section 6 reports the automatic BM25 row with the hand filter, so its final column differs slightly from this one.

What the table shows:

- The expansion choice moves the score far more than the sparse retriever does. Going from no expansion to `gpt-6-luna` keywords lifts the final score by about 5 pp (0.5129 to 0.5640 with BM25) and cuts zero-hit queries from 20 to 14. Swapping BM25 for SPLADE moves it by at most 0.6 pp, and the sign flips between rows.
- The automatic tables leave dense recall at 100 almost unchanged (0.8385 to 0.8419) and the final score within noise of no expansion. The LLM writes the jargon and line-item terms the tables lack, and dense recall at 100 rises to 0.8971.
- SPLADE is the better retriever on its own (recall at 100 of 0.77 against 0.56 without expansion), but it overlaps dense more than BM25 does, so it adds little in the fusion.
- The company filter adds 0.4 to 2.3 pp, more with the keywords than without them (2.3 pp for BM25, 1.5 pp for SPLADE).
- The stronger keyword model helps: `gpt-4o-mini` keywords reach 0.5495 against 0.5611 for `gpt-6-luna` with the same SPLADE setup.

The 64 queries are a small set, and one query is worth about 0.5 pp, so differences under 1 pp should be read as ties.

### BM25 and SPLADE on the other two passage datasets

No keywords here, because the keyword cache covers only the FinDER queries. CombSUM nDCG@10 at the same fixed weights:

| Dataset | Queries | BM25 | SPLADE | Dense alone |
|---|---:|---:|---:|---:|
| FinDER | 64 | 0.3753 | 0.3616 | 0.3414 |
| FinQABench | 30 | 0.9131 | 0.9087 | 0.8964 |
| FinanceBench | 45 | 0.7763 | 0.7887 | 0.7662 |

Recall at 100 is 1.0 for both retrievers on the two small corpora (fewer than 200 chunks), so only the ranking differs. The two retrievers land within 1.4 pp of each other on all three datasets, in both directions.

### What it costs

Measured on this Mac (mps, 13,863 FinDER passages, 64 queries):

| | BM25 | SPLADE naver |
|---|---:|---:|
| Index on disk | 11 MB | 9.9 MB (139 nonzero terms per passage) |
| Build time | seconds | 326 s |
| Query latency | about 8 ms (p50) | 15.4 ms p50, 17.8 ms p95 |
| Extra memory | none | one BERT model, peak RSS about 1.4 GB |

SPLADE adds about 7 ms per query. The reranker takes about 1.2 s for 100 pairs. The LLM keyword call is the one large new cost, and we have not timed it. The answer-generation times in the diagram are third-party estimates for GPT-6.1 Sol (Artificial Analysis: [low effort](https://artificialanalysis.ai/models/gpt-6-1-sol-low/providers), about 1.8 s to the first token at 74 tokens/s; [high effort](https://artificialanalysis.ai/ja/models/gpt-6-1-sol-high/providers), about 29 s and 48 tokens/s), with a 300-token answer assumed.

```mermaid
flowchart LR
    Q["Query"] --> K["LLM keywords<br/>1 call, not timed"]
    K --> D["Dense bge-base<br/>query encode"]
    K --> S["Sparse<br/>BM25 8 ms or SPLADE 15 ms"]
    D --> F["CombSUM<br/>top 100, under 1 ms"]
    S --> F
    F --> R["Reranker<br/>100 pairs, about 1.2 s"]
    R --> L["Answer LLM<br/>low effort about 6 s<br/>high effort about 35 s"]
```

At low effort the answer takes about 7 s from the reranker onward, and about 36 s at high effort. The sparse stage is under 1% of either total.

### Decision

Use LLM keywords for stage 1. BM25 and SPLADE perform the same here, so BM25 is the default because it needs no model and builds in seconds. SPLADE stays available with `--sparse splade`. Not tested: SPLADE or BM25 with keywords on FinQABench and FinanceBench, and a larger set of queries.

Reproduce (stage 1 for the `gpt-6-luna` rows, then rerank):

```bash
uv run python -m src.run_finder_diagnostics --expander llm_keywords --expansion-cache results/finder_analysis/llm_expansion_gpt6luna/expanded_queries.json --bm25-include-title --combsum-alpha 0.20 [--sparse splade --splade-model naver/splade-cocondenser-ensembledistil] --out-dir results/finder_analysis/<run>
uv run python -m src.run_finder_rerank --runs-dir results/finder_analysis/<run> --pool combsum --combsum-alpha 0.20 --top-n 100 --include-title --fusion-weight 0.1 [--company-filter --entities-json results/finder_analysis/gliner2_base_v1_entities.json --alias-table results/finder_analysis/auto_expansion/wikidata_alias_table.json] --out-dir results/finder_analysis/<rerank_dir>
# no expansion: --expander identity; automatic tables: --expander auto
```

## 8. The baseline we carry forward: no hand-written lists

The best score in this document, 0.5738, needs the dictionary, so we keep it as the ceiling and build the baseline without it. All later runs start from this pipeline.

```mermaid
flowchart TD
    Q["Query"] --> K["LLM keywords<br/>gpt-6-luna, cached"]
    Q --> G["GLiNER2<br/>finds company names"]
    K --> D["Dense bge-base<br/>title is embedded"]
    K --> S["BM25 or SPLADE naver<br/>sparse retriever"]
    D --> F["CombSUM: 0.8 dense + 0.2 sparse<br/>top 100"]
    S --> F
    G --> W["Wikidata alias table<br/>name to ticker"]
    W --> C["Company filter on the pool<br/>keep that company's chunks<br/>no name found: pool unchanged"]
    F --> C
    C --> R["bge-reranker-base<br/>title + text vs raw query"]
    R --> B["Blend 0.9 rerank + 0.1 stage 1"]
    B --> T["Top 10"]
```

The reranker setup is the one from docs 05 and 06: top-100 pool, title in the input, the raw query, beta 0.1, no MaxP. Only stage 1 and the filter changed.

### How the filter works

GLiNER is a small zero-shot entity tagger (about 200M parameters, Apache-2.0, about 36 ms per query on CPU). We give it the labels "company name" and "stock ticker symbol", and it returns the spans it finds, such as "Alphabet" or "AWS". A table then maps each name to a ticker. The table comes from Wikidata: for each ticker found in the corpus ids (20 for FinDER), one SPARQL call returns the company's names, alternate names, short names, subsidiaries and brands, and the result is cached in a JSON file (`build_wikidata_alias_table`). Wikidata gives AWS to AMZN, GCP and Google to GOOGL, and JP Morgan to JPM. The table is used only to filter the stage-1 pool before reranking, never to expand queries. When no name maps, a second exact-match pass over the raw query runs, and if that finds nothing the pool is left alone. Later runs read the cached file, so the API is needed once per corpus. `src/extract_query_entities.py` produces the entity file and has to run in a separate Python 3.12 environment with older torch.

### Numbers

These are the section 7 rows for `gpt-6-luna` keywords on the 64 labelled FinDER queries.

| Sparse retriever | Union R@100 | CombSUM R@100 | CombSUM nDCG@10 | Final nDCG@10 | Zero-hit queries | Final, no filter |
|---|---:|---:|---:|---:|---:|---:|
| BM25 (title-aware) | 0.9544 | 0.9154 | 0.4312 | **0.5640** | 14 | 0.5409 |
| SPLADE naver | 0.9609 | 0.9219 | 0.4268 | 0.5611 | 14 | 0.5458 |

The hand-dictionary ceiling is 0.5738, so the baseline sits 1 to 1.3 pp below it, with 14 zero-hit queries against 11. The baseline is 5 pp above the same pipeline without keywords (0.5129 with BM25). The GLiNER + Wikidata filter keeps the right company on 60 of 64 queries and maps none to a wrong company. The four misses are two `appl` typos, "berkshire" alone, and `Capex guidance Alphabet`, where GLiNER found nothing.

### Why this design

Each choice comes from one of the experiments above.

- Expansion stays, written by an LLM. Without it the final score is about 0.51. The dictionary lifted dense recall at 100 from 0.8385 to 0.9344, and no sparse swap reproduces that. The cached `gpt-6-luna` keywords get dense recall to 0.8971 and the final score to 0.5640. HyDE in section 3 also repaired queries the no-expansion pipeline misses, such as `Capex guidance Alphabet`, `Who runs berkshire` and an `APPL` typo.
- The automatic tables were not enough (sections 6 and 7). The aliases mostly repeat words already in the query, and the abbreviation table found PCAOB and GDPR but not capex or mgmt.
- BM25 and SPLADE tie. SPLADE retrieves better alone, but with keywords the final scores differ by 0.3 pp, and on FinQABench and FinanceBench the two stay within 1.4 pp. BM25 is cheaper, so it is the default.
- The company filter stays, with a general detector. It adds 1.5 to 2.3 pp with keywords. The hand detector missed Nvidia and P&G because its strings match no corpus id. A fixed company list does not carry over to a new corpus, while an entity tagger plus a public knowledge base does. A regex filter built from the LLM alias table ties it, so having a filter matters more than which one.
- MaxP stays off. Only 2.6% of FinDER chunks exceed 512 tokens, and doc 06 measured -0.24 pp.

### What we did not do

- The keyword cache holds only the 64 labelled queries, so a new query needs a live LLM call of a few seconds. We expanded every query, and expanding only the queries where no company maps is untested.
- Keywords were not run on FinQABench and FinanceBench.
- The comparison with the ceiling uses the same 64 queries the dictionary was written from, which favours the dictionary.
- The follow-up run on Colab used `bge-m3` and `BAAI/bge-reranker-v2-m3`, and moved the company filter before the search. It scored 0.5699 ([doc 07, section 11](./07_long_context_embedders_and_rerankers.md)).

---

**Next Deep Dive:** [**05, Phase 4: Score-Based Hybrid Fusion (CombSUM) and Context-Aware Cross-Encoder Reranking →**](./05_hybrid_fusion_and_reranking_pipeline.md)
