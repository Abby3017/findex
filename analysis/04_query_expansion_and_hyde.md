# 04 — Phase 3: Bridging the Vocabulary Gap — Metadata Symmetry, HyDE, LLM Expansion & Deterministic Maps

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 03 — Preprocessing & Representation Ablations](./03_preprocessing_and_representation_ablations.md)

---

## 1. Objective of Phase 3

Having proven in Phase 2 that surface-level text cleaning cannot recover the 25 missing relevant documents on `FinDER`, Phase 3 targeted the two root causes identified in our Task 2/3 failure audit:
1. **Structural Metadata Loss in BM25:** `KeywordIndexer` ignored `doc.metadata["title"]`, rendering company tickers (`CPNG`, `ADBE`, `LIN`) and section headers invisible to lexical search.
2. **Entity & Financial Jargon Vocabulary Gap:** Queries use tickers, common typos (`APPL`), and analyst shorthand (`Capex`, `Mgmt`, `headcount`, `Who runs berkshire`), while 10-K filings use formal corporate and GAAP terminology.

We designed and evaluated **five experiments** across three distinct technical paradigms:
- **Indexing Fix (Step 1):** Title-Aware BM25 (`include_title=True`).
- **Generative Passage Expansion:** **HyDE** (Hypothetical Document Embeddings via `gpt-4o-mini` + RRF with the original query).
- **Deterministic Domain Expansion (Step 2):** Hand-curated 20-company entity alias + financial jargon expansion dictionary.
- **Generative Keyword Expansion (LLM v1 & v2):** Prompting `gpt-4o-mini` to generate 10-K synonym keywords (loose 8–12 keyword prompt vs. constrained 5–8 keyword prompt).

### Master Comparison Table — Phase 3 Experiments on `FinDER`

| Experiment | Paradigm | Dense R@10 | Dense R@100 | Dense nDCG@10 | BM25 R@100 | Union Pool Recall | CombSUM R@100 | Failing Queries | Missing Doc Instances | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **Baseline (`trim`)** | None | 0.4969 | 0.8385 | 0.3414 | 0.5234 | 0.8815 | — | 12 | 25 | Baseline |
| **Step 1: Title-Aware BM25** | Metadata Symmetry | 0.4969 | 0.8385 | 0.3414 | **0.5570** | 0.8815 | 0.8333 | 12 | 25 | **Adopted** (+3.36 pp BM25) |
| **HyDE (`gpt-4o-mini` + RRF)** | Generative Passage | 0.5297 | 0.8945 | 0.3457 | 0.5234 | 0.9219 | — | 10 | 22 | Good, Superseded by Step 2 |
| **Step 2: Deterministic Expansion** | Curated Entity/Jargon Map | **0.5714** | **0.9344** | **0.3767** | **0.6802** | **0.9708** | **0.9474** | **6** | **7** | **Adopted (Winner)** |
| **LLM Expansion v1 (Loose)** | Generative Keywords | 0.5417 | 0.9128 | 0.3507 | **0.7148** | 0.9349 | 0.9232 | 8 | 16 | **Rejected** (Hallucinations) |
| **LLM Expansion v2 (Strict)** | Generative Keywords | 0.5312 | 0.8932 | 0.3471 | 0.7122 | 0.9180 | 0.9089 | 10 | 18 | **Rejected** (Diluted Dense) |
| **Auto Expansion (aliases + mined abbreviations)** | Automated Tables | n/a | 0.8419 | 0.3686 | 0.4596 | 0.8641 | 0.8159 | n/a | n/a | **Rejected** (no jargon coverage, see §6) |

---

## 2. Step 1: Fixing the Metadata Asymmetry — Title-Aware BM25

### Technical Diagnosis
In LlamaIndex, `DenseIndexer` embeds `Document` nodes by serializing both metadata and text:
```text
title: CPNG Farfetch Acquisition
kind: corpus

<chunk text>
```
Our original `KeywordIndexer` (`src/retrieval/indexing.py`), however, tokenized `cleaner.clean(doc.text)` directly—**dropping `doc.metadata["title"]`**. Because 10-K chunk bodies refer to the company as `"the Company"`, BM25 had no way of matching a query containing `"CPNG"` or `"Farfetch"` against the chunk's title.

### Implementation & Impact
We added `include_title: bool = True` to `KeywordIndexer`, prepending `f"{title}\n{text}"` prior to alphanumeric tokenization:
- **BM25 `Recall@100` jumped by +3.36 pp (`0.5234 → 0.5570`)** at zero extra compute cost.
- **RRF `nDCG@10` rose by +1.67 pp (`0.2694 → 0.2861`)** because BM25 assigned much higher confidence scores to chunks whose title matched the target company and section.
- *Why didn't Union Pool Recall change yet (`0.8815 → 0.8815`)?* Because the documents that BM25 newly discovered via `title` were already inside Dense's top-100 pool (since Dense already saw `title`). To unlock *new* documents that both retrievers missed, we needed query-side vocabulary expansion.

---

## 3. Experiment 3A: HyDE (Hypothetical Document Embeddings)

### What Is HyDE & Why We Tried It
**HyDE** (Gao et al., 2022) bridges the query-document style gap by prompting an LLM to generate a *hypothetical ideal document passage* answering the query, and then embedding that passage to search the vector index. Even if the LLM hallucinates specific numbers, its generated prose uses authentic domain vocabulary (*"net cash provided by operating activities less capital expenditures"* instead of *"FCF"*).

### Our Engineering Implementation (`src/retrieval/hyde.py`)
Standard off-the-shelf HyDE implementations suffer from two known failure modes:
1. **Generic Essay Style:** Default HyDE prompts generate Wikipedia-style essays rather than SEC Form 10-K excerpts. We engineered a **10-K-specific system prompt**: *"Write a short excerpt from a company's 10-K annual report that directly answers the question. Include the relevant financial statement line items, figures, and company context."*
2. **Hallucination Eviction on Specific Queries:** If the hypothetical passage drifts off-topic, replacing the original query vector evicts hits that the raw query would have found. We mitigated this by **fusing the Original Query Top-100 and the HyDE Passage Top-100 via equal-weight RRF (`k=60`, `include_original=True`)**. All 64 responses from `openai/gpt-4o-mini` (`temperature=0`) were cached in `hyde_docs.json` (~$0.01 total cost).

### How HyDE Performed
HyDE was the **first experiment to significantly beat the Dense baseline**:
- **Dense `Recall@100` surged +5.60 pp (`0.8385 → 0.8945`)**.
- **Union Pool Recall rose +4.04 pp (`0.8815 → 0.9219`)**.
- **4 of the 12 completely failing baseline queries were 100% fixed (`Recall@100`: `0.000 → 1.000`):**
  - `q00034`, `q00123` (*"APPL"* typo automatically resolved by the LLM to *"Apple Inc. (AAPL)"*), `q00204` (*"Capex guidance Alphabet"*), and `q00210` (*"Who runs berkshire"*).
- **2 additional failing queries improved substantially:** `q00042` (`0.333 → 0.667`) and `q00187` (`0.000 → 0.333`).

### The Nuance We Caught: Why HyDE Regressed on Multi-Doc Query `q00165`
On `q00165` (*"JnJ Mgmt overview"*, which has **12 relevant chunks** covering different executive officers and committees), Dense `Recall@100` dropped from `0.083 → 0.000`. Why? A single hypothetical 10-K paragraph commits to one narrow narrative structure, pulling top-100 neighbors tightly around that single synthetic paragraph and reducing topical breadth across 12 distinct chunks.

---

## 4. Step 2: Deterministic Entity & Financial Jargon Expansion (The Breakthrough)

### Hypothesis
Inspecting the exact queries that HyDE fixed (`APPL` → `Apple`, `Capex` → `capital expenditures`, `berkshire` → `Berkshire Hathaway`, `headcount` → `workforce`) revealed a critical insight:
> **`FinDER` covers a closed universe of 20 companies and recurring 10-K accounting concepts.** Can a deterministic, zero-latency, zero-hallucination synonym expander capture all of HyDE's recall gains *without* LLM latency, API dependency, or multi-doc topical narrowing?

### Implementation (`src/retrieval/query_expansion.py: DeterministicExpander`)
We built an inspectable, word-boundary-matched expansion dictionary with two layers:
1. **Bidirectional Entity Alias Map (All 20 `FinDER` Companies):** Maps tickers, company names, subsidiaries, and common typos to canonical forms (`"APPL"` → `"AAPL Apple Inc."`, `"JnJ"` → `"Johnson & Johnson JNJ"`, `"GOOGL"` / `"Google"` → `"Alphabet Inc. GOOGL GOOG"`, `"berkshire"` → `"Berkshire Hathaway BRK.A BRK.B"`, `"Coupang"` ↔ `"CPNG"`, `"Linde"` ↔ `"LIN"`).
2. **Financial & 10-K Jargon Map:** Maps informal search shorthand to SEC Form 10-K terminology:
   - `"capex"` → `"capital expenditures purchases of property and equipment additions to property and equipment"`
   - `"mgmt"` / `"who runs"` → `"management executive officers of the registrant directors corporate governance"`
   - `"headcount"` → `"workforce employees number of employees headcount"`
   - `"share repurchase"` / `"buyback"` → `"stock repurchase share repurchases treasury stock"`
   - `"free cash flow"` / `"fcf"` → `"free cash flow operating cash flow less capital expenditures"`
   - `"divestitures"` → `"divestitures sale of business dispositions cash divested"`

Crucially, `DeterministicExpander` **appends** matched expansions to the original query text (`f"{query} {added_terms}"`), never erasing the user's original words.

### Result: Massive Gains Across Every Retriever and Metric

| Metric | Baseline (`trim`) | Step 1 (Title BM25) | HyDE (`gpt-4o-mini`) | **Step 2 (Deterministic Expansion)** | Δ vs. Baseline |
|---|---:|---:|---:|---:|---:|
| **Dense `Recall@100`** | 0.8385 | 0.8385 | 0.8945 | **0.9344** | **+9.59 pp** |
| **BM25 `Recall@100`** | 0.5234 | 0.5570 | 0.5234 | **0.6802** | **+15.68 pp** |
| **Union Pool Recall** | 0.8815 | 0.8815 | 0.9219 | **0.9708** | **+8.93 pp** |
| **Dense `Recall@10`** | 0.4969 | 0.4969 | 0.5297 | **0.5714** | **+7.45 pp** |
| **Dense `nDCG@10`** | 0.3414 | 0.3414 | 0.3457 | **0.3767** | **+3.53 pp** |
| **Failing Queries (out of 64)** | 12 | 12 | 10 | **6** | **−50% (Cut in half)** |
| **Missing Relevant Instances (out of 103)**| 25 | 25 | 22 | **7** | **−72% (18 of 25 recovered!)** |
| **Missed by Both Retrievers (%)** | 20.39% | 20.39% | 18.45% | **3.88%** | **−16.51 pp** |

Look at the bottom row: the share of ground-truth relevant documents missed by *both* Dense and BM25 plummeted from **20.39% (21/103) down to just 3.88% (4/103)**! Even on the notorious 12-document query `q00165` (*"JnJ Mgmt overview"*), where HyDE regressed to `0/12`, deterministic expansion recovered **10 of the 12 relevant chunks**!

---

## 5. Experiment 3B: Why LLM Keyword Expansion (`gpt-4o-mini` v1 & v2) Lost to the Deterministic Dictionary

To test whether an LLM could discover additional query-specific synonyms beyond our curated dictionary, we implemented `LLMKeywordExpander` (`gpt-4o-mini`, cached to `expanded_queries.json`) and tested two prompt iterations on top of Step 2:
- **LLM v1 (Loose Prompt):** Asked for 8–12 financial keywords, synonyms, ticker/company aliases, and 10-K line-item names.
- **LLM v2 (Constrained Prompt):** Tightened after inspecting v1 failures; restricted to 5–8 specific accounting terms, explicitly forbidding unrelated companies and generic 10-K section headers.

### Results: LLM Keywords Helped Sparse BM25 (+3.5 pp) But Damaged Dense Retrieval (−2.2 to −4.1 pp)

| Expansion Variant | Dense R@100 | BM25 R@100 | Union Pool Recall | Dense nDCG@10 | Failing Queries | Missing Doc Instances |
|---|---:|---:|---:|---:|---:|---:|
| **Deterministic Only (Step 2)** | **0.9344** | 0.6802 | **0.9708** | **0.3767** | **6** | **7** |
| **LLM Expansion v1 (8–12 keywords)** | 0.9128 (−2.16 pp) | **0.7148** (+3.46 pp) | 0.9349 (−3.59 pp) | 0.3507 | 8 (+2) | 16 (+9) |
| **LLM Expansion v2 (5–8 keywords)** | 0.8932 (−4.12 pp) | 0.7122 (+3.20 pp) | 0.9180 (−5.28 pp) | 0.3471 | 10 (+4) | 18 (+11) |

### Root-Cause Inspection of `expanded_queries.json`

Inspecting the actual LLM outputs explained the divergence between BM25 and Dense retrieval:

| Query | LLM Generated Keywords (Excerpt) | Failure Mechanism |
|---|---|---|
| `q00048`: *"any highlights from Visa 2023"* | `"...NVIDIA Corporation NVDA..."` | **Entity Hallucination:** The LLM hallucinated *NVIDIA* on a *Visa* query, pulling the dense query embedding directly toward `NVDA` 10-K chunks! |
| `q00165`: *"JnJ Mgmt overview"* | `"Risk Factors, Company Strategy, Management Responsibilities"` | **Broad Section Header Contamination:** Every 10-K contains `"Risk Factors"` and `"Company Strategy"`. Appending these high-frequency boilerplate headers diluted the specific `"executive officers"` vector neighborhood. |
| `q00027`: *"asset divestitures Linde"* | `"Linde AG, property plant and equipment, investments, segment reporting"` | **Accounting Distractor Drift:** `"property, plant and equipment"` and `"segment reporting"` pulled dense retrieval toward standard CapEx/segment notes rather than the GIST divestiture note. |
| `q00022`: *"CPNG free cash flow"* | `"net cash used in investing activities, cash flow statement, financial performance"` | **Signal Dilution:** Generic `"financial performance"` phrasing weakened the specific FCF signal. |

### Senior Engineering Takeaway
> **Why did extra LLM keywords help BM25 (+3.46 pp) while hurting Dense (−2.16 pp)?**
> In **sparse BM25**, adding a generic term like `"Financial Performance"` has low IDF weight and does not erase exact-match hits on high-IDF terms. In **dense bi-encoders**, however, every appended word shifts the single pooled 768-dimensional query vector toward the centroid of all words in the prompt. Appending 8 generic 10-K terms moves the query vector away from the precise target passage.
>
> **Decision:** Reject LLM keyword expansion; adopt **Deterministic Expansion (Step 2)** as our production Stage-1 query processor.

---

## 6. Experiment 3C: Can We Build the Expansion Automatically?

The deterministic dictionary works, but built for only 20 companies in the test set. So we tried to replace it with two pieces that build themselves from the data.

### What we did

1. **Company names from the corpus tickers.** Every FinDER `corpus_id` starts with a ticker (`MSFT20230014` is Microsoft), which gives us 20 tickers without writing a list. We asked an LLM once (`openai/gpt-6-luna`) for the names each company goes by, and saved the answer as `alias_table.json`. For example, `GOOGL` maps to Alphabet and Google.
2. **Abbreviations mined from the filings.** Filings often define their own shorthand, as in "capital expenditures (CapEx)". We scanned all 13,867 passages for that pattern, checked that the letters of the abbreviation match the words before it (a Schwartz-Hearst style check), and kept pairs we saw at least 3 times. That gave 35 entries, such as `pcaob` and `gdpr`.
3. **At query time.** The expander looks for a known company in the query (exact match first, then fuzzy, so the typo `APPL` still finds `AAPL`) and appends the ticker and company names. Legal words like "Inc." and "Corporation" are dropped because they appear in every company's filings. Any abbreviation typed in capitals that is in the mined table gets its long form appended. The original query always stays.

### One example

Take `Capex guidance Alphabet`:

- `Alphabet` is in the alias table, so the matcher picks `GOOGL`.
- The names for `GOOGL` are added, and the query becomes `Capex guidance Alphabet GOOGL Alphabet Google`.
- `Capex` is not in all caps and was never mined, so it is left alone.

The hand dictionary turns the same query into one that also contains "capital expenditures purchases of property and equipment", which is the wording the 10-K uses. The automatic version only repeated company names the query already had. Two other real outputs: `APPL risk factors` becomes `APPL risk factors AAPL Apple`, and `PCAOB findings at Apple` gets the long form "public company accounting oversight board" added along with the Apple names.

### Results on FinDER

All runs use the Phase 3 setup (`bge-base-en-v1.5`, title-aware BM25, top-100 pools, CombSUM at the fixed alpha of 0.20, no tuning), on the 64 labelled queries. The hand dictionary and no-expansion rows reproduced the earlier numbers exactly.

| Expansion | Dense nDCG@10 | Dense R@100 | BM25 R@100 | Union R@100 | CombSUM nDCG@10 | Final fused nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| None | 0.3414 | 0.8385 | 0.5570 | 0.8815 | 0.3753 | 0.5179 |
| Hand dictionary (Step 2) | 0.3767 | 0.9344 | 0.6802 | 0.9708 | 0.3869 | 0.5738 |
| Auto: aliases + abbreviations | 0.3686 | 0.8419 | 0.4596 | 0.8641 | 0.3713 | 0.5033 |
| Auto: aliases only | 0.3607 | 0.8419 | 0.4596 | 0.8641 | 0.3655 | not run |
| Auto: abbreviations only | 0.3492 | 0.8385 | 0.5570 | 0.8815 | 0.3753 | not run |

"Final fused" is the Phase 4 pipeline: title in the reranker input, a 10% blend of the first-stage score, the company filter, and the raw query sent to the reranker.

The automatic version beat no expansion on dense nDCG@10 (0.3686 against 0.3414), but BM25 recall at 100 dropped from 0.557 to 0.460, and the final score ended up below the no-expansion run (0.5033 against 0.5179). It is well short of the hand dictionary (0.5738).

### Why it fell short

- **The jargon is what made the dictionary work.** Capex, mgmt, headcount, "who runs", divestitures and free cash flow are the queries it fixed. Filings rarely define those words in the "long form (ABBR)" pattern, so the mined table does not contain them. It holds mostly regulators and legal terms.
- **Alias expansion mostly repeats the query.** Turning `MSFT` into `Microsoft` adds words the query already carries. That moves BM25 weight toward the company name and away from the topic words.
- **The losses are the jargon queries.** Against the dictionary, first-stage nDCG@10 is worse on 15 queries, better on 15 and tied on 34. The worst drops are `Who runs berkshire` (1.0 to 0), `TSLA Capex guidance in 2024` (1.0 to 0) and `Updates on Oracle's headcount` (0.77 to 0). In the final fused ranking the automatic version is worse on 15 queries, better on 3 and tied on 46.

---

## 7. Experiment 3D: SPLADE instead of BM25, and two-way ticker expansion

### What we tried

Two separate changes to stage 1, tested alone and together.

1. SPLADE as the sparse retriever. `SpladeIndexer` in `src/retrieval/indexing.py` encodes title + text of every chunk with a sentence-transformers `SparseEncoder` on mps. Each passage becomes a weighted bag of BERT vocabulary terms, including terms that are not in the text, and the score is the dot product of query and passage vectors. The index is a scipy sparse matrix cached in `indexes/<dataset>_splade_<model>`. We ran two models, picked with `--splade-model`:
   - `opensearch-project/opensearch-neural-sparse-encoding-v2-distill` (the default), a DistilBERT model.
   - `naver/splade-cocondenser-ensembledistil`, a BERT-base SPLADE++ model. Its repo ships a sentence-transformers config, so `SparseEncoder` loads it directly with max pooling over log(1 + ReLU) of the MLM logits. We checked that the vectors match the model card formula computed by hand with `transformers` (max difference 0.0). The same encoder runs on queries and passages, so unlike an inference-free model the query side costs a full BERT pass.

   Both read at most 512 tokens and use the same uncased BERT vocabulary, so the truncation counts are the same: 410 of the 13,863 FinDER passages (3.0%), 46 of 180 on FinanceBench and 13 of 92 on FinQABench.
2. Reverse ticker expansion. The hand dictionary already turns `CPNG` into `Coupang`, but a query that says `Coupang` never got `CPNG`, even though FinDER titles carry the ticker. With `--reverse-tickers` the deterministic expander also appends the ticker when a company name from `ENTITY_ALIASES` appears in the query (`Who runs berkshire` gets `BRK.A BRK.B`, `Home Depot retail strategy` gets `HD`). It changes 38 of the 64 labelled queries. The automatic expander from section 6 already did both directions, because `AliasMatcher.terms` returns the ticker plus all names for any match; only the hand dictionary was one-way. The company filter was not changed.

Everything else is fixed: deterministic expansion on, `bge-base-en-v1.5`, top-100 per retriever, min-max CombSUM with the sparse weight at 0.20, and the Step 5 reranker setup (title in reranker input, beta 0.1, company filter, raw query to the reranker). No weights were tuned. Config A reproduced the documented numbers exactly (dense 0.3767 / 0.9344, BM25 R@100 0.6802, union 0.9708, CombSUM 0.3869, final 0.5738).

### Results on FinDER (64 labelled queries)

| Config | Sparse model | Dense nDCG@10 | Dense R@100 | Sparse nDCG@10 | Sparse R@100 | Union R@100 | CombSUM nDCG@10 | CombSUM R@100 | Final, hand filter | Final, auto filter | Final, no filter |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| A: dense + BM25 (current) | BM25 | 0.3767 | 0.9344 | 0.1614 | 0.6802 | 0.9708 | 0.3869 | 0.9474 | 0.5738 | 0.5783 | 0.5537 |
| B: A + reverse tickers | BM25 | 0.4387 | 0.9422 | 0.1884 | 0.7089 | 0.9760 | 0.4367 | 0.9474 | 0.5613 | not run | not run |
| C: dense + SPLADE | opensearch v2-distill | 0.3767 | 0.9344 | 0.3373 | 0.8516 | 0.9688 | 0.3903 | 0.9141 | 0.5520 | not run | not run |
| D: C + reverse tickers | opensearch v2-distill | 0.4387 | 0.9422 | 0.3689 | 0.9062 | 0.9688 | 0.4367 | 0.9219 | 0.5524 | not run | not run |
| C: dense + SPLADE | naver cocondenser | 0.3767 | 0.9344 | 0.3820 | 0.8750 | 0.9688 | 0.4020 | 0.9453 | 0.5674 | not run | not run |
| D: C + reverse tickers | naver cocondenser | 0.4387 | 0.9422 | 0.4165 | 0.8906 | 0.9688 | 0.4490 | 0.9453 | 0.5548 | not run | not run |
| E1: dense + BM25, no expansion | BM25 | 0.3414 | 0.8385 | 0.1554 | 0.5570 | 0.8815 | 0.3753 | 0.8333 | 0.5179 | 0.5179 | 0.4973 |
| E2: dense + SPLADE, no expansion | opensearch v2-distill | 0.3414 | 0.8385 | 0.3470 | 0.8047 | 0.8984 | 0.3655 | 0.8190 | 0.5089 | 0.5089 | 0.4946 |
| E3: dense + SPLADE, no expansion | naver cocondenser | 0.3414 | 0.8385 | 0.3848 | 0.7669 | 0.8776 | 0.3616 | 0.8359 | 0.5112 | 0.5112 | 0.5003 |

A to D use the hand dictionary; E1 to E3 use no expansion at all (`--expander identity`), and E1 is the earlier no-expansion run reused. The three final columns differ only in the company filter before reranking: the hand filter is `detect_target_tickers` over `ENTITY_ALIASES`, the auto filter is `--auto-tickers` (the LLM-built alias table from section 6), and the last column has no filter. The E rows in the no-filter column are the dataset-agnostic pipeline, with no dictionary and no FinDER-specific metadata.

The sparse columns are the retrievers on their own. Without reverse tickers, BM25 alone is 0.1614 / 0.6802, opensearch SPLADE alone is 0.3373 / 0.8516 and naver SPLADE alone is 0.3820 / 0.8750. The naver model on its own beats dense on nDCG@10 (0.3820 against 0.3767).

### Regression check on FinQABench and FinanceBench

| Dataset | Config | Dense nDCG@10 | Dense R@100 | Sparse nDCG@10 | Sparse R@100 | Union R@100 | CombSUM nDCG@10 | CombSUM R@100 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| FinQABench (30 q) | A: BM25 | 0.8964 | 1.0000 | 0.8011 | 1.0000 | 1.0000 | 0.9231 | 1.0000 |
| FinQABench (30 q) | C: opensearch | 0.8964 | 1.0000 | 0.9083 | 1.0000 | 1.0000 | 0.9210 | 1.0000 |
| FinQABench (30 q) | C: naver | 0.8964 | 1.0000 | 0.8964 | 1.0000 | 1.0000 | 0.9087 | 1.0000 |
| FinanceBench (45 q) | A: BM25 | 0.7946 | 1.0000 | 0.2771 | 0.9333 | 1.0000 | 0.7876 | 1.0000 |
| FinanceBench (45 q) | C: opensearch | 0.7946 | 1.0000 | 0.7499 | 1.0000 | 1.0000 | 0.8003 | 1.0000 |
| FinanceBench (45 q) | C: naver | 0.7946 | 1.0000 | 0.7619 | 1.0000 | 1.0000 | 0.7897 | 1.0000 |
| FinQABench (30 q) | E1: BM25, no expansion | 0.8964 | 1.0000 | 0.8011 | 1.0000 | 1.0000 | 0.9131 | 1.0000 |
| FinQABench (30 q) | E2: opensearch, no expansion | 0.8964 | 1.0000 | 0.9083 | 1.0000 | 1.0000 | 0.9210 | 1.0000 |
| FinQABench (30 q) | E3: naver, no expansion | 0.8964 | 1.0000 | 0.8964 | 1.0000 | 1.0000 | 0.9087 | 1.0000 |
| FinanceBench (45 q) | E1: BM25, no expansion | 0.7662 | 1.0000 | 0.2357 | 0.9111 | 1.0000 | 0.7763 | 1.0000 |
| FinanceBench (45 q) | E2: opensearch, no expansion | 0.7662 | 1.0000 | 0.7287 | 0.9889 | 1.0000 | 0.7987 | 1.0000 |
| FinanceBench (45 q) | E3: naver, no expansion | 0.7662 | 1.0000 | 0.7457 | 1.0000 | 1.0000 | 0.7887 | 1.0000 |

Both corpora have fewer than 200 chunks, so recall at 100 is close to trivial there. The dictionary does fire on them, on 1 of 30 FinQABench queries and 21 of 45 FinanceBench queries, mostly through jargon such as "revenue" and through company names like JPM. A matches the earlier Phase 5 runs because those used the dictionary too. CombSUM moves by -0.2 pp and +1.3 pp with opensearch, and by -1.4 pp and +0.2 pp with naver. The -1.4 pp on FinQABench is a small loss on 30 queries.

### What failed and why

Both SPLADE models are far better retrievers than BM25 on their own (nDCG@10 0.34 and 0.38 against 0.16 on FinDER, 0.75 and 0.76 against 0.28 on FinanceBench), but neither helps the full pipeline. They agree with dense too much: on average 57.5 (opensearch) and 55.5 (naver) of their top 100 are also in the dense top 100, against 37.3 for BM25. BM25 was useful because it found the chunks dense missed.

With the opensearch model this cost pool recall. Two chunks dense misses, for `CPNG free cash flow` and `Why did Linde's working capital increase`, sit at BM25 rank 33 and 17 but at SPLADE rank 71 and 56, so at weight 0.20 they fall out of the fused top 100. CombSUM R@100 drops from 0.9474 to 0.9141, and those two queries alone go from 0.63 and 0.43 to 0 in the final ranking. Overall C is worse than A on 9 queries and better on 3 after reranking.

The naver model fixes that: it ranks the same two chunks at 25 and 1, CombSUM R@100 is back to 0.9453, and stage-1 CombSUM nDCG@10 rises from 0.3869 to 0.4020. After reranking it still ends 0.6 pp below A (0.5674 against 0.5738), worse on 7 queries and better on 3. Most of the moves are small. The largest drop is `Why did labor cost increase 17% yoy Visa` (1.0 to 0.63). The better first stage mostly reorders chunks the reranker then reorders again, so little of it reaches the final top 10.

Reverse tickers gave the biggest first-stage gain we have seen from expansion: dense nDCG@10 rose from 0.3767 to 0.4387 and CombSUM from 0.3869 to 0.4367 (0.4490 with naver SPLADE). It did not survive the reranker. With BM25 the final score fell from 0.5738 to 0.5613 (worse on 7 queries, better on 3), and with naver SPLADE from 0.5674 to 0.5548. The company filter already does the work the ticker does, keeping only that company's chunks. Adding the ticker to the query raises the share of same-company chunks in the top 100 from 57.6 to 73.4 on average for queries that name a company, so after filtering the reranker sees more same-company distractors and fewer chunks that only matched the topic. `Amazon inventory management strategy` dropped from 0.50 to 0.

All of this is on 64 queries. One query moving from 0.63 to 0 is worth about 1 pp of the average, so the differences in the final column come down to a handful of queries. The 0.6 pp gap between naver C and A is within that noise.

### Can SPLADE replace the hand dictionary?

No. Without expansion, SPLADE alone is still a much better retriever than BM25 alone (R@100 0.80 and 0.77 against 0.56), but the fused first stage does not move: CombSUM R@100 is 0.82 and 0.84 against 0.83 for plain BM25 and 0.95 with the dictionary. After reranking, E2 and E3 end at 0.5089 and 0.5112, slightly below plain BM25 (0.5179) and 6 pp below A (0.5738). Most of what the dictionary bought came through the dense side: it lifts dense R@100 from 0.8385 to 0.9344, and swapping the sparse retriever cannot do that. On FinanceBench, SPLADE without expansion does beat both BM25 rows at stage 1 (0.7987 and 0.7887 against 0.7763 without and 0.7876 with the dictionary), a small gain on 45 queries.

The filter swap alone moves A from 0.5738 to 0.5783. The auto filter is the same as the hand filter on the no-expansion rows, but on A it fixes a bug in the hand detector: it maps `Nvidia` to `NVIDIA` and `P&G` to `P&G`, which match no corpus id, so the hand filter silently falls back to the whole pool on those 5 queries. The auto matcher maps them to NVDA and PG, and `Capex during the fiscal year ended in Jun 2023 ... P&G` goes from 0 to 0.29. Without any filter A drops to 0.5537, the Step 4 number. In the dataset-agnostic pipeline the best row is naver at 0.5003 against 0.4973 for BM25, a 0.3 pp gap that is one query's worth of noise.

The one-time cost on this machine (mps, 13,863 FinDER passages): building the opensearch index takes 211 s and the naver index 326 s. The indexes take 14.9 MB and 9.9 MB on disk (208 and 139 nonzero terms per passage on average), against 11 MB for BM25 and 243 MB for the dense store. Query latency over the 64 queries, including query encoding, brute-force scoring and sorting, is 14.2 ms p50 and 19.8 ms p95 for opensearch, and 15.4 ms and 17.8 ms for naver.

### What SPLADE adds to the query path

Measured on this Mac (mps, FinDER, 64 queries). SPLADE replaces BM25 in stage 1, so the extra cost is the difference between the two sparse rows.

| | BM25 | SPLADE opensearch | SPLADE naver |
|---|---:|---:|---:|
| Index on disk | 11 MB | 14.9 MB | 9.9 MB |
| Build time (13,863 passages) | seconds | 211 s | 326 s |
| Query latency p50 / p95 | 7.8 ms (p50) | 14.2 / 19.8 ms | 15.4 / 17.8 ms |
| Extra memory | none | one BERT model, peak RSS about 1.4 GB | same |

SPLADE adds about 7 ms per query and one more model in memory. The reranker (about 1.2 s for 100 pairs) and the LLM dominate the total, so latency is not the reason to reject SPLADE. The LLM times below are third-party estimates for GPT-6.1 Sol, not measured here: Artificial Analysis lists about 1.8 s to the first answer token and 74 tokens/s at low effort, and about 29 s and 48 tokens/s at high effort ([low](https://artificialanalysis.ai/models/gpt-6-1-sol-low/providers), [high](https://artificialanalysis.ai/ja/models/gpt-6-1-sol-high/providers)). Max effort is far slower (267 s to first token, [max](https://artificialanalysis.ai/models/gpt-6-1-sol/providers)). We assume a 300-token answer.

```mermaid
flowchart LR
    Q["Query"] --> E["Expansion<br/>under 1 ms"]
    E --> D["Dense bge-base<br/>encode query<br/>(not timed separately)"]
    E --> S["Sparse<br/>BM25 8 ms<br/>or SPLADE 15 ms"]
    D --> F["CombSUM<br/>top 100<br/>under 1 ms"]
    S --> F
    F --> R["Reranker<br/>bge-reranker-base<br/>100 pairs, about 1.2 s"]
    R --> L["LLM answer<br/>GPT-6.1 Sol low: about 6 s<br/>high: about 35 s"]
    L --> A["Final answer<br/>BM25 path about 7 s<br/>SPLADE path about 7 s<br/>(low effort)"]
```

Time to answer at low effort: about 1.2 s reranker + 1.8 s first token + 300 / 74 = 4 s generation, so about 7 s with either sparse retriever. At high effort it is about 29 + 6 + 1.2, so about 36 s. The sparse stage is under 1% of either total.

### Recommendation

Keep A for the current pipeline. Reject the opensearch model, because at weight 0.20 it loses pool recall and final nDCG@10 on FinDER. The naver model is inconclusive: it is the best first stage we have without reverse tickers (CombSUM 0.4020) and holds pool recall, but the final score is 0.6 pp lower, FinQABench drops 1.4 pp, and it needs a BERT pass on every query. That is no reason to switch. Reject reverse tickers while the company filter is on, since they raise stage 1 but lower the final score with either sparse retriever. The code stays behind flags (`--sparse splade`, `--splade-model`, `--reverse-tickers`; BM25 and no reverse tickers by default, opensearch stays the default SPLADE model). Reverse tickers are worth retesting in any setup that drops the company filter, and naver SPLADE could come back as a third retriever next to BM25 instead of replacing it. Neither was tested here.

Do not replace the hand dictionary with SPLADE. Without the dictionary, SPLADE loses to plain BM25 on FinDER after reranking and is far below A. For a dataset-agnostic pipeline (no dictionary, no filter), naver against BM25 is inconclusive at 0.5003 against 0.4973, so BM25 stays the cheaper choice there too. If the company filter is kept, the auto filter is the better one (0.5783 against 0.5738 on A) because it avoids the NVIDIA and P&G bug.

Reproduce:

```bash
uv run python -m src.run_finder_diagnostics --expander deterministic --bm25-include-title --combsum-alpha 0.20 [--reverse-tickers] [--sparse splade [--splade-model naver/splade-cocondenser-ensembledistil]] --out-dir results/finder_analysis/splade_exp_<A|B|C|D>_...
uv run python -m src.run_finder_rerank --runs-dir results/finder_analysis/splade_exp_<...> --pool combsum --combsum-alpha 0.20 --top-n 100 --include-title --fusion-weight 0.1 --company-filter --out-dir results/finder_analysis/rerank_splade_exp_<...>
# no expansion (E2, E3), any dataset
uv run python -m src.run_finder_diagnostics --expander identity --bm25-include-title --combsum-alpha 0.20 --sparse splade [--splade-model naver/splade-cocondenser-ensembledistil] [--dataset finqabench|financebench] --out-dir results/finder_analysis/splade_noexp_<E2_opensearch|E3_naver>
# final fused with hand filter / auto filter / no filter
uv run python -m src.run_finder_rerank --runs-dir results/finder_analysis/<run> --pool combsum --combsum-alpha 0.20 --top-n 100 --include-title --fusion-weight 0.1 [--company-filter [--auto-tickers]] --out-dir results/finder_analysis/<rerank_dir>
```

## 8. The baseline we carry forward: no hand-written lists

The best score in this document, 0.5738, needs a dictionary that one person wrote after reading these 64 queries. A new corpus would need a new dictionary, so we use it as the ceiling and build the baseline without it. This is the pipeline all later runs start from.

```mermaid
flowchart TD
    Q["Query"] --> K["LLM keywords<br/>gpt-6-luna, cached"]
    Q --> G["GLiNER2<br/>finds company names"]
    K --> D["Dense bge-base<br/>title is embedded"]
    K --> S["SPLADE naver<br/>learned sparse"]
    D --> F["CombSUM: 0.8 dense + 0.2 SPLADE<br/>top 100"]
    S --> F
    G --> W["Wikidata alias table<br/>name to ticker"]
    W --> C["Company filter<br/>keep that company's chunks<br/>no name found: pool unchanged"]
    F --> C
    C --> R["bge-reranker-base<br/>title + text vs raw query"]
    R --> B["Blend 0.9 rerank + 0.1 stage 1"]
    B --> T["Top 10"]
```

The reranker setup is the one from docs 05 and 06: top-100 pool, title in the input, the raw query, beta 0.1, no MaxP. Only stage 1 and the filter changed.

**How the filter works.** GLiNER is a small zero-shot entity tagger (about 200M parameters, Apache-2.0, about 36 ms per query on CPU). We give it the labels "company name" and "stock ticker symbol" and it returns the spans it finds, such as "Alphabet" or "AWS". A table then maps each name to a ticker. The table comes from Wikidata: for each ticker found in the corpus ids (20 for FinDER) one SPARQL call returns the company's names, alternate names, short names, subsidiaries and brands, and the result is cached in a JSON file (`build_wikidata_alias_table`). Wikidata gives AWS to AMZN, GCP and Google to GOOGL, and JP Morgan to JPM. If no name maps, the pool is left alone, and a second exact-match pass over the raw query runs first. Later runs read the cached file, so the API is only needed once per corpus. `src/extract_query_entities.py` produces the entity file and has to run in a separate Python 3.12 environment with older torch.

### Numbers

All rows are on the 64 labelled FinDER queries. Union is the share of relevant chunks inside the dense top 100 plus the sparse top 100.

| Pipeline | Dense R@100 | Sparse R@100 | Union R@100 | CombSUM R@100 | CombSUM nDCG@10 | Final nDCG@10 | Zero-hit queries |
|---|---:|---:|---:|---:|---:|---:|---:|
| Hand dictionary, BM25, hand filter (ceiling) | 0.9344 | 0.6802 | 0.9708 | 0.9474 | 0.3869 | 0.5738 | 11 |
| **LLM keywords, dense + SPLADE, GLiNER + Wikidata filter** | 0.8971 | 0.8516 | 0.9609 | 0.9219 | 0.4268 | **0.5611** | 14 |
| Same, no filter | 0.8971 | 0.8516 | 0.9609 | 0.9219 | 0.4268 | 0.5458 | 15 |
| No expansion, dense + SPLADE, GLiNER + Wikidata filter | 0.8385 | 0.7669 | 0.8776 | 0.8359 | 0.3616 | 0.5065 | 21 |
| No expansion, dense + BM25, auto-alias filter | 0.8385 | 0.5570 | 0.8815 | 0.8333 | 0.3753 | 0.5179 | 19 |

The baseline is 1.3 pp under the ceiling and 5.5 pp over the same pipeline without keywords. The GLiNER + Wikidata filter keeps the right company on 60 of 64 queries and maps none to a wrong company. The four misses are two `appl` typos, "berkshire" alone, and `Capex guidance Alphabet`, where GLiNER found nothing. With 64 queries one query moves the average by about 0.5 pp, so the gap to the ceiling is within noise. The `gpt-4o-mini` keyword cache gives 0.5495 with the same filter. SPLADE costs about 7 ms more per query than BM25, and the LLM call is the only large new cost (see the latency table in section 7).

### Why this design

Each choice comes from one of the experiments above.

- **Query expansion stays, from an LLM instead of a dictionary.** Expansion is where most of the score comes from: without it, final nDCG@10 is about 0.51. The dictionary lifted dense recall at 100 from 0.8385 to 0.9344, and no sparse swap reproduced that. Cached LLM keywords from `gpt-6-luna` get most of it back (0.5611), and HyDE in section 3 also repaired queries the no-expansion pipeline misses, such as `Capex guidance Alphabet`, `Who runs berkshire` and an `APPL` typo.
- **Automatic alias tables were not enough on their own (section 6).** Aliases and mined abbreviations reached 0.5033, because the aliases mostly repeat words already in the query and the abbreviation table found PCAOB and GDPR but not capex or mgmt. The LLM writes the missing jargon.
- **SPLADE takes BM25's slot (section 7).** On its own it retrieves far better than BM25 (recall at 100 of 0.77 against 0.56 without expansion), and the naver model kept pool recall where the opensearch model lost it. It overlaps dense more than BM25 does, so by itself it did not beat BM25 in the final score (0.5112 against 0.5179 with the same filter). Together with LLM keywords it works.
- **No reverse tickers.** They raised stage 1 (CombSUM 0.3869 to 0.4367) but lowered the final score once the company filter was on, since the filter already does that job.
- **The company filter stays, with a general detector.** It adds about 1.5 pp with keywords (0.5458 to 0.5611). The hand detector missed Nvidia and P&G because its strings match no corpus id. A fixed company list does not carry over, and a NER model plus a public knowledge base does. The regex filter built from the LLM alias table ties it (0.5611 both), so the detector choice matters less than having one.
- **MaxP stays off.** Only 2.6% of FinDER chunks exceed 512 tokens, and doc 06 measured -0.24 pp.

### What we did not do

The keyword cache holds only the 64 labelled queries, so a new query needs a live LLM call of a few seconds. Expanding only the queries where no company maps was not tested. The comparison with the ceiling uses the same 64 queries the dictionary was written from, which favours the dictionary. The next run swaps the reranker for `BAAI/bge-reranker-v2-m3` on Colab with everything else fixed.

Reproduce (stage 1 for the keyword run, then rerank):

```bash
uv run python -m src.run_finder_diagnostics --expander llm_keywords --expansion-cache results/finder_analysis/llm_expansion_gpt6luna/expanded_queries.json --bm25-include-title --combsum-alpha 0.20 --sparse splade --splade-model naver/splade-cocondenser-ensembledistil --out-dir results/finder_analysis/llmkw_splade_gpt6luna
uv run python -m src.run_finder_rerank --runs-dir results/finder_analysis/llmkw_splade_gpt6luna --pool combsum --combsum-alpha 0.20 --top-n 100 --include-title --fusion-weight 0.1 --company-filter --entities-json results/finder_analysis/gliner2_base_v1_entities.json --alias-table results/finder_analysis/auto_expansion/wikidata_alias_table.json --out-dir results/finder_analysis/rerank_llmkw_gpt6luna_gliner_wd
```

---

**Next Deep Dive:** [**05 — Phase 4: Score-Based Hybrid Fusion (CombSUM) & Context-Aware Cross-Encoder Reranking →**](./05_hybrid_fusion_and_reranking_pipeline.md)
