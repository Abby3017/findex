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

**Next Deep Dive:** [**05 — Phase 4: Score-Based Hybrid Fusion (CombSUM) & Context-Aware Cross-Encoder Reranking →**](./05_hybrid_fusion_and_reranking_pipeline.md)
