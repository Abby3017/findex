# 03 — Phase 2: Preprocessing, Text Normalization & Representation Ablations

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 02 — Baselines & Failure Diagnostics](./02_baseline_and_failure_diagnostics.md)

---

## 1. Why Run Negative & Neutral Ablations First?

In production ML and RAG systems, engineers often add complex preprocessing layers (whitespace normalizers, regex table strippers, stemmers/lemmatizers, instruction prefixes) on the assumption that *"cleaner text produces better embeddings."*

Following a strict scientific method, we isolated and tested **four text-normalization and query-representation hypotheses** on `FinDER` before modifying our retrieval architecture. Every run built fresh, isolated vector/keyword indexes and was validated against `src.evaluate.evaluate()`.

### Summary Comparison of Phase 2 Ablations on `FinDER`

| Experiment | Technique | Dense R@10 | Dense R@100 (Pool) | Dense nDCG@10 | BM25 R@100 | Union Pool Recall | RRF nDCG@10 | Failing Queries / Missing Docs | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_trim` | `.strip()` only | 0.4969 | **0.8385** | 0.3414 | **0.5234** | **0.8815** | 0.2694 | **12 / 25** | Baseline |
| `collapse_whitespace` | Regex `\s+` → `" "` | 0.4969 | **0.8385** | 0.3414 | **0.5234** | **0.8815** | 0.2694 | **12 / 25** | **No-Op (Rejected)** |
| `bge_prefix` | Asymmetric query instruction | **0.5203** | 0.8164 | 0.3451 | 0.5234 | 0.8594 | 0.2691 | 13 / 28 | **Hurts Pool (Rejected)** |
| `table_normalize` | Strip `##+` and `\|` runs | 0.5125 | **0.8385** | 0.3500 | **0.5234** | 0.8659 | 0.2690 | **12 / 25** | **Neutral Pool (Not Adopted)** |
| `lemmatize` | NLTK WordNet (ticker-safe) | 0.4969 | 0.8281 | **0.3661** | 0.5156 | 0.8672 | **0.2785** | 13 / 25 | **Hurts Pool (Rejected)** |

---

## 2. Experiment 2A: Whitespace Normalization (`collapse_whitespace`)

### Hypothesis
Financial 10-K chunks extracted from SEC filings frequently contain irregular line breaks, indentation runs, and multi-space gaps. Collapsing all `\s+` sequences into single spaces (`src/retrieval/cleaning.py: collapse_whitespace`) should normalize token boundaries for both BGE and BM25.

### Result: Bit-Identical No-Op (`Δ = 0.0000` across all metrics)
Every metric—and all 64 per-query top-100 candidate lists for both Dense and BM25—matched `baseline_trim` to six decimal places.

### Root-Cause Verification
Instead of guessing why, we audited the raw `FinDER` corpus directly:
- Only **77 of 13,867 chunks (0.56%)** had any character altered by `collapse_whitespace`.
- For **100% of those 77 chunks**, the sequence of whitespace-delimited tokens remained **identical** (`0.0%` token diff).
- Why? `FinDER`'s embedded tables use `#` and `|` delimiters (`|2023|2022|`, `####`) rather than multi-space padding.
- Neither `BM25Okapi` (which tokenizes via `re.findall(r"[a-z0-9]+", text.lower())`) nor BGE's WordPiece tokenizer is affected by collapsing whitespace runs when token boundaries do not change.

---

## 3. Experiment 2B: BGE Asymmetric Query Instruction Prefix (`bge_prefix`)

### Hypothesis
`BAAI/bge-base-en-v1.5` was pre-trained with an asymmetric retrieval instruction prepended to queries (never to documents):
```text
"Represent this sentence for searching relevant passages: "
```
Adding `query_instruction` support to `DenseIndexer.retrieve()` should align query embeddings with passage embeddings without re-indexing the corpus.

### Result: Top-10 Precision UpSlightly (+0.37 pp nDCG@10), Candidate Pool Recall Down (−2.21 pp)

| Metric | Baseline (No Prefix) | With BGE Prefix | Δ |
|---|---:|---:|---:|
| Dense `Recall@10` | 0.4969 | **0.5203** | **+2.34 pp** |
| Dense `nDCG@10` | 0.3414 | **0.3451** | **+0.37 pp** |
| Dense `Recall@100` (Pool) | **0.8385** | 0.8164 | **−2.21 pp** |
| Union Pool Recall | **0.8815** | 0.8594 | **−2.21 pp** |
| Failing Queries / Missing Docs | **12 / 25** | 13 / 28 | **+1 query / +3 docs missed** |

### Why It Behaved This Way & Engineering Decision
- BGE's instruction prefix is designed for **asymmetric** question-answering where the query is a natural-language sentence and the passage is prose.
- `FinDER` queries, however, are **short keyword/jargon fragments** (`"CPNG free cash flow"`, `"ADBE share repurchase"`, `"MSFT remaining performance obligation"`).
- Prepending a 9-word instruction sentence dominated the token budget of 3-word queries, pulling query vectors toward a generic "question" subspace. This sharpened scores for already-obvious top-10 matches (+2.34 pp `Recall@10`) but **evicted 3 borderline relevant documents from the top-100 pool** (−2.21 pp `Recall@100`).
- **Decision:** Because our multi-stage architecture relies on maximizing `Pool Recall@100` for the downstream reranker, shrinking the candidate ceiling is net harmful. We kept `query_instruction=""` as the default while retaining the configurable flag in `DenseIndexer`.

---

## 4. Experiment 2C: Markdown Table Artifact Normalization (`table_normalize`)

### Hypothesis
Many `FinDER` chunks contain inline markdown table separators (`####`, `|`, `---`). While BM25's regex tokenizer strips punctuation automatically, BGE's subword tokenizer encodes `####` and `|` as real tokens, consuming attention capacity and distorting passage embeddings. We implemented `TableNormalizeCleaner` to replace runs of 2+ `#` and `|` characters with spaces while preserving single `#` section headers and currency/numeric symbols.

### Result: +0.86 pp Dense nDCG@10, 0.00 pp Change on Pool Recall

| Metric | Baseline (`trim`) | `table_normalize` | Δ |
|---|---:|---:|---:|
| Dense `Recall@100` | 0.8385 | 0.8385 | 0.00 pp |
| Dense `Recall@10` | 0.4969 | **0.5125** | **+1.56 pp** |
| Dense `nDCG@10` | 0.3414 | **0.3500** | **+0.86 pp** |
| BM25 `Recall@100` | 0.5234 | 0.5234 | 0.00 pp (100% identical lists) |
| Union Pool Recall | **0.8815** | 0.8659 | −1.56 pp |
| Failing Queries / Missing Docs | 12 / 25 | 12 / 25 | 0 / 0 |

### Why It Behaved This Way & Engineering Decision
1. **Confirmed BM25 Invariance:** 64 of 64 BM25 top-100 lists had 100% overlap with baseline, confirming `re.findall(r"[a-z0-9]+")` never saw `#` or `|`.
2. **Dense Ranking Shifted Without Fixing Pool Misses:** 62 of 64 Dense top-100 lists shifted slightly (94.5% average overlap), lifting `nDCG@10` from `0.3414 → 0.3500` by removing subword clutter on table chunks. Yet the **exact same 12 queries failed with the exact same 25 missing document instances**.
3. **Decision:** Not adopted for Stage 1 because it slightly reduced Dense+BM25 union complementarity (`0.8815 → 0.8659`), though we later evaluated it as an optional Stage 2 reranker text preprocessor in Step 5.

---

## 5. Experiment 2D: Ticker-Safe WordNet Lemmatization (`lemmatize`)

### Hypothesis
Queries and documents often differ in morphological inflection (`"divestitures"` vs. `"divested"`, `"acquisitions"` vs. `"acquired"`, `"operating"` vs. `"operations"`). We implemented `LemmatizeCleaner` using NLTK WordNet (noun + verb lemmatization) with explicit protection rules preserving ALL-CAPS tickers (`MSFT`, `AAPL`, `JNJ`) and alphanumeric/numeric tokens.

### Result: Best Standalone First-Stage nDCG@10 (+2.47 pp), But Regresses Both Dense & BM25 Pool Recall

| Metric | Baseline (`trim`) | `lemmatize` | Δ |
|---|---:|---:|---:|
| Dense `nDCG@10` | 0.3414 | **0.3661** | **+2.47 pp** |
| RRF `nDCG@10` | 0.2694 | **0.2785** | **+0.91 pp** |
| Dense `Recall@100` | **0.8385** | 0.8281 | **−1.04 pp** |
| BM25 `Recall@100` | **0.5234** | 0.5156 | **−0.78 pp** |
| Union Pool Recall | **0.8815** | 0.8672 | **−1.43 pp** |
| Failing Queries / Missing Docs | **12 / 25** | 13 / 25 | **+1 failing query** |

### Why It Behaved This Way & Engineering Decision
- **Why Dense `nDCG@10` rose (+2.47 pp):** Collapsing inflections pulled conceptually matching passages higher inside the top 10.
- **Why Both Pool Recalls Dropped:** Pre-trained transformer embeddings (`BGE-base`) rely on natural grammar and casing; feeding lemmatized, lowercased text distorted subtle semantic distinctions (e.g., `"Apple"` the company vs. `"apple"`, or noun vs. verb sense in financial accounting terms like `"lease"` / `"leasing"`).
- **Decision:** Rejected for the multi-stage pipeline because lowering the candidate pool ceiling (`0.8385 → 0.8281` Dense, `0.8815 → 0.8672` Union) permanently caps the downstream reranker.

---

## 6. Synthesis of Phase 2 Learnings

Running these four controlled ablations proved a vital negative result:
> **The 16.1% pool recall gap on `FinDER` is NOT caused by whitespace, markdown punctuation, missing query instructions, or word inflections.**
>
> All four experiments left the core 25 missing document instances virtually untouched because the gap is **structural** (BM25 dropping `title` metadata) and **terminological** (`"JnJ Mgmt"` ↔ `"Johnson & Johnson executive officers"`, `"APPL"` ↔ `"AAPL"`, `"Capex"` ↔ `"capital expenditures"`).

This insight led directly to Phase 3.

---

**Next Deep Dive:** [**04 — Phase 3: Bridging the Vocabulary Gap — HyDE vs. LLM Expansion vs. Deterministic Domain Maps →**](./04_query_expansion_and_hyde.md)
