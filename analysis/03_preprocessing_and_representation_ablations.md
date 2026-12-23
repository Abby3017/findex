# 03: Phase 2, Preprocessing, Text Normalization and Representation Ablations

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 02: Baselines & Failure Diagnostics](./02_baseline_and_failure_diagnostics.md)

---

Phase 2 tested whether cheap text cleaning or query changes could close `FinDER`'s 16.1% pool recall gap before we changed the retrieval architecture. None did. Each of the four ablations either changed nothing or traded a small top-10 gain for a lower Pool Recall@100, which caps what the downstream reranker can recover. All four were rejected for Stage 1, and the work moved to the real causes: BM25 ignoring the title, and the vocabulary gap between queries and filings.

Every run built fresh dense and keyword indexes on `FinDER`, with all other settings frozen, and was scored with `src.evaluate.evaluate()`.

## Summary

| Experiment | Technique | Dense R@10 | Dense R@100 (Pool) | Dense nDCG@10 | BM25 R@100 | Union Pool Recall | RRF nDCG@10 | Failing Queries / Missing Docs | Verdict |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `baseline_trim` | `.strip()` only | 0.4969 | **0.8385** | 0.3414 | **0.5234** | **0.8815** | 0.2694 | **12 / 25** | Baseline |
| `collapse_whitespace` | Regex `\s+` → `" "` | 0.4969 | **0.8385** | 0.3414 | **0.5234** | **0.8815** | 0.2694 | **12 / 25** | **No-Op (Rejected)** |
| `bge_prefix` | Asymmetric query instruction | **0.5203** | 0.8164 | 0.3451 | 0.5234 | 0.8594 | 0.2691 | 13 / 28 | **Hurts Pool (Rejected)** |
| `table_normalize` | Strip `##+` and `\|` runs | 0.5125 | **0.8385** | 0.3500 | **0.5234** | 0.8659 | 0.2690 | **12 / 25** | **Neutral Pool (Not Adopted)** |
| `lemmatize` | NLTK WordNet (ticker-safe) | 0.4969 | 0.8281 | **0.3661** | 0.5156 | 0.8672 | **0.2785** | 13 / 25 | **Hurts Pool (Rejected)** |

---

## 1. Experiment 2A: whitespace normalization (`collapse_whitespace`)

**Hypothesis.** 10-K chunks extracted from SEC filings have irregular line breaks, indentation and multi-space gaps. Collapsing every `\s+` run to one space (`src/retrieval/cleaning.py: collapse_whitespace`) should normalize token boundaries for BGE and BM25.

**Result.** No change at all (`Δ = 0.0000` on every metric). All 64 per-query top-100 lists for both dense and BM25 matched `baseline_trim` to six decimal places.

**Why.** An audit of the raw `FinDER` corpus explained it:

- Only 77 of 13,867 chunks (0.56%) had any character changed by `collapse_whitespace`.
- In all 77, the sequence of whitespace-delimited tokens stayed identical (`0.0%` token diff).
- `FinDER`'s tables use `#` and `|` delimiters (`|2023|2022|`, `####`), not space padding.
- Neither `BM25Okapi` (tokenizing with `re.findall(r"[a-z0-9]+", text.lower())`) nor BGE's WordPiece tokenizer is affected by collapsing whitespace when token boundaries do not move.

---

## 2. Experiment 2B: BGE query instruction prefix (`bge_prefix`)

**Hypothesis.** `BAAI/bge-base-en-v1.5` was trained with an instruction prepended to queries (never to documents):

```text
"Represent this sentence for searching relevant passages: "
```

Adding `query_instruction` support to `DenseIndexer.retrieve()` should align query and passage embeddings without re-indexing the corpus.

**Result.** Slightly better top 10 (+0.37 pp nDCG@10), smaller candidate pool (−2.21 pp).

| Metric | Baseline (No Prefix) | With BGE Prefix | Δ |
|---|---:|---:|---:|
| Dense `Recall@10` | 0.4969 | **0.5203** | **+2.34 pp** |
| Dense `nDCG@10` | 0.3414 | **0.3451** | **+0.37 pp** |
| Dense `Recall@100` (Pool) | **0.8385** | 0.8164 | **−2.21 pp** |
| Union Pool Recall | **0.8815** | 0.8594 | **−2.21 pp** |
| Failing Queries / Missing Docs | **12 / 25** | 13 / 28 | **+1 query / +3 docs missed** |

**Why.** The prefix is meant for natural-language questions against prose passages. `FinDER` queries are short keyword fragments (`"CPNG free cash flow"`, `"ADBE share repurchase"`, `"MSFT remaining performance obligation"`). A 7-word instruction outweighs a query of three or four words and pulls its vector toward a generic "question" region. That sharpened already-obvious top-10 matches (+2.34 pp `Recall@10`) but pushed 3 borderline relevant documents out of the top 100 (−2.21 pp `Recall@100`).

**Decision.** The pipeline depends on Pool Recall@100 for the reranker, so a smaller candidate ceiling is a net loss. `query_instruction=""` stays the default, and the flag remains configurable in `DenseIndexer`.

---

## 3. Experiment 2C: markdown table cleanup (`table_normalize`)

**Hypothesis.** Many `FinDER` chunks contain markdown table separators (`####`, `|`, `---`). BM25's regex tokenizer already drops punctuation, but BGE's subword tokenizer encodes `####` and `|` as real tokens, which may distort passage embeddings. `TableNormalizeCleaner` replaces runs of 2+ `#` or `|` characters with spaces and keeps single `#` headers and currency and numeric symbols.

**Result.** +0.86 pp dense nDCG@10, no change in dense pool recall.

| Metric | Baseline (`trim`) | `table_normalize` | Δ |
|---|---:|---:|---:|
| Dense `Recall@100` | 0.8385 | 0.8385 | 0.00 pp |
| Dense `Recall@10` | 0.4969 | **0.5125** | **+1.56 pp** |
| Dense `nDCG@10` | 0.3414 | **0.3500** | **+0.86 pp** |
| BM25 `Recall@100` | 0.5234 | 0.5234 | 0.00 pp (100% identical lists) |
| Union Pool Recall | **0.8815** | 0.8659 | −1.56 pp |
| Failing Queries / Missing Docs | 12 / 25 | 12 / 25 | 0 / 0 |

**Why.** All 64 BM25 top-100 lists matched the baseline exactly, confirming that `re.findall(r"[a-z0-9]+")` never saw `#` or `|`. On the dense side, 62 of 64 top-100 lists shifted slightly (94.5% average overlap). Removing subword clutter from table chunks lifted `nDCG@10` from `0.3414` to `0.3500`, but the same 12 queries still failed with the same 25 missing documents.

**Decision.** Not adopted for Stage 1, because union recall fell (`0.8815 → 0.8659`). It was later evaluated as an optional reranker text preprocessor in Step 5.

---

## 4. Experiment 2D: ticker-safe WordNet lemmatization (`lemmatize`)

**Hypothesis.** Queries and documents often differ only in inflection (`"divestitures"` vs. `"divested"`, `"acquisitions"` vs. `"acquired"`, `"operating"` vs. `"operations"`). `LemmatizeCleaner` uses NLTK WordNet (noun and verb lemmatization) and leaves ALL-CAPS tickers (`MSFT`, `AAPL`, `JNJ`) and alphanumeric or numeric tokens untouched.

**Result.** Best standalone first-stage nDCG@10 (+2.47 pp), but lower dense and BM25 pool recall.

| Metric | Baseline (`trim`) | `lemmatize` | Δ |
|---|---:|---:|---:|
| Dense `nDCG@10` | 0.3414 | **0.3661** | **+2.47 pp** |
| RRF `nDCG@10` | 0.2694 | **0.2785** | **+0.91 pp** |
| Dense `Recall@100` | **0.8385** | 0.8281 | **−1.04 pp** |
| BM25 `Recall@100` | **0.5234** | 0.5156 | **−0.78 pp** |
| Union Pool Recall | **0.8815** | 0.8672 | **−1.43 pp** |
| Failing Queries / Missing Docs | **12 / 25** | 13 / 25 | **+1 failing query** |

**Why.** Merging inflections moved conceptually matching passages higher inside the top 10. Pool recall dropped because BGE was trained on natural grammar and casing, and lemmatized, lowercased text blurs distinctions it relies on (`"Apple"` the company vs. `"apple"`, or noun vs. verb senses of accounting terms like `"lease"` / `"leasing"`).

**Decision.** Rejected. Lowering the candidate ceiling (`0.8385 → 0.8281` dense, `0.8815 → 0.8672` union) caps the reranker for good.

---

## 5. What Phase 2 showed

> The 16.1% pool recall gap on `FinDER` is not caused by whitespace, markdown punctuation, a missing query instruction or word inflection.

The 25 missing document instances stayed almost untouched across all four experiments. The gap is structural (BM25 drops the `title` metadata) and terminological (`"JnJ Mgmt"` vs. `"Johnson & Johnson executive officers"`, `"APPL"` vs. `"AAPL"`, `"Capex"` vs. `"capital expenditures"`). Phase 3 targets both.

---

**Next:** [04: Phase 3, Bridging the Vocabulary Gap with HyDE, LLM Expansion and Deterministic Domain Maps →](./04_query_expansion_and_hyde.md)
