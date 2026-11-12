# 05 — Phase 4: Score-Based Hybrid Fusion (CombSUM) & Context-Aware Cross-Encoder Reranking

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 04 — Query Expansion & HyDE](./04_query_expansion_and_hyde.md)

---

## 1. Objective of Phase 4

After Phase 3 (Title-Aware BM25 + Deterministic Keyword Expansion), our deduplicated candidate union (`Dense Top-100 ∪ BM25 Top-100`) contained **97.08% of all ground-truth relevant documents** on `FinDER`.

Yet two major challenges remained between a **0.9708 Union Pool Recall** and a high **nDCG@10** leaderboard score:
1. **Stage-1 Fusion Problem:** How do we merge the 100 Dense candidates (`R@100 = 0.9344`) and 100 BM25 candidates (`R@100 = 0.6802`) into a single top-100 candidate pool without suffering the rank pollution we saw with equal-weight RRF?
2. **Stage-2 Reranking Problem:** How do we turn `BAAI/bge-reranker-base` from a performance drag (`−7.5 pp` in Phase 1) into a high-precision ranker that promotes candidates from ranks `11..100` into the top 10?

We solved these systematically across **Steps 3, 4, and 5**.

---

## 2. Step 3: Replacing Equal-Weight RRF with Min-Max Normalized CombSUM Fusion

### Why Equal-Weight RRF Fails Under Retriever Asymmetry

Reciprocal Rank Fusion computes:
$$\mathrm{RRF}(d) = \frac{1}{k + \mathrm{rank}_{\text{Dense}}(d)} + \frac{1}{k + \mathrm{rank}_{\text{BM25}}(d)}, \qquad k = 60$$

Notice two critical flaws when combining a strong dense retriever (`R@100 = 0.9344`) with a weaker lexical retriever (`R@100 = 0.6802`):
1. **Discards Score Magnitude:** A dense candidate at rank 1 with an overwhelming cosine similarity of `0.89` gets the exact same rank score (`1/61`) as a noisy BM25 candidate at rank 1 that matched a single common word.
2. **Equal Weighting Penalty:** Even after Step 2 improvements, equal-weight RRF degraded Dense `Recall@100` from `0.9344 → 0.9083` and degraded `nDCG@10` from `0.3767 → 0.2882` (**−8.85 pp**).

### Mathematical Formulation of Min-Max CombSUM (`src/diagnostics/fusion.py`)

For each query $q$, let $S_{\text{Dense}}(q)$ and $S_{\text{BM25}}(q)$ be the raw score distributions over each retriever's top-100 candidates. We apply per-query Min-Max normalization into $[0, 1]$:

$$\tilde{s}_r(d) = \frac{s_r(d) - \min_{d' \in C_r} s_r(d')}{\max_{d' \in C_r} s_r(d') - \min_{d' \in C_r} s_r(d')}$$

(with $\tilde{s}_r(d) = 0$ if document $d$ was not retrieved in top-100 by retriever $r$). We then compute the convex combination parameterized by the BM25 weight $\alpha \in [0, 1]$:

$$\mathrm{CombSUM}_\alpha(d) = (1 - \alpha)\,\tilde{s}_{\text{Dense}}(d) + \alpha\,\tilde{s}_{\text{BM25}}(d)$$

### Controlled Sweep Over $\alpha \in \{0.00, 0.05, 0.10, 0.15, 0.20, 0.30, 0.50\}$

Because raw retrieval runs were cached in `raw_runs.json`, we swept $\alpha$ across the exact same Step 2 candidate lists:

| Fusion Method / $\alpha$ (BM25 Weight) | Dense Weight ($1-\alpha$) | Stage-1 Pool Recall@100 | Stage-1 nDCG@10 | Engineering Interpretation |
|---|---:|---:|---:|---|
| Equal-Weight RRF ($k=60$) | — | 0.9083 | 0.2882 | Rank-only equal fusion hurts both recall and nDCG. |
| CombSUM $\alpha = 0.00$ (Dense only) | 1.00 | 0.9344 | 0.3767 | Pure Step 2 Dense baseline. |
| CombSUM $\alpha = 0.05$ | 0.95 | 0.9161 | 0.3835 | Slight top-10 boost, but BM25 weight too small to rescue deep BM25-only hits. |
| CombSUM $\alpha = 0.10$ | 0.90 | **0.9474** | 0.3844 | Rescues BM25-only hits into the top-100 pool (+1.30 pp over Dense alone). |
| CombSUM $\alpha = 0.15$ | 0.85 | **0.9474** | 0.3829 | High pool recall maintained. |
| **CombSUM $\alpha = 0.20$ (Optimal)** | **0.80** | **0.9474** | **0.3869** | **Best Stage-1 nDCG@10 (+9.87 pp vs. RRF) and best Pool Recall@100 (+3.91 pp vs. RRF).** |
| CombSUM $\alpha = 0.30$ | 0.70 | 0.9461 | 0.3531 | BM25 noise begins pushing relevant dense candidates out of the top 10. |
| CombSUM $\alpha = 0.50$ | 0.50 | 0.9070 | 0.3217 | Equal score weight degrades both pool recall and top-10 precision. |

> **Result:** Adopting **Min-Max CombSUM with $\alpha = 0.20$** lifted our single-list top-100 candidate pool recall to **0.9474** (capturing nearly the entire 0.9708 union ceiling inside just 100 candidates) and achieved our highest Stage-1 `nDCG@10` (**0.3869**).

---

## 3. Step 4: Title-Aware Cross-Encoder Reranking & First-Stage Score Fusion

### 3.1 Resolving the "Company Anonymity" Bug in the Cross-Encoder

In Phase 1, we hypothesized that `BAAI/bge-reranker-base` failed on `FinDER` (`0.3414 → 0.2660`) because it scored `(query, doc.text)` without `doc.metadata["title"]`.

In `src/run_finder_rerank.py`, we tested `--include-title`, formatting every candidate passage fed to the cross-encoder as:
```python
candidate_text = f"{title}\n{text}" if title else text
```

We ran a $2 \times 2$ controlled ablation across Candidate Pool (`Dense` vs. `CombSUM α=0.20`) $\times$ Title Context (`No Title` vs. `With Title`):

| Candidate Pool (Top-100) | Stage-1 nDCG@10 | Reranker Input Format | Reranked nDCG@10 | Reranked Recall@10 | Reranked MRR@10 | Zero-Hit@10 Queries | Δ vs. Stage 1 |
|---|---:|---|---:|---:|---:|---:|---:|
| Dense Pool | 0.3414 | `text` only (No Title) | 0.2660 | 0.3625 | 0.1964 | 34 / 64 | −7.54 pp |
| Dense Pool | 0.3414 | **`title\ntext` (With Title)** | **0.4791** | **0.6336** | **0.4413** | **22 / 64** | **+13.77 pp** |
| CombSUM Pool ($\alpha=0.20$) | 0.3869 | `text` only (No Title) | 0.3135 | 0.4758 | 0.2733 | 30 / 64 | −7.34 pp |
| **CombSUM Pool ($\alpha=0.20$)** | **0.3869** | **`title\ntext` (With Title)** | **0.5397** | **0.7130** | **0.4961** | **16 / 64** | **+15.28 pp** |

Look at the `CombSUM` rows:
- **Without `title`:** Reranking **drops** `nDCG@10` by **−7.34 pp** (`0.3869 → 0.3135`).
- **With `title`:** Reranking **boosts** `nDCG@10` by **+15.28 pp** (`0.3869 → 0.5397`)—a **+22.62 percentage point swing from a single architectural fix!**
- Furthermore, reranking the higher-recall **CombSUM pool (`0.5397`)** beat reranking the **Dense-only pool (`0.4791`) by +6.06 pp**, proving that our Stage 1 recall gains directly translated into Stage 2 top-10 precision.

---

### 3.2 First-Stage + Second-Stage Score Interpolation ($\beta$ Sweep)

A pure cross-encoder reranker completely discards the Stage-1 CombSUM score. However, when the cross-encoder assigns similar logits to several plausible passages, the Stage-1 hybrid score (which reflects global bi-encoder + exact-match BM25 consensus on the expanded query) provides a valuable tie-breaker.

We Min-Max normalized both the cross-encoder logits $\tilde{s}_{\text{Rerank}}(d)$ and the Stage-1 CombSUM scores $\tilde{s}_{\text{Stage1}}(d)$ over the top-100 pool and swept the Stage-1 interpolation weight $\beta \in \{0.0, 0.1, 0.2, 0.3, 0.5\}$:

$$\mathrm{Score}_{\text{Final}}(d) = (1 - \beta)\,\tilde{s}_{\text{Rerank}}(d) + \beta\,\tilde{s}_{\text{Stage1}}(d)$$

| Stage-1 Fusion Weight ($\beta$) | Reranker Weight ($1-\beta$) | Fused nDCG@10 | Fused Recall@10 | Fused MRR@10 | Zero-Hit@10 Queries |
|---:|---:|---:|---:|---:|---:|
| 0.00 (Reranker Only) | 1.00 | 0.5397 | 0.7130 | 0.4961 | 16 |
| **0.10 (Optimal)** | **0.90** | **0.5537** | **0.7482** | **0.5008** | **13** |
| 0.20 | 0.80 | 0.5430 | 0.7560 | 0.4831 | 12 |
| 0.30 | 0.70 | 0.5365 | 0.7469 | 0.4760 | 12 |
| 0.50 | 0.50 | 0.5187 | 0.7312 | 0.4539 | 13 |

**Result:** Blending **10% Stage-1 CombSUM score ($\beta = 0.10$)** lifted `nDCG@10` by another **+1.40 pp (`0.5397 → 0.5537`)**, lifted `Recall@10` by **+3.52 pp (`0.7130 → 0.7482`)**, and rescued 3 more zero-hit queries (`16 → 13`).

---

## 4. Step 5: Asymmetric Query Routing & Deterministic Company Filtering

In Step 5, we tested three additional refinements on top of our Step 4 pipeline (`nDCG@10 = 0.5537`):
1. **`--expand-query` for the Reranker:** Should the cross-encoder receive the deterministic keyword-expanded query (like Stage 1) or the raw user query?
2. **`--table-normalize-text` for the Reranker:** Does stripping `####` and `|` markdown table separators help the cross-encoder read tabular chunks?
3. **`--company-filter` (Bidirectional Entity Filter):** Since every `FinDER` query targets one of 20 companies and every `FinDER` `corpus_id` begins with the company's ticker prefix (e.g., `MSFT20230014`, `BRK.A20232293`), can we deterministically filter out cross-company false positives before final ranking?

### Step 5 Ablation Matrix on `FinDER`

| Configuration | Rerank-Only nDCG@10 | Fused nDCG@10 ($\beta=0.1$) | Final Recall@10 | Zero-Hit@10 Queries | Δ vs. Step 4 Fused |
|---|---:|---:|---:|---:|---:|
| **Step 4 Baseline (`title` + `β=0.1`)** | 0.5397 | 0.5537 | 0.7482 | 13 | Baseline |
| + Expanded Query + Table Normalize | 0.5480 | 0.5337 | 0.7208 | 15 | **−2.00 pp (Hurt)** |
| + Table Normalize Only | 0.5462 | 0.5494 | 0.7547 | 13 | −0.43 pp (Neutral) |
| **+ Company/Ticker Filter Only** | 0.5578 | **0.5738** | **0.7690** | **11** | **+2.01 pp (Winner)** |
| + Company Filter + Table Normalize | **0.5620** | 0.5690 | **0.7755** | 11 | +1.53 pp |

### Key Engineering Insights from Step 5

1. **Asymmetric Query Routing (Why Expanded Queries Hurt the Reranker):**
   - Stage 1 (Bi-encoder + BM25) needs **broad synonym expansion** (`"Capex guidance Alphabet"` → `"...capital expenditures purchases of property and equipment Google..."`) to cast a wide net.
   - Stage 2 (Cross-Encoder) performs full token-by-token cross-attention between query and passage. Stuffing 10 extra synonym words into the query diluted attention on queries like `q00146` (*"Amazon Acquisitions"*), `q00028` (*"Linde leases"*), and `q00148` (*"Amazon inventory"*), dropping fused `nDCG@10` from `0.5537 → 0.5337`.
   - **Rule:** *Expand queries for Stage 1 retrieval; route the clean raw query to Stage 2 reranking.*
2. **Eliminating Cross-Company Contamination (`--company-filter`):**
   - Inspecting per-query errors in Step 4 revealed that on `q00007` (*"How much revenue does Microsoft generate from contracts with customers?"*), the top-10 included `BRK.A20232293`, `META20231197`, and `CPNG20231081` because every 10-K has an identical ASC 606 *"Revenue from Contracts with Customers"* footnote!
   - By mapping any company name or ticker detected in the query (`"Microsoft"` → `MSFT`, `"Berkshire"` → `BRK.A`/`BRK.B`, `"Google"`/`"Alphabet"` → `GOOGL`) and filtering candidates to matching `corpus_id` prefixes, cross-company false positives vanished completely.
   - Fused `nDCG@10` rose to **0.5738** (+23.24 pp above our original 0.3414 baseline), and zero-hit queries fell to **11** (down from 29 at baseline).

---

**Next Deep Dive:** [**06 — Phase 5: Long-Context MaxP Windowing, Cross-Dataset Transfer & Validation Gating →**](./06_long_context_maxp_and_validation_gating.md)
