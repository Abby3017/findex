# 06 — Phase 5: Long-Context MaxP Windowing, Cross-Dataset Transfer & Validation Gating

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 05 — Hybrid Fusion & Reranking Pipeline](./05_hybrid_fusion_and_reranking_pipeline.md)

---

## 1. Objective of Phase 5

Having engineered a modular 5-step pipeline on `FinDER` that lifted `nDCG@10` from `0.3414` to `0.5738`, Phase 5 addressed two remaining architectural questions:
1. **Overcoming the 512-Token Cross-Encoder Limit (Step 6 — MaxP):** In Phase 1, we diagnosed that `BAAI/bge-reranker-base`'s hard 512-token limit truncated long passages in `FinQABench` and `FinanceBench`. Can we give the 512-token model an effective **2,048+ token context window** via sliding-window max-pooling (`MaxP`) without changing model weights?
2. **Cross-Dataset Generalization & Validation Gating (Step 7):** How does our complete pipeline transfer across all three Passage Retrieval benchmarks (`FinDER`, `FinQABench`, `FinanceBench`), and how much gain can be unlocked by a **Validation Gate** that decides when to trust the cross-encoder vs. the Stage-1 hybrid ranker?

---

## 2. Step 6: MaxP Sliding-Window Reranking (2,048-Token Effective Context)

### Technical Mechanism (`src/retrieval/rerank.py: CrossEncoderReranker`)

`BAAI/bge-reranker-base` uses RoBERTa positional embeddings with a hard maximum sequence length of 512 tokens. Passing `max_length > 512` raises a tensor dimension mismatch crash, while setting `max_length = 512` silently drops everything past token 512.

To score arbitrary-length documents with a 512-token cross-encoder, we implemented **MaxP (Maximum Passage Window Scoring)** (Dai & Callan, 2019):
1. Given a candidate document $d$ (with `title` prepended), split the passage into overlapping windows $\{w_1, w_2, \dots, w_m\}$ of **448 whitespace tokens** with a **stride of 224 tokens** (leaving 64 tokens of headroom for the query and special tokens under the 512 subword limit).
2. Score every `(query, w_j)` pair independently with the cross-encoder.
3. Assign the document score as the maximum score across all windows:
   $$s_{\text{MaxP}}(q, d) = \max_{1 \le j \le m} \mathrm{CrossEncoder}(q, w_j)$$

### Why Corpus Chunk-Length Distributions Dictate MaxP Performance

Before interpreting the metrics, compare the token-length distributions of the three datasets:

| Dataset | Corpus Chunks | Mean Chunk Length (tokens) | p95 Chunk Length (tokens) | Max Chunk Length (tokens) | % of Chunks > 512 Tokens |
|---|---:|---:|---:|---:|---:|
| **`finder`** | 13,867 | 134 | ~340 | ~1,100 | **2.6%** |
| **`financebench`** | 180 | 352 | ~800 | 1,167 | ~10% |
| **`finqabench`** | 92 | ~620 | **~1,891** | **>2,200** | **15.2%** |

### Cross-Dataset MaxP Ablation Results

| Dataset | Stage-1 CombSUM nDCG@10 | Rerank-Only (No MaxP, 512-tok) | Fused (No MaxP, $\beta=0.1$) | Rerank-Only (MaxP 448/224) | Fused (MaxP 448/224, $\beta=0.1$) | MaxP Effect on Fused nDCG@10 |
|---|---:|---:|---:|---:|---:|---|
| **`FinDER`** | 0.3869 | 0.5578 | **0.5738** | **0.5614** | 0.5714 | **Neutral (−0.24 pp)** |
| **`FinQABench`** | **0.9231** | 0.8280 | 0.8413 | 0.8137 | **0.8590** | **Helpful (+1.77 pp)** |
| **`FinanceBench`** | **0.7876** | 0.7115 | **0.7499** | 0.5834 | 0.6552 | **Harmful (−9.47 pp)** |

### Analysis of the Three Regimes

1. **`FinQABench` (Very Long Chunks → MaxP Helps `+1.77 pp`):** Because 15.2% of chunks exceed 512 tokens and p95 reaches ~1,891 tokens, standard 512-token truncation frequently chopped off the paragraph containing the answer. Sliding a 448-token window across the full passage allowed the cross-encoder to find and score the exact answer paragraph, lifting fused `nDCG@10` from `0.8413 → 0.8590`.
2. **`FinDER` (Short Chunks → MaxP Neutral `−0.24 pp`):** Because 97.4% of `FinDER` chunks already fit inside 512 tokens, windowing only affected 2.6% of chunks. Rerank-only nudged up slightly (`0.5578 → 0.5614`) while fused stayed essentially flat (`0.5738 → 0.5714`).
3. **`FinanceBench` (Moderate Chunks, Complex Questions → MaxP Hurts `−9.47 pp`):** Why did MaxP degrade `FinanceBench`? In `FinanceBench`, questions ask for holistic financial statement reasoning (*"Based on the information provided primarily in the statement of income, what is the FY2018 - FY2019 change in unadjusted operating income % margin for Walmart?"*). When a passage is sliced into 448-token sub-windows without the document header or surrounding context, an irrelevant sub-window containing generic terms (*"operating income margin"*) can produce a spuriously high max-pool logit, outscoring the true answer chunk.

> **Engineering Decision:** Keep `MaxP` (`--maxp-window 448 --maxp-stride 224`) as a configurable dataset-aware feature enabled only for long-chunk corpora (`FinQABench`), rather than applying it blindly across short/moderate corpora.

---

## 3. Step 7: Cross-Dataset Transfer & Validation Gating

### 3.1 Stage-1 Improvements Generalized Cleanly Across All Three Datasets

When we applied our Stage-1 pipeline (**Step 1 Title-Aware BM25 + Step 2 Deterministic Expansion + Step 3 CombSUM $\alpha=0.20$**) to `FinQABench` and `FinanceBench`, it improved first-stage retrieval on **every single dataset**:

| Dataset | Original Dense Baseline nDCG@10 | Step 2 (Det. Expansion) nDCG@10 | Step 3 (CombSUM $\alpha=0.20$) nDCG@10 | Stage-1 Recall@10 | Stage-1 Pool Recall@100 | Δ Stage-1 nDCG@10 |
|---|---:|---:|---:|---:|---:|---:|
| **`FinDER`** | 0.3414 | 0.3767 | **0.3869** | 0.5870 | 0.9474 (0.9708 union) | **+4.55 pp** |
| **`FinQABench`** | 0.8964 | 0.9105 | **0.9231** | **1.0000** | **1.0000** | **+2.67 pp** |
| **`FinanceBench`** | 0.7660 | 0.7735 | **0.7876** | **1.0000** | **1.0000** | **+2.16 pp** |

Notice that on both `FinQABench` and `FinanceBench`, **Stage-1 CombSUM achieved a perfect `1.0000 Recall@10`** (every single ground-truth relevant document for every query is already inside the top 10 at Stage 1!).

### 3.2 Why Validation Gating Is Essential

Look closely at the trade-off between **Stage-1 CombSUM** and **Stage-2 Fused Reranker (`bge-reranker-base`)** across datasets:
- On **`FinDER`** (13,867 chunks, terse jargon queries, Stage-1 `nDCG@10 = 0.3869`), the title-aware cross-encoder + company filter provides a massive **+18.69 pp lift** (`0.3869 → 0.5738`).
- On **`FinQABench`** (92 chunks, Stage-1 `nDCG@10 = 0.9231`) and **`FinanceBench`** (180 chunks, Stage-1 `nDCG@10 = 0.7876`), Stage 1 is already so strong (`Recall@10 = 1.0000`) that the lightweight 512-token `bge-reranker-base` hurts the dataset average (`0.9231 → 0.8590` on `FinQABench`; `0.7876 → 0.7499` on `FinanceBench`), even though it improves specific queries within those datasets!

A **Validation Gate** decides whether to output the Stage-2 Fused Reranker ranking or fall back to the Stage-1 CombSUM ranking. We evaluated two gating formulations:

#### Formulation A: Practical Dataset-Level Validation Gate (Zero Test-Label Leakage)
Used by the 2nd-place ICAIF competition team: evaluate Stage-1 vs. Stage-2 on the validation qrels for each dataset, and deploy the winning pipeline for that dataset:
- `FinDER`: Use Stage-2 Fused (Title Reranker + Company Filter + $\beta=0.1$) → **`0.5738 nDCG@10`**
- `FinQABench`: Use Stage-1 CombSUM ($\alpha=0.20$) → **`0.9231 nDCG@10`**
- `FinanceBench`: Use Stage-1 CombSUM ($\alpha=0.20$) → **`0.7876 nDCG@10`**

#### Formulation B: Per-Query Oracle Validation Gate (Upper-Bound Diagnostic)
To quantify how much headroom exists for a *query-level confidence router* (or a stronger cross-encoder that doesn't make truncation mistakes on `FinQABench`/`FinanceBench`), we computed the per-query maximum between Stage-1 CombSUM and Stage-2 Fused (`src/run_finder_rerank.py: gated`):

| Dataset | Original Dense Baseline | Stage-1 CombSUM ($\alpha=0.20$) | Stage-2 Fused Reranker | **Dataset-Level Gate (Realistic)** | **Per-Query Gate (Oracle Upper Bound)** | Total Gain (Oracle vs. Baseline) |
|---|---:|---:|---:|---:|---:|---:|
| **`FinDER`** | 0.3414 | 0.3869 | 0.5738 | **0.5738** | **0.6347** (`R@10 = 0.8237`) | **+29.33 pp (+85.9% rel.)** |
| **`FinQABench`** | 0.8964 | 0.9231 | 0.8590 | **0.9231** | **0.9587** (`R@10 = 1.0000`) | **+6.23 pp (+7.0% rel.)** |
| **`FinanceBench`** | 0.7660 | 0.7876 | 0.7499 | **0.7876** | **0.8933** (`R@10 = 1.0000`) | **+12.73 pp (+16.6% rel.)** |
| **Macro Average** | **0.6679** | **0.6992** | **0.7276** | **0.7615** | **0.8289** | **+16.10 pp (+24.1% rel.)** |

---

## 4. What the Validation Gate Proves About Our Architecture

1. **First-Stage Retrieval Is Solved:** Across all three datasets, candidate pool coverage is `97.1%–100.0%`, and gated `Recall@10` reaches **0.8237 on `FinDER`**, **1.0000 on `FinQABench`**, and **1.0000 on `FinanceBench`**.
2. **Why Per-Query Gating Adds +6.09 pp on `FinDER` and +10.57 pp on `FinanceBench`:** Even when the reranker wins on average (`FinDER`) or loses on average (`FinanceBench`), individual queries behave differently depending on whether the query has a clear entity match or requires reading a long passage.
3. **Practical Label-Free Approximations for Test Time:**
   - **Dataset-Level Gate** already lifts the 3-dataset macro average from `0.6679 → 0.7615` (+9.36 pp) with zero test-time complexity.
   - **Score-Margin Confidence Heuristic:** Only invoke the cross-encoder when Stage-1 CombSUM has low top-1 vs. top-2 score margin ($\tilde{s}_1 - \tilde{s}_2 < \tau$) or when an explicit company filter reduced the candidate pool.
   - **Long-Context Reranker Upgrade:** Swapping `BAAI/bge-reranker-base` (110M, 512 tokens) for `BAAI/bge-reranker-v2-m3` (568M, 8,192 tokens) or `bge-reranker-v2.5-gemma2-lightweight` was predicted to capture the oracle gate's upper bound without fallback logic. **Phase 6 tested this and it did not hold on passage datasets** — see [07](./07_long_context_embedders_and_rerankers.md) §5.

---

[← Back to Executive Overview (`result.md`)](./result.md) · [Next: 07 — Large Embedder & Reranker Benchmark →](./07_long_context_embedders_and_rerankers.md)
