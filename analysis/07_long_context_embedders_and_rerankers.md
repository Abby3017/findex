# 07 — Phase 6: Large Embedder & Reranker Benchmark (BGE-M3 @ 2048, Reranker-v2-M3) Across All 7 Datasets

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 06 — Long-Context MaxP & Validation Gating](./06_long_context_maxp_and_validation_gating.md)

---

## 1. Objective

Phases 1–5 used 110M-parameter, 512-token models (`bge-base-en-v1.5`, `bge-reranker-base`) and were validated mainly on the three passage datasets. Two questions were still open:

1. **Do bigger, long-context models fix the table-heavy datasets** (`TAT-QA`, `FinQA`, `ConvFinQA`, `MultiHiertt`)? Their relevant chunks are mostly longer than 512 tokens (86–89% on FinQA/ConvFinQA), so a 512-token model never sees most of the table.
2. **Is any gain from the *model* or from the *context window*?** Swapping model and window in one step cannot answer this, so the experiment varies them separately.

Phase 5 predicted that `bge-reranker-v2-m3` would "capture the oracle gate's upper bound" on passage datasets. This phase tests that prediction and **it does not hold** (§5).

## 2. Experimental Design (one variable per step)

| ID | Model | Window | Isolates |
|---|---|---:|---|
| D0 | `bge-base-en-v1.5` (110M) | 512 | baseline |
| D1 | `bge-m3` (568M) | 512 | **model effect** (D0→D1) |
| D2 | `bge-m3` | 2048 | **context effect** (D1→D2) |
| R0 | none | — | first stage only |
| R1 | `bge-reranker-base` | 512 | current reranker |
| R2 | R1 + MaxP 448/224 | 512 | long-document workaround |
| R3 | `bge-reranker-v2-m3` | 512 | **model effect** (R1→R3) |
| R4 | `bge-reranker-v2-m3` | 2048 | **context effect** (R3→R4) |

- **Scope:** all 7 datasets; dense configs run on all 1,399 labelled queries. Rerank configs run on the best dense config per dataset (D2; D1 for MultiHiertt), **top-30 candidates**, and at most **200 sampled labelled queries** per dataset (seed 0).
- **Fair comparison:** each reranker is compared to `R0` *on the same sampled queries* (`R0@sample`), never to the full-set `R0`. Intervals are 95% paired bootstrap CIs.
- **Hardware:** one Colab Tesla T4, fp16, embed batch 16, rerank batch 4 (chosen by a calibration sweep). Raw outputs and code revision are in [`artifacts/long_context/`](./artifacts/long_context/) (`env.json` records git SHA `67fe070`, library versions and dataset fingerprints). The runner lives on branch `worktree-long-context-colab`.
- **Deliberately plain rerankers:** R1–R4 score `text` only. No title prefix, no company filter, no first-stage score interpolation (Phase 4 showed these matter on passage data). This isolates the model/context variables, but it matters for §5.

## 3. Result 1 — Dense Retrieval: Model Effect Dominates, Context Helps Where Chunks Are Long

![Dense ablation](./figures/long_context/fig1_dense_ablation.png)

| Dataset | D0 | D1 | D2 | D0→D1 (model) | D1→D2 (context) | D0→D2 pool miss (R@100 loss) |
|---|---:|---:|---:|---|---|---|
| finqabench | 0.896 | 0.954 | 0.959 | +5.8 pp (n.s.) | +0.4 pp (n.s.) | 0 → 0 |
| financebench | 0.774 | 0.822 | 0.827 | +4.8 pp (n.s.) | +0.5 pp (n.s.) | 0 → 0 |
| finder | 0.341 | 0.432 | 0.433 | **+9.0 pp** | +0.2 pp (n.s.) | 12.5% → 9.4% |
| tatqa | 0.273 | 0.302 | 0.307 | **+2.9 pp** | +0.6 pp (n.s.) | 24.3% → 22.1% |
| finqa | 0.231 | 0.298 | 0.332 | **+6.7 pp** | **+3.4 pp** | 40.7% → 21.2% |
| convfinqa | 0.239 | 0.306 | 0.341 | **+6.7 pp** | +3.5 pp (n.s.) | 38.1% → 18.3% |
| multiheirtt | 0.067 | 0.089 | 0.079 | **+2.2 pp** | **−0.9 pp** | 53.1% → 46.9% |
| **Macro (7 datasets)** | **0.403** | **0.458** | **0.468** | **+5.5 pp** | **+1.1 pp** | |

*n.s. = paired bootstrap CI includes 0 (see `artifacts/long_context/report.md` §5).*

**Findings**

1. **~83% of the macro gain is the model, not the window.** D0→D1 (+5.5 pp) dwarfs D1→D2 (+1.1 pp). Teams that jump straight to a long window would over-credit context.
2. **Context helps exactly where the hypothesis says it should.** On FinQA and ConvFinQA (89% / 86% of relevant chunks > 512 tokens) D2 cuts pool misses roughly in half versus D0 (40.7% → 21.2%, 38.1% → 18.3%) and the gain concentrates in the 1,025–2,048-token bucket (fig 2). On TAT-QA (64% of relevant chunks ≤ 512) and the passage datasets, D1 ≈ D2, i.e. the window is irrelevant.
3. **MultiHiertt got *worse* from 512 → 2048** (−0.9 pp, CI excludes 0). Its relevant chunks are the longest (48 of 292 queries have a relevant chunk > 2,048 tokens) and each query has ~4.5 relevant chunks. *Hypothesis, not verified:* a single mean-pooled vector over a long multi-table chunk blurs the row/column a question targets. The honest conclusion is that D1 is the right choice for this dataset, and that its real problem is first-stage coverage (pool recall@100 only 0.16).

![Length-stratified nDCG](./figures/long_context/fig2_length_stratified.png)


Why does this happening ?
When M3 can capture upto 2048, why this is going down for even 1048.

*Caveat on fig 2: the `>2048` bucket has n = 1 on FinQA/ConvFinQA — ignore those points.*

![Failure budget](./figures/long_context/fig5_failure_budget.png)

## 4. Result 2 — Reranking Is Table-Heavy-Positive, Passage-Negative

![Reranker vs first stage](./figures/long_context/fig3_reranker_vs_first_stage.png)

Δ nDCG@10 versus the same-query first stage (best of R1–R4 in bold):

| Dataset | n | First stage | R1 | R2 (MaxP) | R3 | R4 | Oracle gate (R0 vs best R) |
|---|---:|---:|---:|---:|---:|---:|---:|
| tatqa | 200 | 0.334 | +13.0 pp | +13.7 pp | +12.8 pp | **+14.7 pp** | 0.495 |
| finqa | 200 | 0.300 | +6.5 pp | +14.5 pp | +6.2 pp | **+16.3 pp** | 0.481 |
| convfinqa | 126 | 0.341 | +8.7 pp | +20.1 pp | +10.2 pp | **+20.8 pp** | 0.558 |
| multiheirtt | 200 | 0.083 | +2.4 pp | +2.5 pp | +3.6 pp | **+3.8 pp** | 0.126 |
| finqabench | 30 | 0.959 | −12.7 pp | −11.0 pp | −8.2 pp | −8.2 pp | 0.971 |
| financebench | 45 | 0.827 | −23.2 pp | −28.7 pp | −8.4 pp | −9.8 pp | 0.885 |
| finder | 64 | 0.433 | −10.9 pp | −9.9 pp | −3.8 pp | −4.1 pp | 0.522 |

All table-dataset gains are significant. On passage datasets every reranker is at or below the first stage (finder R3/R4 CIs straddle 0).

### 4.1 Separating model from context in the reranker

| Effect | tatqa | finqa | convfinqa | multiheirtt | finqabench | financebench | finder |
|---|---:|---:|---:|---:|---:|---:|---:|
| Model: R1→R3 | −0.2 | −0.3 | +1.5 | +1.3 | +4.5 | **+14.8** | **+7.1** |
| Context: R3→R4 | +1.9 | **+10.1** | **+10.6** | +0.1 | 0.0 | −1.4 | −0.3 |
| MaxP: R1→R2 | +0.7 | +8.0 | +11.4 | +0.1 | +1.7 | −5.5 | +1.0 |

*(pp of nDCG@10)* The two regimes are cleanly separated:

- **Table datasets are a context problem.** A bigger reranker at 512 tokens (R3) gains nothing over the small one (R1); only widening to 2048 (R4) gives +10 pp on FinQA/ConvFinQA — the datasets where tables are cut off.
- **Passage datasets are a model-quality problem.** Context is irrelevant (R3≈R4) but the stronger model is +7 to +15 pp better than R1 — it still does not recover the first stage.
- **MaxP (R2) reproduces the Phase 5 pattern:** it recovers most of the long-context gain with the cheap model on FinQA/ConvFinQA (98–99% of R4's nDCG on ConvFinQA/TAT-QA, 96% on FinQA) and *hurts* FinanceBench (−5.5 pp), where isolated windows beat the holistic passage.

### 4.2 Where the reranker helps by chunk length (R4 vs first stage)

| Longest relevant chunk | tatqa | finqa | convfinqa | multiheirtt |
|---|---:|---:|---:|---:|
| ≤ 512 | +11.6 | **−8.8** (n=17) | +13.8 | +1.7 |
| 513–1,024 | +22.0 | +17.8 | +19.1 | +2.2 |
| 1,025–2,048 | +22.0 (n=8) | +19.7 | +26.0 | +4.3 |

Gains grow with chunk length, as expected if truncation is the failure being repaired.

## 5. Result 3 — The Phase 5 Prediction Failed (and Why That Is Useful)

Phase 5 expected `bge-reranker-v2-m3` to remove the need for the validation gate. On the passage datasets it still loses to dense `bge-m3@2048` alone (financebench R4 0.729 vs 0.827, finqabench 0.877 vs 0.959). Likely causes, all consistent with Phase 4's "context starvation" finding but **not isolated here**: no title in the reranker input, no first-stage score interpolation, no company filter, and a first stage that is already strong (pool recall@100 = 1.0 on two datasets).

Two engineering conclusions that *are* supported:

1. **A stronger first stage beat the earlier hybrid pipeline's first stage without any query expansion or BM25.** `bge-m3@2048` dense-only reaches 0.4333 on FinDER versus 0.3869 for the Phase 4 CombSUM stage-1 (different pipelines, not a controlled ablation) and 0.8273 on FinanceBench versus 0.7876. Combining `bge-m3` with the Phase 3–4 expansion/CombSUM stack is the natural next experiment.
2. **The gate is still needed, but its oracle is lower-risk than before.** Per-query oracle gating (R0 vs best R) adds +1 to +9 pp on passage datasets and **+4 to +22 pp on table datasets** (e.g. ConvFinQA 0.341 → 0.558), but the table-dataset oracle is almost equal to plain R4 (0.549), so on tables you can simply always rerank.

## 6. Result 4 — The Ceiling Is Candidate Depth, Not the Reranker

![Pool ceiling](./figures/long_context/fig6_pool_ceiling.png)

Reranking was limited to the **top 30** candidates to fit a T4 budget. On ConvFinQA, R4's Recall@10 (0.6746) equals the pool recall@30 (0.6746): *every relevant chunk the pool contained was already lifted into the top 10*. The remaining misses are depth (pool recall rises 0.675 → 0.818 at depth 100), not ranking. The same cap applies on FinQA (0.619 @30 vs 0.788 @100) and TAT-QA (0.637 vs 0.779). On MultiHiertt even depth 100 reaches only 0.16, so no reranker can help there; the first stage is the bottleneck.

## 7. Result 5 — Cost

![Quality vs latency](./figures/long_context/fig4_quality_vs_latency.png)

| Quantity (T4, fp16) | D0 | D1 | D2 |
|---|---:|---:|---:|
| Index build, FinQA (2,789 docs) | 24 s | 62 s | 164 s |
| Index build, MultiHiertt (10,475 docs) | 81 s | 211 s | 570 s |
| Index size, FinQA | 4.3 MB | 5.7 MB | 5.7 MB |
| Query p50, FinQA | 135 ms | 173 ms | 174 ms |

| Reranker (30 candidates/query, table datasets, mean) | p50 latency | Δ nDCG@10 | Peak GPU |
|---|---:|---:|---:|
| R1 base@512 | ~200 ms | +7.6 pp | 5.9 GB |
| R3 v2-m3@512 | ~580 ms | +8.2 pp | 6.0 GB |
| R2 base + MaxP | ~720 ms | +12.7 pp | 5.9 GB |
| R4 v2-m3@2048 | ~1,380 ms | **+13.9 pp** | 6.1 GB |

- D2 costs ~7× D0 to index on table datasets but adds only ~1.3× query latency and storage; indexing is a one-off.
- R3 is the worst trade-off on tables (3× R1 latency, +0.6 pp). **R2 (MaxP) delivers 91% of R4's gain at about half the latency** and is the pragmatic option under a tight budget; R4 is the quality option.
- Calibration projects R4 over a full 26k-pair job at ~23 min and over 140k pairs at ~124 min on a T4 (`calibration.json`); depth 100 for all test queries is therefore feasible but not cheap.

## 8. Decisions and Recommended Config per Dataset Family

| Family | First stage | Reranker | Evidence |
|---|---|---|---|
| FinQA, ConvFinQA | D2 | **R4** (or R2 if latency-bound) | +16–21 pp, context-driven |
| TAT-QA | D2 | R4 (R1 is within 1.7 pp) | +14.7 pp; model/context both minor |
| MultiHiertt | **D1** (not D2) | R4, small gain | D2 significantly worse; pool recall is the limit |
| FinDER, FinanceBench, FinQABench | D2 | **none** (or Phase 4 title-aware, gated) | every plain reranker loses |

## 9. Limitations and Threats to Validity

- **Small passage samples** (n = 30/45/64): CIs are wide; finqabench/financebench conclusions about R3 vs R4 are weak. Direction is consistent across all four rerankers, which is the stronger evidence.
- **Rerank on a 200-query random sample** (seed 0) for four datasets; results are paired against R0 on the same queries, but absolute numbers differ from the full-set R0 (e.g. FinQA sample R0 0.300 vs full 0.332).
- **Local qrels cover ~30% of labels**: nDCG is a noisy proxy, not the leaderboard score.
- **Reranker depth fixed at 30** and a single run per config (no seeds to vary; scoring is deterministic, query sampling is not).
- **Unexplained drift:** FinanceBench D0 is 0.7744 here versus 0.7660 in Phase 5 for the same nominal config. Not yet traced (candidate causes: chunk de-duplication or index build differences).
- Phase 3–5 components (expansion, BM25, CombSUM, title prefix, company filter) were **not** applied to the table datasets or to D2; their interaction with `bge-m3` is untested.

## 10. Next Steps (ordered)

1. **Rerank depth sweep (30 → 50 → 100) on FinQA/ConvFinQA/TAT-QA** — the measured ceiling gap is 14 pp on ConvFinQA. Effort S/M.
2. **Hybrid on top of D2:** BM25 + CombSUM with `bge-m3`, with table-header serialization for the table datasets. Effort M.
3. **Title-aware R3/R4 + score interpolation on passage datasets** to test whether the §5 loss is context starvation. Effort S.
4. **Dataset-level gate in code** selecting the §8 config (replaces the manual table). Effort S.
5. **MultiHiertt:** multi-vector or row-level chunking to address the first-stage ceiling. Effort L.

---

*Reproduce the figures and the paired table:* `uv run python -m src.plot_long_context_analysis` (reads [`artifacts/long_context/`](./artifacts/long_context/), writes [`figures/long_context/`](./figures/long_context/), including `rerank_vs_first_stage.csv`).

[← Back to Executive Overview (`result.md`)](./result.md)
