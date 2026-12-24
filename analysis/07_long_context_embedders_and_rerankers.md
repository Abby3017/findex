# 07 — Phase 6: Large Embedder & Reranker Benchmark (BGE-M3 @ 2048, Reranker-v2-M3) Across All 7 Datasets

[← Back to Executive Overview (`result.md`)](./result.md) · [← Previous: 06 — Long-Context MaxP & Validation Gating](./06_long_context_maxp_and_validation_gating.md)

---

## 1. Objective

Phases 1–5 used 110M-parameter, 512-token models (`bge-base-en-v1.5`, `bge-reranker-base`) and were validated mainly on the three passage datasets. Two questions were still open:

1. **Do bigger, long-context models fix the table-heavy datasets** (`TAT-QA`, `FinQA`, `ConvFinQA`, `MultiHiertt`)? Their relevant chunks are mostly longer than 512 tokens (86–89% on FinQA/ConvFinQA), so a 512-token model never sees most of the table.
2. **Is any gain from the *model* or from the *context window*?** Swapping model and window in one step cannot answer this, so the experiment varies them separately.

Phase 5 predicted that `bge-reranker-v2-m3` would "capture the oracle gate's upper bound" on passage datasets. This phase tests that prediction and **it does not hold** for a plain reranker (§5). With titles, a company filter and a deeper pool, the same model does help on FinDER (§11). One fixed setup on all seven datasets later raised the average to 0.619 (§12); its numbers are added to the tables below as "One setup".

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
- **Hardware:** one Colab Tesla T4, fp16, embed batch 16, rerank batch 4 (chosen by a calibration sweep). Raw outputs and code revision are in [`artifacts/long_context/`](./artifacts/long_context/) (`env.json` records git SHA `67fe070`, library versions and dataset fingerprints). The runner is `src/run_long_context_benchmark.py`.
- **Deliberately plain rerankers:** R1–R4 score `text` only. No title prefix, no company filter, no first-stage score interpolation (Phase 4 showed these matter on passage data). This isolates the model/context variables, but it matters for §5.

## 3. Result 1 — Dense Retrieval: Model Effect Dominates, Context Helps Where Chunks Are Long

![Dense ablation](./figures/long_context/fig1_dense_ablation.png)

| Dataset | D0 | D1 | D2 | D0→D1 (model) | D1→D2 (context) | D0→D2 pool miss (R@100 loss) | One setup, no rerank (§12) |
|---|---:|---:|---:|---|---|---|---:|
| finqabench | 0.896 | 0.954 | 0.959 | +5.8 pp (n.s.) | +0.4 pp (n.s.) | 0 → 0 | 0.950 |
| financebench | 0.774 | 0.822 | 0.827 | +4.8 pp (n.s.) | +0.5 pp (n.s.) | 0 → 0 | 0.869 |
| finder | 0.341 | 0.432 | 0.433 | **+9.0 pp** | +0.2 pp (n.s.) | 12.5% → 9.4% | 0.441 |
| tatqa | 0.273 | 0.302 | 0.307 | **+2.9 pp** | +0.6 pp (n.s.) | 24.3% → 22.1% | 0.316 |
| finqa | 0.231 | 0.298 | 0.332 | **+6.7 pp** | **+3.4 pp** | 40.7% → 21.2% | **0.383** |
| convfinqa | 0.239 | 0.306 | 0.341 | **+6.7 pp** | +3.5 pp (n.s.) | 38.1% → 18.3% | **0.391** |
| multiheirtt | 0.067 | 0.089 | 0.079 | **+2.2 pp** | **−0.9 pp** | 53.1% → 46.9% | 0.077 |
| **Macro (7 datasets)** | **0.403** | **0.458** | **0.468** | **+5.5 pp** | **+1.1 pp** | | **0.490** |

*"One setup" adds LLM keywords, BM25 and a year filter to D2. Bold there means a significant gain over D2, except in the macro row.*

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

| Dataset | n | First stage | R1 | R2 (MaxP) | R3 | R4 | Oracle gate (R0 vs best R) | One setup + R4 (§12), gain over its own first stage |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| tatqa | 200 | 0.334 | +13.0 pp | +13.7 pp | +12.8 pp | **+14.7 pp** | 0.495 | **0.523** (+17.6 pp) |
| finqa | 200 | 0.300 | +6.5 pp | +14.5 pp | +6.2 pp | **+16.3 pp** | 0.481 | **0.629** (+26.5 pp) |
| convfinqa | 126 | 0.341 | +8.7 pp | +20.1 pp | +10.2 pp | **+20.8 pp** | 0.558 | **0.681** (+29.0 pp) |
| multiheirtt | 200 | 0.083 | +2.4 pp | +2.5 pp | +3.6 pp | **+3.8 pp** | 0.126 | **0.180** (+10.5 pp) |
| finqabench | 30 | 0.959 | −12.7 pp | −11.0 pp | −8.2 pp | −8.2 pp | 0.971 | 0.877 (−7.3 pp) |
| financebench | 45 | 0.827 | −23.2 pp | −28.7 pp | −8.4 pp | −9.8 pp | 0.885 | 0.897 (+2.8 pp, n.s.) |
| finder | 64 | 0.433 | −10.9 pp | −9.9 pp | −3.8 pp | −4.1 pp | 0.522 | 0.542 (+10.2 pp) |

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
| **One setup (§12):** ≤ 512 | +15.7 | +8.1 (n=17) | +20.1 | +11.9 (n=4) |
| **One setup:** 513–1,024 | +22.1 | +20.4 | +22.8 | +4.9 |
| **One setup:** 1,025–2,048 | +22.2 (n=8) | +35.6 | +38.8 | +11.7 |

Gains grow with chunk length, as expected if truncation is the failure being repaired.

## 5. Result 3 — The Phase 5 Prediction Failed (and Why That Is Useful)

Phase 5 expected `bge-reranker-v2-m3` to remove the need for the validation gate. On the passage datasets it still loses to dense `bge-m3@2048` alone (financebench R4 0.729 vs 0.827, finqabench 0.877 vs 0.959). Likely causes, all consistent with Phase 4's "context starvation" finding but **not isolated here**: no title in the reranker input, no first-stage score interpolation, no company filter, and a first stage that is already strong (pool recall@100 = 1.0 on two datasets).

Two engineering conclusions that *are* supported:

1. **A stronger first stage beat the earlier hybrid pipeline's first stage without any query expansion or BM25.** `bge-m3@2048` dense-only reaches 0.4333 on FinDER versus 0.3869 for the Phase 4 CombSUM stage-1 (different pipelines, not a controlled ablation) and 0.8273 on FinanceBench versus 0.7876. Combining `bge-m3` with the Phase 3–4 expansion/CombSUM stack is the natural next experiment.
2. **The gate is still needed, but its oracle is lower-risk than before.** Per-query oracle gating (R0 vs best R) adds +1 to +9 pp on passage datasets and **+4 to +22 pp on table datasets** (e.g. ConvFinQA 0.341 → 0.558), but the table-dataset oracle is almost equal to plain R4 (0.549), so on tables you can simply always rerank.

## 6. Result 4 — The Ceiling Is Candidate Depth, Not the Reranker

![Pool ceiling](./figures/long_context/fig6_pool_ceiling.png)

Reranking was limited to the **top 30** candidates to fit a T4 budget. On ConvFinQA, R4's Recall@10 (0.6746) equals the pool recall@30 (0.6746): *every relevant chunk the pool contained was already lifted into the top 10*. The remaining misses are depth (pool recall rises 0.675 → 0.818 at depth 100), not ranking. The same cap applies on FinQA (0.619 @30 vs 0.788 @100) and TAT-QA (0.637 vs 0.779). On MultiHiertt even depth 100 reaches only 0.16, so the first stage is the bottleneck there.

**Update (§12):** reading 100 candidates from a better pool confirmed this. Recall@10 on ConvFinQA rose from 0.675 to 0.889. On MultiHiertt it rose from 0.090 to 0.178, although 77% of its relevant passages still miss the pool.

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
| **One setup (§12):** R4, title-aware, **100 candidates** | ~4,420 ms | **+20.9 pp** | 2.5 GB |

- D2 costs ~7× D0 to index on table datasets but adds only ~1.3× query latency and storage; indexing is a one-off.
- R3 is the worst trade-off on tables (3× R1 latency, +0.6 pp). **R2 (MaxP) delivers 91% of R4's gain at about half the latency** and is the pragmatic option under a tight budget; R4 is the quality option.
- Calibration projects R4 over a full 26k-pair job at ~23 min and over 140k pairs at ~124 min on a T4 (`calibration.json`); depth 100 for all test queries is therefore feasible but not cheap.

## 8. Decisions and Recommended Config per Dataset Family

> **Update:** we now use one setup for every dataset (§12). This table records the best choice per family before that run.

| Family | First stage | Reranker | Evidence | One setup (§12), against this config |
|---|---|---|---|---|
| FinQA, ConvFinQA | D2 | **R4** (or R2 if latency-bound) | +16–21 pp, context-driven | 0.629 / 0.681, against 0.463 / 0.549 |
| TAT-QA | D2 | R4 (R1 is within 1.7 pp) | +14.7 pp; model/context both minor | 0.523, against 0.481 |
| MultiHiertt | **D1** (not D2) | R4, small gain | D2 significantly worse; pool recall is the limit | 0.180, against 0.121 |
| FinDER | **D2+gen** (§11) | **R3**, title-aware, top 100 | +13.7 pp over plain D2 | 0.542, against **0.570** |
| FinanceBench, FinQABench | D2 | **none** (or Phase 4 title-aware, gated) | every plain reranker loses | 0.897 / 0.877, against 0.827 / **0.959** |

## 9. Limitations and Threats to Validity

- **Small passage samples** (n = 30/45/64): CIs are wide; finqabench/financebench conclusions about R3 vs R4 are weak. Direction is consistent across all four rerankers, which is the stronger evidence.
- **Rerank on a 200-query random sample** (seed 0) for four datasets; results are paired against R0 on the same queries, but absolute numbers differ from the full-set R0 (e.g. FinQA sample R0 0.300 vs full 0.332).
- **Local qrels cover ~30% of labels**: nDCG is a noisy proxy, not the leaderboard score.
- **Reranker depth fixed at 30** (100 in §11 and §12) and a single run per config (no seeds to vary; scoring is deterministic, query sampling is not).
- **Unexplained drift:** FinanceBench D0 is 0.7744 here versus 0.7660 in Phase 5 for the same nominal config. Not yet traced (candidate causes: chunk de-duplication or index build differences).
- Phase 3–5 components (expansion, BM25, CombSUM, title prefix, company filter) were **not** applied to the table datasets. On D2 they were tested on FinDER first (§11), and later on all seven without the company filter (§12).

## 10. Next Steps (ordered)

1. **Rerank depth sweep (30 → 50 → 100) on FinQA/ConvFinQA/TAT-QA** — the measured ceiling gap is 14 pp on ConvFinQA. Partly done: §12 uses depth 100, but there is no sweep. Effort S/M.
2. **Hybrid on top of D2:** BM25 + CombSUM with `bge-m3`, with table-header serialization for the table datasets. Hybrid search is done (§12); header serialization is still open. Effort M.
3. **Title-aware R3/R4 + score interpolation on passage datasets** to test whether the §5 loss is context starvation. Done for FinDER as part of the full pipeline, and the result fits that explanation (§11). §12 covers the other two: FinanceBench now gains from reranking (+2.8 pp, n.s.), FinQABench still loses (−7.3 pp).
4. **Dataset-level gate in code** selecting the §8 config (replaces the manual table). Dropped: one setup for all scores higher on average (§12).
5. **MultiHiertt:** multi-vector (for example the ColBERT mode of `bge-m3`) or row-level chunking to address the first-stage ceiling. Still the main open problem after §12. Effort L.

---

## 11. Follow-up: The Full FinDER Pipeline on the Large Models

§5 left a question open: does `bge-reranker-v2-m3` hurt FinDER because it is a poor fit, or because we gave it plain text with no title, no company filter and only 30 candidates? We ran the full pipeline on top of D2 twice to find out. All rows use the same 64 labelled queries on a Colab T4.

### What we ran

| | D2 (plain, §3–4) | D2+ctx (hand-written) | D2+gen (general) |
|---|---|---|---|
| Query expansion | none | hand dictionary | cached LLM keywords (`gpt-6-luna`) |
| Search | dense | dense + title-aware BM25 | dense + title-aware BM25 |
| Company filter | none | hand list, applied **after** the top-100 cut | GLiNER + Wikidata aliases, applied **before** the cut |
| Reranker input | text, top 30 | title + text, top 100 | title + text, top 100 |
| Final score | reranker only | 0.9 reranker + 0.1 stage 1 | 0.9 reranker + 0.1 stage 1 |

The weights (0.20 for BM25, 0.10 for stage 1) were fixed in Phase 4 and were not tuned here.

### Results

| nDCG@10 | R0 (no rerank) | R3 (512) | R4 (2048) | Pool recall@100 | Zero-hit queries (R3) |
|---|---:|---:|---:|---:|---:|
| D2 | 0.4333 | 0.3952 | 0.3921 | 0.8698 | 25 |
| D2+ctx | 0.3872 | 0.5343 | 0.5176 | 0.9102 | 15 |
| **D2+gen** | **0.5049** | **0.5699** | 0.5515 | **0.9271** | **13** |

| Comparison | Δ nDCG@10 | 95% CI | CI excludes 0 |
|---|---:|---|---|
| D2 R0 → D2+gen R3 (total gain) | **+13.7 pp** | +5.6 to +21.6 | yes |
| D2 R0 → D2+ctx R3 | +10.1 pp | +2.0 to +18.1 | yes |
| D2+ctx → D2+gen, before reranking | **+11.8 pp** | +3.8 to +19.7 | yes |
| D2+ctx → D2+gen, R3 | +3.6 pp | −0.3 to +8.3 | no |
| R3 → R4 on D2+gen | −1.8 pp | −4.0 to −0.1 | yes |

### What we learned

1. **The §5 loss came from the setup around the reranker, not the model itself.** The same R3 model costs 3.8 pp on plain D2 (within noise, §4) and adds 6.5 pp on D2+gen. This fits the context starvation explanation, but the title, the filter, the depth, the candidates and the blend all changed together, so we cannot say which one matters most.
2. **The general version is at least as good as the hand-written one.** It is clearly better before reranking. After reranking, the +3.6 pp could still be chance.
3. **A longer window does not help FinDER.** R4 is slightly below R3 on both pipelines. For 63 of the 64 queries, the longest relevant chunk fits in 512 tokens.
4. **The larger models add little once the pipeline is right.** The closest run on the 110M models scores 0.5640 ([doc 04, section 8](./04_query_expansion_and_hyde.md)), against 0.5699 here, although that run filters after the cut. A closer check is stage 1 with the same code and only the embedder changed: `bge-base` gives 0.4972 nDCG@10 and 0.9427 pool recall, `bge-m3` gives 0.5049 and 0.9271. The hand dictionary on the small models is still the highest FinDER score (0.5738), but it was written after reading these queries.
5. **Ranking is now the main limit.** Of the 13 zero-hit queries, 3 never had a relevant chunk in the pool. The other 10 did, and it was ranked below 10.

### Why the filter moved before the search

Filtering after the top-100 cut cannot bring back a passage that other companies already pushed out. We measured this locally on `bge-base` with the same LLM keywords, before spending GPU time:

| Stage 1 on `bge-base`, no reranking | nDCG@10 | Pool recall@100 |
|---|---:|---:|
| No company filter | 0.4312 | 0.9154 |
| Filter after the cut | 0.4830 | 0.9154 |
| Filter before the cut | 0.4894 | **0.9583** |
| Filter before the cut + typo matching (the version we ran) | **0.4972** | 0.9427 |

The last two rows differ by one or two queries, so we read them as equal.

### What went wrong on the way

- **The hand-written filter silently did nothing for 5 queries.** It mapped Nvidia to `NVIDIA` and Procter & Gamble to `P&G`, but the corpus ids start with `NVDA` and `PG`. Nothing matched, so the code fell back to the full pool. GLiNER plus the alias table maps both correctly, and finds the right company on 62 of 64 queries against 56.
- **Plain edit distance is unsafe on short words.** With 2 errors allowed, "what" matched "woot", an Amazon brand, and nearly every FinQABench query matched some company. A wrong company cannot be repaired by the reranker, because the right passages are removed before it runs. The rule we kept allows 1 error up to 5 letters and 2 above that, and only for words that never occur in the corpus. It fixes both `appl` queries.
- **Shortened names are still missed.** "berkshire" and "unitedhealth" are not typos, so they map to nothing and those two queries search every company.

### Limits of this result

- It covers 64 queries and one dataset.
- The alias table was built from the tickers in the FinDER ids, and passages are tagged from their titles. Only FinDER and FinanceBench have titles, so this does not show that the filter works on any corpus.
- The LLM keywords and GLiNER entities are cached for the labelled queries only. A new query needs one call to each.

The full report is in [`artifacts/finder_general/report.md`](./artifacts/finder_general/report.md), next to the cached inputs. To reproduce, run Cell 7c of `docs/colab_runner.md` (`--finder-general`, commit `fc3999c`).

---

## 12. Follow-up: One Setup for All Seven Datasets

§8 recommends a different config per dataset family, and §11 was tested on FinDER only. Here we ran one fixed, automatic setup on every dataset, once with BM25 and once with SPLADE.

### What we ran

| Step | Setting on every dataset |
|---|---|
| Query expansion | cached LLM keywords (`gpt-6-luna`), used for search only |
| Search | `bge-m3@2048` + BM25 or SPLADE, CombSUM 0.8 / 0.2 |
| Year filter | if the query names a year, drop passages that mention only other years; passages with no year stay |
| Company filter | none, because few queries outside FinDER name a company |
| Reranker | R4 on title (where there is one) + text, original query, top 100 |
| Final score | 0.9 reranker + 0.1 search |

The weights are the ones fixed in Phase 4. Nothing was tuned here.

### Results on the four table datasets

nDCG@10 on the same sampled queries as §4:

| Dataset | n | D0 baseline | Previous best (plain R4) | One setup, no rerank | **One setup, BM25** | One setup, SPLADE | BM25 vs. previous best (95% CI) | BM25 → SPLADE (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|---|
| FinQA | 200 | 0.222 | 0.463 | 0.364 | **0.629** | 0.580 | +16.6 pp [+12.0, +21.3] | −4.8 pp [−8.1, −2.2] |
| ConvFinQA | 126 | 0.239 | 0.549 | 0.391 | **0.681** | 0.650 | +13.2 pp [+7.3, +18.9] | −3.1 pp [−5.8, −0.6] |
| TAT-QA | 200 | 0.269 | 0.481 | 0.347 | **0.523** | 0.502 | +4.3 pp [+0.9, +8.0] | −2.2 pp [−4.5, −0.3] |
| MultiHiertt | 200 | 0.063 | 0.121 (D1) | 0.075 | **0.180** | 0.148 | +5.9 pp [+3.9, +8.1] | −3.3 pp [−5.0, −1.6] |

### Results on the three passage datasets

| Dataset | n | D0 baseline | Previous best | One setup, no rerank | One setup, BM25 | One setup, SPLADE | BM25 vs. previous best (95% CI) |
|---|---:|---:|---:|---:|---:|---:|---|
| FinanceBench | 45 | 0.774 | 0.827 (D2) | 0.869 | 0.897 | **0.903** | +6.9 pp [+1.5, +12.1] |
| FinDER | 64 | 0.341 | **0.570** (D2+gen R3) | 0.441 | 0.542 | 0.544 | −2.7 pp [−5.4, −0.5] |
| FinQABench | 30 | 0.896 | **0.959** (D2) | 0.950 | 0.877 | 0.877 | −8.1 pp [−14.5, −2.9] |

BM25 and SPLADE are about equal on all three. Averaged over the seven datasets, the baseline scores 0.401, the previous best per dataset 0.567, one setup with BM25 **0.619**, and with SPLADE 0.601.

### Where the table gains come from

| Dataset | Pool recall@30, plain D2 → one setup | Pool recall@100, plain D2 → one setup | Recall@10 after R4, plain D2 → one setup | Queries with no hit in the top 10 |
|---|---:|---:|---:|---:|
| FinQA | 0.570 → 0.655 | 0.755 → 0.950 | 0.545 → **0.840** | 91 → 32 of 200 |
| ConvFinQA | 0.675 → 0.770 | 0.817 → 0.952 | 0.675 → **0.889** | 41 → 14 of 126 |
| TAT-QA | 0.640 → 0.690 | 0.790 → 0.895 | 0.590 → **0.695** | 82 → 61 of 200 |
| MultiHiertt | 0.105 → 0.117 | 0.155 → 0.227 | 0.090 → **0.178** | 132 → 77 of 200 |

The MultiHiertt row compares with D2 so that all rows match. Its previous best used D1.

### What we learned

1. **Better search and deeper reranking were both needed.** On FinQA, ConvFinQA and MultiHiertt, the final recall@10 is higher than the old pool allows at depth 100, and higher than the new pool allows at depth 30. Neither change alone could have reached it. We did not measure how much each one adds.
2. **Before reranking, the gain is small.** Over all labelled queries, the new search adds 5 pp on FinQA and ConvFinQA and nothing measurable on TAT-QA or MultiHiertt. Its value is in bringing more relevant passages into the top 100 for the reranker.
3. **BM25 is the default.** It beats SPLADE on all four table datasets. SPLADE reads only the first 512 tokens, which may be why, but we did not test it.
4. **Long tables gain the most.** On FinQA and ConvFinQA, reranking adds 36 to 39 pp when the relevant table is 1,025 to 2,048 tokens long (§4.2).
5. **One setup can replace the gate.** It scores 5.2 pp higher on average than picking the best earlier config per dataset.

### What did not work

- **FinDER lost 2.7 pp** against §11. The company filter is the main difference, but §11 also used the 512-token reranker.
- **Reranking still hurts FinQABench,** 0.950 to 0.877. We left it on, because switching it off for 30 queries would be tuning to the labels.
- **MultiHiertt is still limited by search.** 77% of its relevant passages miss the top 100.

### Limits of this result

- The keywords, the year filter, BM25, the title and the depth changed together, so we cannot credit any single one.
- All seven datasets are financial. This says nothing yet about other domains.
- It is slower: about 4.4 s of reranking per query on the table datasets with a T4, against 1.4 s at depth 30 (§7).
- The keywords are cached for the labelled queries. A new query needs one LLM call.

The full report is in [`artifacts/unified/report.md`](./artifacts/unified/report.md), next to the cached keywords. To reproduce, run Cells 7d and 7e of `docs/colab_runner.md` (`--unified`, commit `dc7139e`). The figures above still show the original runs only.

---

*Reproduce the figures and the paired table:* `uv run python -m src.plot_long_context_analysis` (reads [`artifacts/long_context/`](./artifacts/long_context/), writes [`figures/long_context/`](./figures/long_context/), including `rerank_vs_first_stage.csv`).

[← Back to Executive Overview (`result.md`)](./result.md)
