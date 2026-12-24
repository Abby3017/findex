# Question side: rewrites, hypothetical tables, weights, routing

**Nothing clearly beat setup A on MultiHiertt.** Setup Q scores 0.266 against 0.254, but the range [-0.001, +0.027]
includes zero and it was picked from 71 variants. On ConvFinQA dev, Q scores 0.792 against 0.722 [+0.027, +0.116].

Setup Q = setup A, halved for passages that name none of the question's years, plus one search with a hypothetical table.
Code: `r2_query.py` (variants), `r2_query_more.py` (`best(name, d)`, controls, misses). Rewrites: `r2_query_rewrites.json`,
frozen before any score, sha256 `0fe5e2b4...d138bffcef`.

## Sources

Page fetches failed: arxiv.org and aclanthology.org do not resolve in this session. **I did not read any paper in full,
including 2606.08577.** Everything here comes from web-search summaries, so check it before quoting it.

| source | what the summary says | what it implies here |
|---|---|---|
| [2606.08577](https://arxiv.org/pdf/2606.08577), [Findings of EMNLP 2026](https://aclanthology.org/2026.findings-emnlp.1644/), When Should Queries Be Decomposed? | Decomposition costs first-stage search 1.6 to 4.3 nDCG@10 points and gains 3.9 to 7.6 at reranking. Keep the full question for search. | Tested with BM25 as the re-scorer: no difference. The reported gain is for a neural reranker, which we lack. |
| [2604.01733](https://arxiv.org/abs/2604.01733), From BM25 to Corrective RAG | On text-and-table financial questions, HyDE and multi-query add little or hurt. BM25 beats dense search. Hybrid plus reranker is best. | Matches MultiHiertt, not ConvFinQA. That test is said to use dense HyDE; ours is word search. |
| [2608.00183](https://arxiv.org/pdf/2608.00183), Limits of Query-Adaptive Sparse-Dense Fusion | Per-question routing did not beat one fixed mix. | Same result here. |
| [2610.33936](https://arxiv.org/pdf/2610.33936), HySE | Searching with a hypothetical table schema: +2.0 points recall@10, +2.3 recall@50. | Closest to our HyDE rows. The gain is small there too. |
| [2601.11863](https://arxiv.org/pdf/2601.11863), metadata in SEC filing search | Filing year, form and section work better as search signals than as filters applied afterwards. | Supports the year rule. Company name is missing from our passages. |
| [2411.16732](https://arxiv.org/pdf/2411.16732), FinanceRAG challenge entry | Used query expansion and decomposition, and tables only for MultiHiertt. | Tables only already failed here (RESULTS.md). |

## How the rewrites were made

Claude acted as the rewriting model, once, for 146 MultiHiertt and 62 distinct ConvFinQA dev questions, from the question
text alone and before any score or passage. The questions were printed without ids, in hash order. Instruction used for all:

> From the question text alone, copy out the target line items and the condition line items as worded, fixing glued words.
> Give the section or column, the years, the unit and the question type. Separately, write the header and the 4 to 8 row
> labels of the annual-report table (or the sentence) most likely to hold the answer. Do not invent amounts.

## Results (dev)

MH = MultiHiertt (146 questions), CQ = ConvFinQA (63, `convfinqa+tables`). Differences and ranges are against setup A.
"Parse labels" are table labels matched from the parse. "Views" are the three BM25 searches in setup A.
Bag-of-words, year and placebo rows are controls.

| setup | MH nDCG@10 | MH recall@100 | MH vs A [95%] | MH one / multi | CQ nDCG@10 | CQ recall@100 | CQ vs A [95%] | CQ one / multi |
|---|---:|---:|---|---|---:|---:|---|---|
| setup A | 0.254 | 0.322 | +0.000 [+0.000, +0.000] | 0.200 / 0.303 | 0.722 | 0.952 | +0.000 [+0.000, +0.000] | 0.694 / 0.827 |
| parse labels alone (sum) | 0.190 | 0.242 | -0.064 [-0.097, -0.029] | 0.121 / 0.253 | 0.411 | 0.619 | -0.311 [-0.417, -0.201] | 0.465 / 0.202 |
| setup A labels alone | 0.193 | 0.241 | -0.061 [-0.094, -0.028] | 0.124 / 0.255 | 0.370 | 0.635 | -0.352 [-0.449, -0.253] | 0.416 / 0.192 |
| views + parse labels (replaces longest match) | 0.255 | 0.329 | +0.001 [-0.008, +0.008] | 0.199 / 0.305 | 0.727 | 0.952 | +0.005 [-0.018, +0.027] | 0.704 / 0.817 |
| A + parse labels | 0.259 | 0.334 | +0.005 [-0.009, +0.018] | 0.199 / 0.312 | 0.708 | 0.952 | -0.014 [-0.051, +0.024] | 0.695 / 0.758 |
| A labels and parse labels, half each | 0.256 | 0.324 | +0.002 [-0.004, +0.008] | 0.201 / 0.305 | 0.731 | 0.952 | +0.009 [+0.000, +0.022] | 0.706 / 0.827 |
| views of parse text instead of the question + labels | 0.256 | 0.340 | +0.002 [-0.009, +0.013] | 0.208 / 0.299 | 0.704 | 0.968 | -0.018 [-0.069, +0.028] | 0.672 / 0.827 |
| A + views of parse text | 0.251 | 0.330 | -0.004 [-0.015, +0.009] | 0.200 / 0.295 | 0.725 | 0.952 | +0.003 [-0.026, +0.033] | 0.698 / 0.827 |
| views + parse labels, {'target': 2} | 0.258 | 0.329 | +0.004 [-0.006, +0.013] | 0.200 / 0.309 | 0.716 | 0.952 | -0.006 [-0.029, +0.013] | 0.691 / 0.812 |
| views + parse labels, {'cond': 2} | 0.251 | 0.333 | -0.003 [-0.012, +0.005] | 0.199 / 0.298 | 0.727 | 0.952 | +0.005 [-0.018, +0.027] | 0.704 / 0.817 |
| views + parse labels, {'section': 0} | 0.257 | 0.330 | +0.003 [-0.007, +0.014] | 0.203 / 0.306 | 0.728 | 0.952 | +0.006 [-0.018, +0.027] | 0.704 / 0.817 |
| views + parse labels, {'section': 0.5} | 0.255 | 0.330 | +0.000 [-0.008, +0.009] | 0.200 / 0.304 | 0.727 | 0.952 | +0.006 [-0.018, +0.027] | 0.704 / 0.817 |
| views + parse labels, {'year': 0} | 0.255 | 0.319 | +0.001 [-0.010, +0.011] | 0.198 / 0.306 | 0.675 | 0.952 | -0.047 [-0.091, -0.006] | 0.640 / 0.812 |
| views + parse labels, {'year': 0.5} | 0.257 | 0.329 | +0.002 [-0.007, +0.011] | 0.199 / 0.308 | 0.716 | 0.952 | -0.006 [-0.029, +0.013] | 0.691 / 0.812 |
| views + parse labels, {'year': 2} | 0.254 | 0.325 | +0.000 [-0.008, +0.008] | 0.199 / 0.304 | 0.745 | 0.952 | +0.023 [-0.008, +0.055] | 0.724 / 0.827 |
| views + parse labels, soft-AND power 0.5 | 0.257 | 0.322 | +0.003 [-0.006, +0.012] | 0.198 / 0.310 | 0.726 | 0.952 | +0.005 [-0.017, +0.024] | 0.700 / 0.827 |
| views + parse labels, soft-AND power 1 | 0.257 | 0.319 | +0.003 [-0.006, +0.012] | 0.197 / 0.312 | 0.727 | 0.952 | +0.005 [-0.022, +0.031] | 0.701 / 0.827 |
| views + parse labels, soft-AND power 2 | 0.253 | 0.317 | -0.001 [-0.012, +0.010] | 0.194 / 0.306 | 0.733 | 0.952 | +0.011 [-0.019, +0.044] | 0.709 / 0.827 |
| views + parse labels, no rarity weight | 0.251 | 0.319 | -0.003 [-0.013, +0.007] | 0.194 / 0.302 | 0.753 | 0.952 | +0.031 [+0.006, +0.060] | 0.737 / 0.814 |
| A with label weight 0.5 | 0.240 | 0.314 | -0.014 [-0.022, -0.006] | 0.185 / 0.290 | 0.713 | 0.952 | -0.009 [-0.038, +0.019] | 0.691 / 0.794 |
| A with label weight 1.5 | 0.256 | 0.324 | +0.002 [-0.006, +0.011] | 0.201 / 0.306 | 0.710 | 0.952 | -0.012 [-0.042, +0.019] | 0.690 / 0.788 |
| A with label weight 2 | 0.253 | 0.322 | -0.001 [-0.014, +0.011] | 0.192 / 0.307 | 0.689 | 0.952 | -0.032 [-0.071, +0.003] | 0.671 / 0.758 |
| A with label weight 3 | 0.241 | 0.320 | -0.013 [-0.033, +0.009] | 0.170 / 0.305 | 0.639 | 0.952 | -0.083 [-0.132, -0.037] | 0.633 / 0.663 |
| HyDE alone (views) | 0.199 | 0.306 | -0.055 [-0.084, -0.026] | 0.153 / 0.240 | 0.648 | 1.000 | -0.074 [-0.164, +0.010] | 0.616 / 0.768 |
| HyDE alone (labels in one table) | 0.143 | 0.214 | -0.112 [-0.146, -0.078] | 0.081 / 0.198 | 0.316 | 0.571 | -0.405 [-0.515, -0.297] | 0.346 / 0.202 |
| A + 0.5 x HyDE views | 0.260 | 0.334 | +0.006 [-0.001, +0.013] | 0.204 / 0.310 | 0.762 | 0.952 | +0.040 [+0.007, +0.076] | 0.745 / 0.827 |
| A + 0.5 x HyDE labels | 0.257 | 0.332 | +0.003 [-0.006, +0.012] | 0.199 / 0.309 | 0.749 | 0.952 | +0.027 [-0.001, +0.059] | 0.727 / 0.833 |
| A + 1 x HyDE views | 0.261 | 0.339 | +0.006 [-0.004, +0.018] | 0.209 / 0.307 | 0.772 | 0.952 | +0.050 [+0.012, +0.090] | 0.753 / 0.843 |
| A + 1 x HyDE labels | 0.252 | 0.333 | -0.002 [-0.014, +0.010] | 0.189 / 0.308 | 0.738 | 0.952 | +0.016 [-0.013, +0.047] | 0.714 / 0.829 |
| A + 2 x HyDE views | 0.263 | 0.337 | +0.008 [-0.005, +0.023] | 0.214 / 0.306 | 0.761 | 0.968 | +0.039 [-0.001, +0.081] | 0.737 / 0.852 |
| A + 2 x HyDE labels | 0.231 | 0.325 | -0.023 [-0.045, -0.002] | 0.160 / 0.295 | 0.690 | 0.952 | -0.032 [-0.081, +0.019] | 0.688 / 0.698 |
| A + 1 x HyDE views + 1 x HyDE labels | 0.263 | 0.338 | +0.008 [-0.007, +0.025] | 0.208 / 0.311 | 0.767 | 0.952 | +0.045 [+0.003, +0.089] | 0.746 / 0.848 |
| A + parse labels + HyDE views + HyDE labels | 0.259 | 0.342 | +0.005 [-0.012, +0.023] | 0.195 / 0.317 | 0.771 | 0.968 | +0.049 [-0.003, +0.103] | 0.769 / 0.780 |
| A + items mean, whole collection | 0.258 | 0.329 | +0.004 [-0.004, +0.013] | 0.206 / 0.305 | 0.734 | 0.952 | +0.012 [-0.004, +0.034] | 0.708 / 0.833 |
| A + items mean, top 100 only | 0.258 | 0.322 | +0.004 [-0.004, +0.013] | 0.206 / 0.305 | 0.734 | 0.952 | +0.012 [-0.004, +0.034] | 0.708 / 0.833 |
| A + items mean, top 200 only | 0.258 | 0.329 | +0.004 [-0.004, +0.013] | 0.206 / 0.305 | 0.734 | 0.952 | +0.012 [-0.004, +0.034] | 0.708 / 0.833 |
| A + items best, whole collection | 0.259 | 0.324 | +0.004 [-0.004, +0.014] | 0.206 / 0.306 | 0.734 | 0.952 | +0.013 [-0.004, +0.035] | 0.709 / 0.833 |
| A + items best, top 100 only | 0.259 | 0.322 | +0.004 [-0.004, +0.014] | 0.206 / 0.306 | 0.734 | 0.952 | +0.013 [-0.004, +0.035] | 0.709 / 0.833 |
| A + items best, top 200 only | 0.259 | 0.324 | +0.004 [-0.004, +0.014] | 0.206 / 0.306 | 0.734 | 0.952 | +0.013 [-0.004, +0.035] | 0.709 / 0.833 |
| A + items worst, whole collection | 0.260 | 0.325 | +0.006 [-0.002, +0.016] | 0.208 / 0.308 | 0.728 | 0.952 | +0.006 [-0.007, +0.023] | 0.702 / 0.827 |
| A + items worst, top 100 only | 0.260 | 0.322 | +0.006 [-0.002, +0.016] | 0.208 / 0.308 | 0.728 | 0.952 | +0.006 [-0.007, +0.023] | 0.702 / 0.827 |
| A + items worst, top 200 only | 0.260 | 0.325 | +0.006 [-0.002, +0.016] | 0.208 / 0.308 | 0.728 | 0.952 | +0.006 [-0.007, +0.023] | 0.702 / 0.827 |
| A + items geometric mean, whole collection | 0.258 | 0.326 | +0.004 [-0.004, +0.013] | 0.208 / 0.303 | 0.737 | 0.952 | +0.015 [-0.002, +0.036] | 0.709 / 0.843 |
| A + items geometric mean, top 100 only | 0.258 | 0.322 | +0.004 [-0.004, +0.013] | 0.208 / 0.303 | 0.737 | 0.952 | +0.015 [-0.002, +0.036] | 0.709 / 0.843 |
| A + items geometric mean, top 200 only | 0.258 | 0.329 | +0.004 [-0.004, +0.013] | 0.208 / 0.303 | 0.737 | 0.952 | +0.015 [-0.002, +0.036] | 0.709 / 0.843 |
| items mean replaces A inside the top 100 | 0.184 | 0.322 | -0.071 [-0.093, -0.048] | 0.149 / 0.214 | 0.537 | 0.952 | -0.184 [-0.267, -0.106] | 0.464 / 0.819 |
| A + HyDE (views + labels), top 100 only | 0.263 | 0.322 | +0.009 [-0.006, +0.026] | 0.208 / 0.313 | 0.767 | 0.952 | +0.045 [+0.003, +0.089] | 0.746 / 0.848 |
| views + parse labels, years=parse | 0.255 | 0.330 | +0.001 [-0.008, +0.008] | 0.199 / 0.305 | 0.727 | 0.952 | +0.005 [-0.018, +0.027] | 0.704 / 0.817 |
| views + parse labels, years=before | 0.255 | 0.330 | +0.001 [-0.007, +0.009] | 0.200 / 0.305 | 0.727 | 0.952 | +0.005 [-0.018, +0.027] | 0.704 / 0.817 |
| A + 0.5 x year anywhere in passage | 0.258 | 0.322 | +0.004 [-0.002, +0.010] | 0.207 / 0.304 | 0.752 | 0.952 | +0.031 [+0.008, +0.059] | 0.733 / 0.827 |
| A, halved when no question year is in the passage | 0.257 | 0.331 | +0.003 [-0.003, +0.010] | 0.201 / 0.308 | 0.758 | 0.952 | +0.036 [+0.013, +0.065] | 0.739 / 0.827 |
| A + 0.3 x unit named in passage | 0.254 | 0.324 | +0.000 [-0.002, +0.002] | 0.201 / 0.302 | 0.724 | 0.952 | +0.002 [+0.000, +0.006] | 0.697 / 0.827 |
| route: label weight 2 for table questions, 0.5 for others | 0.257 | 0.324 | +0.003 [-0.006, +0.014] | 0.190 / 0.318 | 0.701 | 0.952 | -0.021 [-0.055, +0.010] | 0.677 / 0.794 |
| route: label weight 2 for table questions, 1 for others | 0.260 | 0.323 | +0.006 [-0.003, +0.016] | 0.195 / 0.318 | 0.710 | 0.952 | -0.012 [-0.029, +0.000] | 0.680 / 0.827 |
| route: label weight 1 for table questions, 0.5 for others | 0.252 | 0.323 | -0.002 [-0.006, +0.001] | 0.195 / 0.303 | 0.713 | 0.952 | -0.009 [-0.038, +0.019] | 0.691 / 0.794 |
| route: label weight 1 for table questions, 0 for others | 0.250 | 0.317 | -0.004 [-0.013, +0.004] | 0.195 / 0.300 | 0.672 | 0.952 | -0.050 [-0.097, -0.003] | 0.641 / 0.794 |
| route: HyDE only for text questions | 0.255 | 0.321 | +0.001 [-0.004, +0.006] | 0.204 / 0.301 | 0.767 | 0.952 | +0.045 [+0.003, +0.089] | 0.746 / 0.848 |
| route: HyDE only for table questions | 0.262 | 0.340 | +0.008 [-0.007, +0.023] | 0.204 / 0.314 | 0.722 | 0.952 | +0.000 [+0.000, +0.000] | 0.694 / 0.827 |
| A + HyDE views | 0.261 | 0.339 | +0.006 [-0.004, +0.018] | 0.209 / 0.307 | 0.772 | 0.952 | +0.050 [+0.012, +0.090] | 0.753 / 0.843 |
| A, halved without the year | 0.257 | 0.331 | +0.003 [-0.003, +0.010] | 0.201 / 0.308 | 0.758 | 0.952 | +0.036 [+0.013, +0.065] | 0.739 / 0.827 |
| setup Q: A halved without the year + HyDE views | 0.266 | 0.342 | +0.012 [-0.001, +0.027] | 0.212 / 0.315 | 0.792 | 0.968 | +0.070 [+0.027, +0.116] | 0.779 / 0.843 |
| both halved without the year | 0.265 | 0.335 | +0.011 [-0.002, +0.026] | 0.210 / 0.314 | 0.792 | 0.968 | +0.070 [+0.027, +0.116] | 0.779 / 0.843 |
| A + HyDE as one bag of words | 0.259 | 0.339 | +0.005 [-0.005, +0.016] | 0.209 / 0.304 | 0.772 | 0.952 | +0.050 [+0.012, +0.090] | 0.753 / 0.843 |
| A + HyDE, only words already in the question | 0.260 | 0.333 | +0.006 [-0.001, +0.013] | 0.206 / 0.307 | 0.749 | 0.952 | +0.027 [-0.001, +0.060] | 0.729 / 0.824 |
| A + HyDE, only words not in the question | 0.259 | 0.329 | +0.005 [-0.007, +0.018] | 0.206 / 0.307 | 0.777 | 0.968 | +0.055 [+0.017, +0.096] | 0.762 / 0.833 |
| A + HyDE without years | 0.258 | 0.333 | +0.004 [-0.006, +0.014] | 0.205 / 0.305 | 0.747 | 0.968 | +0.026 [-0.002, +0.057] | 0.723 / 0.843 |
| A + HyDE without years the question lacks | 0.259 | 0.337 | +0.005 [-0.005, +0.015] | 0.207 / 0.305 | 0.762 | 0.968 | +0.040 [+0.007, +0.077] | 0.741 / 0.843 |
| A + the question again (weight control) | 0.252 | 0.318 | -0.002 [-0.006, +0.002] | 0.200 / 0.299 | 0.732 | 0.952 | +0.011 [-0.004, +0.031] | 0.709 / 0.822 |
| A + HyDE of another question (placebo) | 0.256 | 0.319 | +0.002 [-0.006, +0.010] | 0.204 / 0.303 | 0.730 | 0.952 | +0.008 [-0.019, +0.038] | 0.698 / 0.850 |
| A + HyDE on full only | 0.262 | 0.334 | +0.007 [-0.002, +0.018] | 0.214 / 0.305 | 0.772 | 0.952 | +0.050 [+0.013, +0.090] | 0.757 / 0.833 |
| A + HyDE on rows+textwin only | 0.258 | 0.335 | +0.004 [-0.006, +0.014] | 0.211 / 0.299 | 0.759 | 0.968 | +0.037 [+0.007, +0.070] | 0.737 / 0.843 |
| A + HyDE on win128/64 only | 0.260 | 0.340 | +0.006 [-0.003, +0.017] | 0.210 / 0.305 | 0.774 | 0.952 | +0.052 [+0.014, +0.093] | 0.756 / 0.843 |

ConvFinQA check on what the rewriting model may have remembered. Some of its rows contain details that are not in the question
(exact fiscal dates, peer companies). I marked 27 of 63 questions where I recognised the filing. I did this after seeing
the biggest gains, so it is approximate.

| setup | CQ nDCG@10 | vs A [95%] |
|---|---:|---|
| A + HyDE, but A alone on the 27 recognised | 0.744 | +0.022 [-0.000, +0.049] |
| A + HyDE only on the 27 recognised | 0.750 | +0.028 [-0.000, +0.061] |
| Q, no HyDE on the 27 recognised | 0.774 | +0.052 [+0.020, +0.089] |
| A + HyDE without numbers the question lacks | 0.760 | +0.038 [+0.005, +0.075] |
| Q with HyDE without numbers the question lacks | 0.790 | +0.069 [+0.027, +0.116] |

## What worked

- **HyDE as a fourth BM25 search.** ConvFinQA 0.722 → 0.772: 11 questions better, 4 worse, 48 unchanged. The gain comes from
  words the question lacks (0.777 with only those, 0.749 with only the question's own). Another question's HyDE gives 0.730
  and repeating the question 0.732, so it is not a weighting effect. On MultiHiertt 19 are better, 16 worse, 111 unchanged.
- **Halving passages that name none of the question's years.** ConvFinQA 0.722 → 0.758. This needs no language model.
  MultiHiertt 0.254 → 0.257, which is noise.

## What did not

- **Parse as label spans:** 0.255 against 0.254. The questions quote table labels word for word, so longest match already
  finds nearly the same ones.
- **Weights and soft-AND:** all MultiHiertt changes within ±0.005, except label weights of 0.5 and 3, which hurt. ConvFinQA
  preferred no rarity weight (+0.031) and a double year weight (+0.023); neither holds on MultiHiertt.
- **Decomposition:** the same score whether it covers the whole collection or only the top 100 or 200 (+0.004 to +0.006).
  Replacing A with the item scores inside the top 100 drops MultiHiertt to 0.184, so the full question must stay in the mix.
- **Routing by question type:** best +0.008 on MultiHiertt, no better than HyDE for every question. Heavier labels for
  table questions gave +0.006 on MultiHiertt and -0.012 on ConvFinQA.
- **Units:** no effect, because most passages say "million".
- **Projected years:** using the year before the projected one changed nothing.

## Misses (MultiHiertt)

Setup A has no correct passage in the top 10 for 38 of 146 questions. I read 15 at random, after the rewrites were frozen,
and judged the best-ranked correct passage of each by hand.

| kind of miss | count | examples |
|---|---:|---|
| Question lacks the information (no company, or a word like "value" or "balance") | 7 | inventories 2012 to 2013; average of total loan 2011; balance 2016 to 2017 |
| Several near-identical tables (same labels, another segment, year or company) | 5 | Total segment and Catastrophes; Commission and brokerage; backlog at year-end |
| Labelled passages do not contain what is asked, while the top result does | 2 | 30% of Total transaction and integration charges (best labelled passage has 2 of 7 words) |
| Item written differently | 1 | "principle payment" for "principal payments" |

Only the last kind is something a rewrite can fix. In the other 14 the question does not say which passage is meant.

## Caveats

- 71 variants were compared on the same dev halves, on top of about 100 earlier ones. Q was chosen after seeing them, so
  its ConvFinQA range is optimistic.
- ConvFinQA dev has 63 questions, and the HyDE gain rests on 15 of them.
- About half of the HyDE gain falls on filings the rewriting model may remember. A smaller model, or unseen filings, may gain less.
- Q needs one language-model call per question. Questions outside this file have no rewrite, so `best()` fails on them.

## To run once pretrained models are available

1. Repeat the decomposition test with a real reranker: full question for search, then per-item scores averaged with the
   full-question score on the top 100. This is the case the paper reports a gain for.
2. Embed the HyDE table and search dense table or row vectors, alone and added to Q.
3. Regenerate the rewrites with a small model and the same instruction, to see how much depends on the writer.
4. Repeat the year rule on the hybrid pipeline. It costs nothing.
