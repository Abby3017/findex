# Data-side experiments (round 2)

Dev halves only, word search only, no ids or passage order anywhere. All differences are against setup A.

## Result

| setup | needs labels | MultiHiertt dev nDCG@10 / recall@100 | against A [95%] | ConvFinQA dev | against A [95%] |
|---|---|---|---|---|---|
| Setup A | no | 0.254 / 0.322 | | 0.722 / 0.952 | |
| 1. Pairs: `best_scores` | no | 0.259 / 0.319 | +0.005 [-0.004, +0.014] | **0.771** / 0.952 | +0.049 [+0.014, +0.089] |
| 2. Pairs + sibling step: `sibling_scores` | yes, out of fold | **0.281 / 0.393** | +0.027 [+0.011, +0.044] | 0.771 / 0.952, trained on MultiHiertt only | +0.050 [+0.013, +0.092] |

On MultiHiertt, setup 1 is no better than A: +0.005 is noise. The gain there comes from the sibling step.

- **Pairs.** A's full-text part is replaced by question word pairs found within 16 words of each other, in any order
  (`r2_data_more.pairs_near`). The other three parts are unchanged.
- **Sibling step.** Most correct passages of a question come from one filing. One small model estimates how likely each passage is
  correct from its search score. A second estimates how likely two passages are to belong to the same question, from shared words,
  names, years, topics and layout. Passages close to the top 3 results then move up:
  `1 - (1 - P(question)) x product over the top 3 of (1 - P(top result correct) x P(sibling))`.

```python
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.r2_data_sib import sibling_scores
d, A = get("multiheirtt")              # or "convfinqa+tables"
S1 = best_scores(d)                    # d.qids x d.ids
S2 = sibling_scores("multiheirtt")     # same order, out-of-fold probabilities, about 1 minute
```

`R2_DATA_CACHE` sets the cache folder, which must exist.

### Checks on the sibling step

- Questions that share a correct passage are always in the same fold (the largest such group is 3 questions).
- Logistic model on three different splits: +0.020, +0.023, +0.026. Averaged with small trees: +0.022, +0.022, +0.026.
- An earlier version with different features and training data gave +0.018 to +0.022 on two splits.
- Control: links from random passages instead of the top 3 give -0.011, so the gain is not from re-scaling the scores.
- Removing any one feature leaves +0.020 to +0.026, so no single feature carries it.
- On A instead of setup 1: 0.275 / 0.406, +0.020 [+0.008, +0.035].
- 38 questions improve, 24 get worse, 84 do not change. Multi-hop goes from 0.303 to 0.336, one-hop from 0.200 to 0.220.
- It can crowd out the answer: every fact in the top 100 for multi-hop questions falls from 0.90 to 0.84.

### Caveats

- Both setups were picked after 240 runs on MultiHiertt and 131 on ConvFinQA in this round, on dev halves already used about 100 times. Expect less on
  new questions. The ConvFinQA gain rests on 63 questions; other window sizes gave +0.02 to +0.04, so 16 may be lucky.
- The sibling step is trained on dev labels. A fixed version without labels did not work (names from the top 3: +0.006, though
  recall@100 rose to 0.356).
- It suits data where a question has several correct passages from one document. ConvFinQA has one per question, so there is
  nothing to gain there.
- It rewards how MultiHiertt was labelled (whole contexts), not better answers: most of the passages it adds do not hold the answer.

## Diagnosis: is 0.5 possible?

**By ranking the current pool, practically no.** A perfect reranker on the top 100 would score 0.442 for A and 0.503 for the sibling step
(top 200: 0.483 and 0.559). Reaching 0.5 therefore needs either a near-perfect reranker or a much better first search.

146 questions, 631 correct passages. The kinds below are assigned by word rules, not read by hand:

| kind of correct passage | count | share | has a table | in A's top 10 | top 100 | bottom half |
|---|---:|---:|---:|---:|---:|---:|
| table with a quoted label, year fits (likely holds the answer) | 112 | 18% | 100% | 75% | 90% | 0% |
| table with a quoted label, year missing | 9 | 1% | 100% | 11% | 44% | 0% |
| no label, at least 2/3 of the question's words | 33 | 5% | 76% | 55% | 79% | 0% |
| no label, 1/3 to 2/3 of the words | 135 | 21% | 67% | 12% | 24% | 8% |
| under 1/3 of the words | 342 | 54% | 50% | 0% | 2% | 56% |

Passages that likely answer the question are already found. The rest of the score depends on passages that share little with it.

**The bottom half (about 200 passages).** There is almost no link to the question:
- 104 of 199 share no content word with it, and only 11 share a third or more of its words.
- 115 belong to questions that name a year; only 10 of those contain that year.

**But many are linked to another correct passage** of the same question, by names, words, word pairs, amounts or first line:

| linked to another correct passage | all 631 | bottom half | random passages of the same size and kind |
|---|---:|---:|---:|
| among its nearest 20 on any signal | 49% (310) | 46% (92) | 2% |
| among its nearest 100 | 67% (424) | 68% (134) | 12% |

- Best signals (nearest 100, all): word pairs 53%, all words 45%, company and product names 35%, first line 20%. Shared amounts help little (5%).
  Writing style alone hardly links anything (function words: 2% in the nearest 100 of the best-ranked correct passage).
- This counts a link from *any* correct passage, which a real search does not know. From the best-ranked one alone, only 32% are in
  the nearest 100 of any signal (23% of the bottom half; chance is about 7%).
- Links are also imprecise. When the top result is correct, the passage most similar to it is correct 13% of the time, and the next
  nine 1 to 7% each. Setup A's ranks 2 to 10 are correct 1 to 8% of the time, so there is a gain, but a small one.
- 34 bottom-half passages share no word with the question and are not linked at the nearest-100 level.

I also read 24 random bottom-half passages next to the best-ranked correct one (one quick reading). About 9 were clearly the same company, about
7 clearly another company or a much later year, and 8 unclear. None seemed to answer the question. Examples: a question on Federal Realty's
shareholders' equity also has a Newmont gold passage marked correct; Con Edison is paired with Vornado, and Ameriprise with ONEOK.

So the bottom half is mainly other pages of the same filing, plus a share of unrelated text no search could justify. A model that
recognises "same filing" better is the one data-side route left. Being perfect at it is not enough, because several passages of
that filing are not marked correct.

## What did not work on MultiHiertt, and why

- **BM25F, BM25+, per-field b.** At best 0.223 alone, against 0.196 for full text, so fields help one view. Added to A: -0.004. The row
  pieces and quoted labels already carry this.
- **Cleaner labels, carried headers and sections.** -0.004. Questions copy the raw labels, so little was being missed. 615 glued words were split,
  with no change. Joined plurals: -0.004 to -0.007 (ConvFinQA +0.00 to +0.02).
- **Row x column x year in one cell.** No gain (+0.001). Many questions ask about several cells or a trend.
- **Question-like expansions by rule.** -0.004 to -0.012. They repeat words already in the row pieces. QGpT's gain would come from new
  wording by a language model, which rules cannot give.
- **Corpus synonyms.** -0.003 to -0.008. Labels with similar neighbours are related items, not the same item ("operating profit" ~
  "income tax expense").
- **Near-duplicate tables.** 2.2 of the top 10 repeat an earlier passage's labels (half or more shared). They are correct as often as the others
  (5% against 4%), so diversity does nothing here and hurts ConvFinQA (up to -0.048).
- **Priors for length, tables and numbers.** +0.005 at best. Length has opposite signs on the two datasets.
- **Learned mix of 26 signals without siblings.** Logistic +0.003 to +0.008; boosted trees overfit (0.14 to 0.21).

## Sources

**arxiv.org is outside this session's network, so no paper could be read.** Everything below comes from search-result summaries;
check the papers before quoting any number.

| source | what the summary says | what it implies here |
|---|---|---|
| [2411.16732, Multi-Reranker](https://arxiv.org/abs/2411.16732) (2nd in FinanceRAG) | Question plus LLM keywords; tables only for MultiHiertt; light reranker on the top 200, then two larger ones. 0.63996 on the public leaderboard over all tasks. No MultiHiertt figure seen. | Tables only hurt our word search (0.119). Reranking 200 instead of 100 raises the ceiling from 0.503 to 0.559. |
| [2503.15191, Optimizing Retrieval Strategies](https://arxiv.org/abs/2503.15191) | MultiHiertt nDCG@10 0.247 at first search, 0.458 after voyage-rerank-2. Question expansion and markdown tables helped most. | The only MultiHiertt numbers found. Different question set, so only a rough comparison: our first search is level, and the reranker is the big step. |
| [2607.27523, Hierarchical Reranking](https://arxiv.org/abs/2607.27523) | Embedding search, then finer reranking; reports nDCG@20. No MultiHiertt figure seen. | Nothing to test without models. |
| [2604.01733, From BM25 to Corrective RAG](https://arxiv.org/abs/2604.01733) | FinQA, ConvFinQA, TAT-DQA. BM25 beats dense search on most measures; hybrid plus reranking is best (recall@5 0.816); HyDE and multi-query help little. | Supports word search as the base with a reranker on top. |
| [2508.06168, QGpT](https://arxiv.org/abs/2508.06168) | LLM questions from the first 10 rows, embedded with those rows, help dense and late-interaction search. | Rule-made questions did not help word search. Needs a language model and embeddings. |
| [2601.15849, CGPT](https://arxiv.org/abs/2601.15849) | Row clusters instead of first rows; average recall@1 up 16.5%. | If QGpT is tried, use rows from the whole table. |

## To run once pretrained models are available

1. A strong reranker on the top 200 of `sibling_scores` and of A. Then apply the sibling step *after* reranking: a more reliable top 3 should
   help it most.
2. Embedding similarity between passages as another sibling feature (company, business and period in one vector).
3. Embeddings on rows and 128-word windows, added to setup 1.
4. LLM-written questions per table (QGpT), and one LLM context line per passage naming company, year and section. The context line targets
   the sibling problem directly.

## All runs

Difference is against setup A. "multi" columns as in `RESULTS.md`. Quick checks before the final version are included.

### MultiHiertt dev (146)

#### Priors

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| A + -0.1 x length | 0.254 | 0.319 | +0.000 [-0.003, +0.003] | 0.198 / 0.305 | 0.71 / 0.87 | 0.46 |
| A + 0.1 x length | 0.259 | 0.321 | +0.005 [-0.001, +0.012] | 0.209 / 0.304 | 0.71 / 0.90 | 0.45 |
| A + 0.2 x length | 0.256 | 0.322 | +0.001 [-0.009, +0.012] | 0.203 / 0.303 | 0.73 / 0.90 | 0.45 |
| A + -0.1 x has a table | 0.255 | 0.321 | +0.000 [-0.002, +0.003] | 0.201 / 0.303 | 0.71 / 0.88 | 0.46 |
| A + 0.1 x has a table | 0.255 | 0.322 | +0.001 [-0.001, +0.003] | 0.201 / 0.304 | 0.71 / 0.90 | 0.45 |
| A + 0.2 x has a table | 0.255 | 0.319 | +0.001 [-0.002, +0.003] | 0.200 / 0.304 | 0.71 / 0.90 | 0.45 |
| A + -0.1 x number of tables | 0.255 | 0.321 | +0.001 [-0.003, +0.006] | 0.204 / 0.302 | 0.71 / 0.87 | 0.47 |
| A + 0.1 x number of tables | 0.258 | 0.322 | +0.004 [-0.006, +0.015] | 0.206 / 0.305 | 0.73 / 0.90 | 0.47 |
| A + 0.2 x number of tables | 0.244 | 0.321 | -0.010 [-0.022, +0.002] | 0.192 / 0.291 | 0.70 / 0.88 | 0.42 |
| A + -0.1 x count of numbers | 0.255 | 0.317 | +0.001 [-0.003, +0.004] | 0.198 / 0.305 | 0.71 / 0.86 | 0.46 |
| A + 0.1 x count of numbers | 0.256 | 0.318 | +0.002 [-0.005, +0.009] | 0.205 / 0.301 | 0.71 / 0.90 | 0.45 |
| A + 0.2 x count of numbers | 0.254 | 0.322 | -0.000 [-0.009, +0.009] | 0.208 / 0.296 | 0.71 / 0.90 | 0.45 |
| A + 0.3 x has a table, when the question says 'table' | 0.255 | 0.322 | +0.001 [+0.000, +0.002] | 0.200 / 0.304 | 0.71 / 0.90 | 0.45 |
| A - 0.25 x mean score over the other questions | 0.255 | 0.324 | +0.001 [-0.001, +0.003] | 0.199 / 0.305 | 0.71 / 0.90 | 0.46 |
| A - 0.5 x mean score over the other questions | 0.253 | 0.324 | -0.001 [-0.005, +0.002] | 0.195 / 0.305 | 0.71 / 0.88 | 0.45 |
| A - 1 x mean score over the other questions | 0.250 | 0.320 | -0.004 [-0.012, +0.003] | 0.199 / 0.296 | 0.70 / 0.87 | 0.44 |

#### Fields (BM25F, BM25+)

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| BM25F raw labels, equal | 0.194 | 0.266 | -0.060 [-0.085, -0.035] | 0.158 / 0.226 | 0.55 / 0.78 | 0.31 |
| BM25F raw labels, label=2 | 0.209 | 0.284 | -0.045 [-0.068, -0.024] | 0.155 / 0.257 | 0.60 / 0.81 | 0.34 |
| BM25F raw labels, label=4 | 0.217 | 0.290 | -0.038 [-0.057, -0.018] | 0.160 / 0.268 | 0.62 / 0.82 | 0.35 |
| BM25F raw labels, header=2 | 0.198 | 0.267 | -0.057 [-0.082, -0.031] | 0.161 / 0.231 | 0.55 / 0.78 | 0.32 |
| BM25F raw labels, caption=1 | 0.196 | 0.263 | -0.058 [-0.083, -0.033] | 0.162 / 0.226 | 0.53 / 0.77 | 0.32 |
| BM25F raw labels, number=0.5 | 0.191 | 0.267 | -0.063 [-0.087, -0.038] | 0.156 / 0.223 | 0.55 / 0.79 | 0.29 |
| BM25F raw labels, body=0.5 | 0.202 | 0.287 | -0.052 [-0.076, -0.030] | 0.158 / 0.242 | 0.56 / 0.81 | 0.34 |
| BM25F clean, carried headers, equal | 0.196 | 0.268 | -0.058 [-0.084, -0.031] | 0.159 / 0.230 | 0.53 / 0.78 | 0.32 |
| BM25F clean, carried headers, label=2 | 0.206 | 0.283 | -0.048 [-0.071, -0.026] | 0.158 / 0.250 | 0.58 / 0.79 | 0.34 |
| BM25F clean, carried headers, label=4 | 0.220 | 0.294 | -0.034 [-0.053, -0.015] | 0.166 / 0.268 | 0.60 / 0.83 | 0.36 |
| BM25F clean, carried headers, header=2 | 0.196 | 0.267 | -0.058 [-0.084, -0.032] | 0.160 / 0.228 | 0.53 / 0.78 | 0.32 |
| BM25F clean, carried headers, caption=1 | 0.196 | 0.266 | -0.058 [-0.084, -0.031] | 0.162 / 0.227 | 0.53 / 0.78 | 0.33 |
| BM25F clean, carried headers, number=0.5 | 0.195 | 0.270 | -0.060 [-0.085, -0.034] | 0.158 / 0.227 | 0.53 / 0.79 | 0.32 |
| BM25F clean, carried headers, body=0.5 | 0.200 | 0.284 | -0.054 [-0.078, -0.032] | 0.155 / 0.240 | 0.56 / 0.79 | 0.33 |
| BM25F label3 header2 caption1 | 0.215 | 0.294 | -0.039 [-0.060, -0.018] | 0.159 / 0.266 | 0.60 / 0.82 | 0.35 |
| BM25F .. b label/header 0.3 | 0.221 | 0.305 | -0.033 [-0.051, -0.015] | 0.175 / 0.262 | 0.62 / 0.84 | 0.36 |
| BM25F .. b body 0.9 | 0.215 | 0.292 | -0.040 [-0.060, -0.019] | 0.160 / 0.263 | 0.60 / 0.82 | 0.34 |
| BM25F .. k1=0.8 | 0.223 | 0.291 | -0.031 [-0.051, -0.011] | 0.178 / 0.264 | 0.62 / 0.82 | 0.37 |
| BM25F .. k1=3 | 0.205 | 0.290 | -0.050 [-0.071, -0.028] | 0.154 / 0.250 | 0.58 / 0.79 | 0.34 |
| BM25F+ delta=1 | 0.220 | 0.297 | -0.034 [-0.054, -0.014] | 0.172 / 0.264 | 0.62 / 0.84 | 0.36 |
| BM25F+ delta=0.5 | 0.219 | 0.300 | -0.035 [-0.054, -0.015] | 0.173 / 0.261 | 0.61 / 0.84 | 0.36 |
| A + BM25F | 0.250 | 0.321 | -0.004 [-0.011, +0.003] | 0.194 / 0.301 | 0.70 / 0.88 | 0.45 |
| A + BM25F+ (delta 1) | 0.252 | 0.319 | -0.003 [-0.010, +0.004] | 0.193 / 0.304 | 0.70 / 0.88 | 0.46 |

#### Labels and cleaning

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| views + round-1 cells, quoted run | 0.251 | 0.319 | -0.003 [-0.012, +0.006] | 0.201 / 0.297 | 0.70 / 0.90 | 0.45 |
| views + round-1 cells, any order | 0.251 | 0.318 | -0.003 [-0.012, +0.006] | 0.193 / 0.303 | 0.70 / 0.88 | 0.45 |
| views + round-1 cells, both | 0.254 | 0.318 | +0.000 [-0.009, +0.010] | 0.198 / 0.305 | 0.70 / 0.88 | 0.45 |
| views + round-1 cells, quoted run, coverage^0.5 | 0.253 | 0.312 | -0.002 [-0.010, +0.007] | 0.202 / 0.298 | 0.70 / 0.86 | 0.45 |
| views + round-1 cells, quoted run, coverage^1 | 0.253 | 0.311 | -0.001 [-0.011, +0.008] | 0.203 / 0.298 | 0.70 / 0.84 | 0.45 |
| views + clean labels, carried headers + sections, quoted run | 0.250 | 0.320 | -0.004 [-0.012, +0.004] | 0.196 / 0.298 | 0.70 / 0.90 | 0.44 |
| views + clean labels, carried headers + sections, any order | 0.249 | 0.315 | -0.005 [-0.014, +0.003] | 0.190 / 0.302 | 0.69 / 0.88 | 0.44 |
| views + clean labels, carried headers + sections, both | 0.254 | 0.315 | -0.001 [-0.008, +0.008] | 0.196 / 0.305 | 0.71 / 0.88 | 0.45 |
| views + clean labels, carried headers + sections, quoted run, coverage^0.5 | 0.249 | 0.318 | -0.005 [-0.014, +0.004] | 0.198 / 0.295 | 0.70 / 0.88 | 0.43 |
| views + clean labels, carried headers + sections, quoted run, coverage^1 | 0.251 | 0.315 | -0.003 [-0.012, +0.006] | 0.198 / 0.298 | 0.70 / 0.87 | 0.43 |
| views + clean + plural joined, quoted run | 0.249 | 0.317 | -0.005 [-0.012, +0.001] | 0.193 / 0.300 | 0.71 / 0.90 | 0.43 |
| views + clean + plural joined, any order | 0.250 | 0.315 | -0.004 [-0.013, +0.006] | 0.194 / 0.301 | 0.69 / 0.88 | 0.45 |
| views + clean + plural joined, both | 0.253 | 0.317 | -0.002 [-0.009, +0.006] | 0.193 / 0.306 | 0.71 / 0.88 | 0.44 |
| views + clean + plural joined, quoted run, coverage^0.5 | 0.250 | 0.318 | -0.004 [-0.012, +0.003] | 0.195 / 0.299 | 0.71 / 0.88 | 0.43 |
| views + clean + plural joined, quoted run, coverage^1 | 0.251 | 0.313 | -0.003 [-0.011, +0.005] | 0.196 / 0.300 | 0.71 / 0.86 | 0.42 |
| views + 0.5 x (clean labels, quoted run) | 0.237 | 0.315 | -0.017 [-0.026, -0.008] | 0.179 / 0.289 | 0.69 / 0.86 | 0.39 |
| views + 1.5 x (clean labels, quoted run) | 0.242 | 0.324 | -0.012 [-0.025, +0.000] | 0.184 / 0.295 | 0.71 / 0.90 | 0.41 |
| views + 2 x (clean labels, quoted run) | 0.232 | 0.329 | -0.022 [-0.040, -0.006] | 0.167 / 0.290 | 0.73 / 0.90 | 0.37 |
| full text | 0.196 | 0.291 | -0.058 [-0.081, -0.034] | 0.159 / 0.229 | 0.58 / 0.79 | 0.29 |
| A + full text | 0.248 | 0.322 | -0.006 [-0.015, +0.002] | 0.196 / 0.294 | 0.69 / 0.90 | 0.45 |
| full text, glued words split | 0.196 | 0.294 | -0.058 [-0.081, -0.034] | 0.159 / 0.229 | 0.58 / 0.81 | 0.29 |
| A + full text, glued words split | 0.248 | 0.322 | -0.006 [-0.014, +0.002] | 0.197 / 0.294 | 0.69 / 0.90 | 0.45 |
| full text, plurals joined | 0.184 | 0.296 | -0.070 [-0.095, -0.044] | 0.153 / 0.212 | 0.58 / 0.79 | 0.25 |
| A + full text, plurals joined | 0.247 | 0.325 | -0.007 [-0.016, +0.001] | 0.196 / 0.293 | 0.69 / 0.90 | 0.45 |

#### Word pairs within a window

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| unordered pairs, window 4, up to 1 apart in question | 0.162 | 0.266 | -0.092 [-0.119, -0.063] | 0.124 / 0.196 | 0.53 / 0.79 | 0.25 |
| A + the same | 0.243 | 0.320 | -0.011 [-0.021, -0.002] | 0.189 / 0.292 | 0.71 / 0.88 | 0.41 |
| unordered pairs, window 4, up to 2 apart in question | 0.153 | 0.263 | -0.101 [-0.127, -0.073] | 0.119 / 0.184 | 0.49 / 0.82 | 0.23 |
| A + the same | 0.241 | 0.317 | -0.014 [-0.024, -0.004] | 0.189 / 0.287 | 0.70 / 0.87 | 0.41 |
| unordered pairs, window 8, up to 1 apart in question | 0.163 | 0.257 | -0.092 [-0.118, -0.063] | 0.125 / 0.197 | 0.52 / 0.75 | 0.23 |
| A + the same | 0.246 | 0.320 | -0.008 [-0.018, +0.002] | 0.195 / 0.292 | 0.70 / 0.88 | 0.43 |
| A + half of the same | 0.252 | 0.319 | -0.002 [-0.010, +0.006] | 0.199 / 0.300 | 0.71 / 0.88 | 0.47 |
| unordered pairs, window 8, up to 2 apart in question | 0.156 | 0.273 | -0.098 [-0.124, -0.070] | 0.124 / 0.185 | 0.49 / 0.77 | 0.22 |
| A + the same | 0.243 | 0.314 | -0.012 [-0.023, +0.000] | 0.194 / 0.286 | 0.70 / 0.88 | 0.42 |
| A + half of the same | 0.250 | 0.319 | -0.004 [-0.012, +0.005] | 0.198 / 0.297 | 0.70 / 0.88 | 0.45 |
| unordered pairs, window 16, up to 1 apart in question | 0.164 | 0.263 | -0.090 [-0.116, -0.060] | 0.141 / 0.186 | 0.53 / 0.79 | 0.22 |
| A + the same | 0.252 | 0.320 | -0.002 [-0.013, +0.009] | 0.209 / 0.291 | 0.69 / 0.88 | 0.45 |
| unordered pairs, window 16, up to 2 apart in question | 0.168 | 0.264 | -0.086 [-0.113, -0.058] | 0.146 / 0.189 | 0.52 / 0.75 | 0.25 |
| A + the same | 0.254 | 0.319 | -0.001 [-0.011, +0.010] | 0.211 / 0.292 | 0.70 / 0.88 | 0.46 |

#### Pairs: settings, combinations, leave one out

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| A + pairs within 12, up to 2 apart | 0.251 | 0.319 | -0.003 [-0.015, +0.008] | 0.209 / 0.289 | 0.70 / 0.88 | 0.45 |
| A + pairs within 12, up to 3 apart | 0.250 | 0.318 | -0.004 [-0.015, +0.007] | 0.204 / 0.292 | 0.70 / 0.88 | 0.45 |
| A + pairs within 16, up to 2 apart | 0.254 | 0.319 | -0.001 [-0.011, +0.010] | 0.211 / 0.292 | 0.70 / 0.88 | 0.46 |
| A + pairs within 16, up to 3 apart | 0.253 | 0.318 | -0.001 [-0.011, +0.009] | 0.210 / 0.292 | 0.70 / 0.88 | 0.46 |
| A + pairs within 24, up to 2 apart | 0.255 | 0.318 | +0.001 [-0.010, +0.011] | 0.210 / 0.295 | 0.69 / 0.88 | 0.47 |
| A + pairs within 24, up to 3 apart | 0.253 | 0.318 | -0.001 [-0.012, +0.010] | 0.209 / 0.292 | 0.70 / 0.88 | 0.46 |
| A + pairs within 40, up to 2 apart | 0.255 | 0.320 | +0.001 [-0.010, +0.012] | 0.207 / 0.298 | 0.69 / 0.88 | 0.48 |
| A + pairs within 40, up to 3 apart | 0.255 | 0.316 | +0.001 [-0.009, +0.012] | 0.210 / 0.296 | 0.70 / 0.88 | 0.48 |
| A + 0.5 x pairs within 16, up to 2 apart | 0.253 | 0.319 | -0.001 [-0.010, +0.008] | 0.205 / 0.297 | 0.70 / 0.88 | 0.45 |
| A + 1.5 x pairs within 16, up to 2 apart | 0.250 | 0.313 | -0.004 [-0.016, +0.009] | 0.206 / 0.290 | 0.69 / 0.87 | 0.44 |
| A + 2 x pairs within 16, up to 2 apart | 0.246 | 0.312 | -0.008 [-0.021, +0.005] | 0.201 / 0.286 | 0.69 / 0.87 | 0.42 |
| views + labels both ways + pairs 16/2 | 0.254 | 0.320 | -0.000 [-0.012, +0.011] | 0.210 / 0.293 | 0.69 / 0.90 | 0.45 |
| views + labels both ways + pairs 16/2 + BM25F+ | 0.250 | 0.317 | -0.004 [-0.015, +0.007] | 0.199 / 0.296 | 0.69 / 0.88 | 0.43 |
| views + labels both ways, plurals joined + pairs 16/2 | 0.253 | 0.312 | -0.002 [-0.012, +0.009] | 0.206 / 0.294 | 0.70 / 0.88 | 0.45 |
| views + labels both ways, plurals joined + pairs 16/2 + BM25F+ | 0.251 | 0.311 | -0.004 [-0.015, +0.008] | 0.199 / 0.297 | 0.69 / 0.87 | 0.43 |
| A + pairs 16/2 + BM25F+ | 0.251 | 0.316 | -0.003 [-0.014, +0.008] | 0.202 / 0.295 | 0.69 / 0.87 | 0.45 |
| all five parts without full | 0.259 | 0.319 | +0.005 [-0.004, +0.014] | 0.210 / 0.303 | 0.71 / 0.90 | 0.47 |
| all five parts without rows+textwin | 0.250 | 0.307 | -0.004 [-0.017, +0.008] | 0.207 / 0.289 | 0.69 / 0.87 | 0.45 |
| all five parts without win128/64 | 0.251 | 0.317 | -0.003 [-0.014, +0.008] | 0.205 / 0.291 | 0.70 / 0.88 | 0.45 |
| all five parts without labels | 0.226 | 0.294 | -0.029 [-0.046, -0.009] | 0.193 / 0.255 | 0.62 / 0.81 | 0.38 |
| all five parts without pairs | 0.254 | 0.322 | +0.000 [+0.000, +0.000] | 0.200 / 0.303 | 0.71 / 0.90 | 0.45 |

#### Table cells

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| best cell (row label x column x year) | 0.157 | 0.212 | -0.098 [-0.132, -0.061] | 0.113 / 0.195 | 0.52 / 0.70 | 0.24 |
| views + best cell (row label x column x year) | 0.251 | 0.310 | -0.003 [-0.013, +0.009] | 0.200 / 0.298 | 0.71 / 0.87 | 0.44 |
| A + best cell (row label x column x year) | 0.255 | 0.323 | +0.001 [-0.014, +0.020] | 0.195 / 0.310 | 0.74 / 0.90 | 0.42 |
| sum of matched rows | 0.120 | 0.199 | -0.134 [-0.168, -0.103] | 0.071 / 0.164 | 0.45 / 0.68 | 0.15 |
| views + sum of matched rows | 0.230 | 0.304 | -0.024 [-0.037, -0.011] | 0.185 / 0.271 | 0.65 / 0.84 | 0.39 |
| A + sum of matched rows | 0.248 | 0.321 | -0.006 [-0.019, +0.008] | 0.199 / 0.292 | 0.71 / 0.90 | 0.41 |

#### Question-like expansions

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| expansions, one per cell | 0.166 | 0.238 | -0.088 [-0.119, -0.062] | 0.118 / 0.209 | 0.47 / 0.73 | 0.27 |
| A + expansions, one per cell | 0.247 | 0.320 | -0.008 [-0.018, +0.002] | 0.197 / 0.291 | 0.69 / 0.91 | 0.44 |
| expansions, one per row | 0.148 | 0.230 | -0.107 [-0.139, -0.076] | 0.097 / 0.193 | 0.47 / 0.71 | 0.22 |
| A + expansions, one per row | 0.242 | 0.324 | -0.012 [-0.022, -0.002] | 0.186 / 0.293 | 0.69 / 0.88 | 0.41 |
| expansions, appended to the passage | 0.214 | 0.301 | -0.040 [-0.059, -0.022] | 0.162 / 0.261 | 0.64 / 0.82 | 0.35 |
| A + expansions, appended to the passage | 0.251 | 0.322 | -0.004 [-0.010, +0.002] | 0.199 / 0.297 | 0.69 / 0.90 | 0.45 |

#### Corpus synonyms

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| views + clean labels with synonyms (cos>0.35, 3, x1; 99/285 labels) | 0.248 | 0.320 | -0.006 [-0.015, +0.003] | 0.191 / 0.299 | 0.69 / 0.90 | 0.44 |
| views + clean labels with synonyms (cos>0.35, 3, x0.5; 99/285 labels) | 0.251 | 0.320 | -0.003 [-0.011, +0.005] | 0.196 / 0.301 | 0.70 / 0.90 | 0.45 |
| views + clean labels with synonyms (cos>0.5, 3, x1; 24/285 labels) | 0.250 | 0.320 | -0.004 [-0.012, +0.004] | 0.196 / 0.298 | 0.70 / 0.90 | 0.44 |
| views + clean labels with synonyms (cos>0.5, 3, x0.5; 24/285 labels) | 0.250 | 0.320 | -0.004 [-0.012, +0.004] | 0.196 / 0.298 | 0.70 / 0.90 | 0.44 |
| views + clean labels with synonyms (cos>0.35, 10, x1; 99/285 labels) | 0.246 | 0.318 | -0.008 [-0.017, +0.001] | 0.186 / 0.300 | 0.69 / 0.88 | 0.45 |
| views + clean labels with synonyms (cos>0.35, 10, x0.5; 99/285 labels) | 0.249 | 0.320 | -0.005 [-0.013, +0.002] | 0.192 / 0.300 | 0.70 / 0.90 | 0.44 |

#### Diversity

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| A, diversity 0.1 in the top 10 | 0.255 | 0.322 | +0.001 [-0.003, +0.004] | 0.203 / 0.302 | 0.73 / 0.90 | 0.45 |
| A, diversity 0.2 in the top 10 | 0.253 | 0.322 | -0.001 [-0.007, +0.006] | 0.200 / 0.302 | 0.73 / 0.90 | 0.45 |
| A, diversity 0.4 in the top 10 | 0.251 | 0.322 | -0.003 [-0.013, +0.007] | 0.203 / 0.294 | 0.70 / 0.90 | 0.45 |
| A, reward near-duplicates 0.1 in the top 10 | 0.257 | 0.322 | +0.002 [-0.001, +0.006] | 0.203 / 0.305 | 0.71 / 0.90 | 0.45 |
| A, reward near-duplicates 0.2 in the top 10 | 0.255 | 0.322 | +0.001 [-0.003, +0.006] | 0.200 / 0.305 | 0.71 / 0.90 | 0.45 |

#### Fixed links from the top results

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| A + 0.2 x names, from top 1 | 0.252 | 0.331 | -0.002 [-0.011, +0.007] | 0.204 / 0.295 | 0.71 / 0.90 | 0.43 |
| A + 0.5 x names, from top 1 | 0.244 | 0.336 | -0.010 [-0.022, +0.003] | 0.194 / 0.290 | 0.71 / 0.90 | 0.38 |
| A + 1 x names, from top 1 | 0.238 | 0.354 | -0.016 [-0.031, +0.000] | 0.183 / 0.288 | 0.70 / 0.88 | 0.33 |
| A + 0.2 x all words, from top 1 | 0.251 | 0.324 | -0.004 [-0.014, +0.007] | 0.203 / 0.294 | 0.71 / 0.90 | 0.43 |
| A + 0.5 x all words, from top 1 | 0.236 | 0.327 | -0.018 [-0.032, -0.003] | 0.191 / 0.277 | 0.70 / 0.90 | 0.34 |
| A + 1 x all words, from top 1 | 0.216 | 0.333 | -0.038 [-0.056, -0.019] | 0.178 / 0.251 | 0.70 / 0.87 | 0.23 |
| A + 0.2 x word pairs, from top 1 | 0.254 | 0.328 | -0.000 [-0.009, +0.010] | 0.204 / 0.299 | 0.71 / 0.90 | 0.44 |
| A + 0.5 x word pairs, from top 1 | 0.236 | 0.329 | -0.018 [-0.032, -0.003] | 0.189 / 0.279 | 0.70 / 0.90 | 0.35 |
| A + 1 x word pairs, from top 1 | 0.226 | 0.331 | -0.028 [-0.045, -0.010] | 0.186 / 0.263 | 0.69 / 0.90 | 0.27 |
| A + 0.2 x amounts, from top 1 | 0.254 | 0.322 | +0.000 [-0.005, +0.006] | 0.196 / 0.307 | 0.71 / 0.90 | 0.45 |
| A + 0.5 x amounts, from top 1 | 0.245 | 0.322 | -0.009 [-0.020, +0.002] | 0.191 / 0.294 | 0.70 / 0.90 | 0.40 |
| A + 1 x amounts, from top 1 | 0.244 | 0.323 | -0.011 [-0.022, +0.002] | 0.190 / 0.292 | 0.70 / 0.88 | 0.40 |
| A + 0.2 x names + pairs, from top 1 | 0.252 | 0.331 | -0.002 [-0.012, +0.008] | 0.201 / 0.299 | 0.71 / 0.90 | 0.44 |
| A + 0.5 x names + pairs, from top 1 | 0.239 | 0.333 | -0.015 [-0.029, -0.001] | 0.189 / 0.284 | 0.70 / 0.90 | 0.35 |
| A + 1 x names + pairs, from top 1 | 0.231 | 0.353 | -0.023 [-0.040, -0.006] | 0.183 / 0.274 | 0.70 / 0.88 | 0.29 |
| A + 0.2 x layout and marks (style), from top 1 | 0.255 | 0.322 | +0.000 [-0.007, +0.009] | 0.203 / 0.301 | 0.71 / 0.90 | 0.45 |
| A + 0.5 x layout and marks (style), from top 1 | 0.240 | 0.316 | -0.014 [-0.027, -0.002] | 0.187 / 0.287 | 0.70 / 0.90 | 0.37 |
| A + 1 x layout and marks (style), from top 1 | 0.226 | 0.319 | -0.029 [-0.044, -0.011] | 0.180 / 0.267 | 0.70 / 0.91 | 0.30 |
| A + 0.2 x names, from top 3 | 0.256 | 0.331 | +0.002 [-0.003, +0.008] | 0.202 / 0.304 | 0.71 / 0.90 | 0.46 |
| A + 0.5 x names, from top 3 | 0.259 | 0.335 | +0.005 [-0.003, +0.014] | 0.208 / 0.305 | 0.73 / 0.88 | 0.45 |
| A + 1 x names, from top 3 | 0.260 | 0.356 | +0.006 [-0.008, +0.021] | 0.204 / 0.310 | 0.71 / 0.88 | 0.45 |
| A + 0.2 x all words, from top 3 | 0.252 | 0.327 | -0.002 [-0.007, +0.002] | 0.202 / 0.296 | 0.73 / 0.90 | 0.44 |
| A + 0.5 x all words, from top 3 | 0.251 | 0.330 | -0.004 [-0.012, +0.005] | 0.202 / 0.294 | 0.71 / 0.90 | 0.43 |
| A + 1 x all words, from top 3 | 0.244 | 0.335 | -0.010 [-0.023, +0.002] | 0.202 / 0.282 | 0.71 / 0.87 | 0.39 |
| A + 0.2 x word pairs, from top 3 | 0.252 | 0.331 | -0.002 [-0.008, +0.003] | 0.203 / 0.296 | 0.73 / 0.90 | 0.44 |
| A + 0.5 x word pairs, from top 3 | 0.248 | 0.333 | -0.006 [-0.016, +0.003] | 0.200 / 0.290 | 0.71 / 0.90 | 0.42 |
| A + 1 x word pairs, from top 3 | 0.244 | 0.336 | -0.010 [-0.022, +0.003] | 0.195 / 0.288 | 0.73 / 0.90 | 0.38 |
| A + 0.2 x amounts, from top 3 | 0.255 | 0.324 | +0.001 [-0.006, +0.007] | 0.203 / 0.301 | 0.73 / 0.90 | 0.45 |
| A + 0.5 x amounts, from top 3 | 0.256 | 0.324 | +0.002 [-0.008, +0.012] | 0.207 / 0.300 | 0.71 / 0.90 | 0.45 |
| A + 1 x amounts, from top 3 | 0.253 | 0.326 | -0.001 [-0.013, +0.011] | 0.204 / 0.297 | 0.73 / 0.88 | 0.42 |
| A + 0.2 x names + pairs, from top 3 | 0.253 | 0.331 | -0.001 [-0.007, +0.006] | 0.201 / 0.300 | 0.73 / 0.90 | 0.44 |
| A + 0.5 x names + pairs, from top 3 | 0.253 | 0.333 | -0.001 [-0.011, +0.009] | 0.206 / 0.295 | 0.71 / 0.90 | 0.43 |
| A + 1 x names + pairs, from top 3 | 0.253 | 0.355 | -0.001 [-0.013, +0.013] | 0.203 / 0.299 | 0.71 / 0.87 | 0.42 |
| A + 0.2 x layout and marks (style), from top 3 | 0.254 | 0.322 | -0.000 [-0.002, +0.001] | 0.200 / 0.302 | 0.71 / 0.90 | 0.45 |
| A + 0.5 x layout and marks (style), from top 3 | 0.251 | 0.325 | -0.004 [-0.009, +0.002] | 0.199 / 0.297 | 0.70 / 0.90 | 0.44 |
| A + 1 x layout and marks (style), from top 3 | 0.238 | 0.326 | -0.016 [-0.027, -0.005] | 0.196 / 0.276 | 0.69 / 0.90 | 0.39 |
| A + 0.5 x (names + pairs, from top 1) x how far the top result leads | 0.254 | 0.333 | +0.000 [-0.002, +0.003] | 0.198 / 0.305 | 0.71 / 0.90 | 0.45 |
| A + 1 x (names + pairs, from top 1) x how far the top result leads | 0.241 | 0.339 | -0.014 [-0.026, -0.001] | 0.185 / 0.291 | 0.70 / 0.90 | 0.34 |
| A + 2 x (names + pairs, from top 1) x how far the top result leads | 0.226 | 0.362 | -0.029 [-0.044, -0.012] | 0.178 / 0.269 | 0.69 / 0.90 | 0.25 |

#### Learned mix, out of fold

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| logistic, no links, seed 0, out of fold | 0.261 | 0.321 | +0.007 [-0.006, +0.020] | 0.216 / 0.302 | 0.73 / 0.87 | 0.46 |
| logistic, no links, seed 1, out of fold | 0.257 | 0.321 | +0.003 [-0.010, +0.016] | 0.208 / 0.301 | 0.71 / 0.90 | 0.45 |
| logistic, no links, seed 2, out of fold | 0.262 | 0.322 | +0.008 [-0.006, +0.021] | 0.214 / 0.305 | 0.73 / 0.88 | 0.47 |
| logistic, no links, mean of 3 splits, out of fold | 0.259 | 0.323 | +0.005 [-0.008, +0.018] | 0.212 / 0.301 | 0.71 / 0.90 | 0.46 |
| A + logistic, no links, out of fold | 0.259 | 0.321 | +0.005 [-0.007, +0.016] | 0.211 / 0.302 | 0.71 / 0.90 | 0.45 |
| boosted trees, no links, seed 0, out of fold | 0.189 | 0.269 | -0.066 [-0.092, -0.038] | 0.170 / 0.205 | 0.56 / 0.70 | 0.25 |
| boosted trees, no links, seed 1, out of fold | 0.210 | 0.284 | -0.045 [-0.067, -0.022] | 0.164 / 0.250 | 0.65 / 0.83 | 0.35 |
| boosted trees, no links, seed 2, out of fold | 0.207 | 0.261 | -0.047 [-0.076, -0.018] | 0.158 / 0.250 | 0.58 / 0.70 | 0.34 |
| boosted trees, no links, mean of 3 splits, out of fold | 0.180 | 0.264 | -0.075 [-0.107, -0.042] | 0.146 / 0.210 | 0.55 / 0.66 | 0.27 |
| A + boosted trees, no links, out of fold | 0.215 | 0.322 | -0.039 [-0.062, -0.015] | 0.176 / 0.250 | 0.69 / 0.90 | 0.27 |
| logistic, all, seed 0, out of fold | 0.261 | 0.329 | +0.007 [-0.005, +0.019] | 0.208 / 0.309 | 0.75 / 0.87 | 0.46 |
| logistic, all, seed 1, out of fold | 0.258 | 0.331 | +0.004 [-0.007, +0.016] | 0.205 / 0.306 | 0.75 / 0.88 | 0.45 |
| logistic, all, seed 2, out of fold | 0.256 | 0.329 | +0.002 [-0.010, +0.014] | 0.201 / 0.306 | 0.75 / 0.87 | 0.44 |
| logistic, all, mean of 3 splits, out of fold | 0.258 | 0.328 | +0.004 [-0.008, +0.015] | 0.205 / 0.306 | 0.74 / 0.87 | 0.45 |
| A + logistic, all, out of fold | 0.258 | 0.321 | +0.004 [-0.005, +0.014] | 0.207 / 0.305 | 0.73 / 0.90 | 0.46 |
| boosted trees, all, seed 0, out of fold | 0.143 | 0.245 | -0.111 [-0.146, -0.077] | 0.124 / 0.160 | 0.39 / 0.53 | 0.21 |
| boosted trees, all, seed 1, out of fold | 0.208 | 0.292 | -0.047 [-0.074, -0.020] | 0.156 / 0.253 | 0.58 / 0.73 | 0.36 |
| boosted trees, all, seed 2, out of fold | 0.207 | 0.306 | -0.048 [-0.075, -0.023] | 0.168 / 0.241 | 0.57 / 0.73 | 0.37 |
| boosted trees, all, mean of 3 splits, out of fold | 0.139 | 0.269 | -0.115 [-0.152, -0.079] | 0.120 / 0.157 | 0.39 / 0.53 | 0.18 |
| A + boosted trees, all, out of fold | 0.195 | 0.333 | -0.060 [-0.083, -0.038] | 0.154 / 0.231 | 0.70 / 0.90 | 0.19 |

#### Pairs setup, variants

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| best: rows + windows + table labels with year + pairs within 16 words | 0.259 | 0.319 | +0.005 [-0.004, +0.014] | 0.210 / 0.303 | 0.71 / 0.90 | 0.47 |
| best, labels in both ways | 0.257 | 0.322 | +0.003 [-0.008, +0.015] | 0.204 / 0.305 | 0.70 / 0.91 | 0.47 |
| best, pairs within 24 | 0.259 | 0.319 | +0.004 [-0.004, +0.013] | 0.209 / 0.303 | 0.71 / 0.90 | 0.47 |
| best, pairs within 40 | 0.261 | 0.320 | +0.007 [-0.002, +0.017] | 0.209 / 0.308 | 0.70 / 0.88 | 0.49 |
| best, pairs x0.5 | 0.258 | 0.317 | +0.004 [-0.005, +0.013] | 0.204 / 0.306 | 0.71 / 0.88 | 0.46 |
| best, pairs x1.5 | 0.255 | 0.312 | +0.000 [-0.010, +0.012] | 0.207 / 0.297 | 0.70 / 0.88 | 0.46 |
| best + 0.5 x names from the top 3 | 0.255 | 0.335 | +0.001 [-0.012, +0.014] | 0.207 / 0.299 | 0.70 / 0.90 | 0.45 |
| best + 1 x names from the top 3 | 0.253 | 0.360 | -0.002 [-0.016, +0.014] | 0.200 / 0.300 | 0.70 / 0.90 | 0.44 |

#### Sibling step, first version (out of fold)

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| best: rows + windows + table labels with year + pairs within 16 words | 0.259 | 0.319 | +0.005 [-0.004, +0.014] | 0.210 / 0.303 | 0.71 / 0.90 | 0.47 |
| P(question) with siblings of top 1, x0.5, split 0, out of fold | 0.275 | 0.379 | +0.021 [+0.008, +0.036] | 0.212 / 0.332 | 0.69 / 0.86 | 0.47 |
| P(question) with siblings of top 1, x1, split 0, out of fold | 0.275 | 0.385 | +0.020 [+0.005, +0.037] | 0.209 / 0.333 | 0.68 / 0.84 | 0.47 |
| P(question) with siblings of top 3, x0.5, split 0, out of fold | 0.276 | 0.386 | +0.021 [+0.007, +0.037] | 0.212 / 0.333 | 0.69 / 0.87 | 0.47 |
| P(question) with siblings of top 3, x1, split 0, out of fold | 0.275 | 0.390 | +0.021 [+0.006, +0.037] | 0.210 / 0.334 | 0.68 / 0.86 | 0.47 |
| P(question) with siblings of top 5, x0.5, split 0, out of fold | 0.276 | 0.386 | +0.022 [+0.007, +0.037] | 0.212 / 0.333 | 0.69 / 0.87 | 0.47 |
| P(question) with siblings of top 5, x1, split 0, out of fold | 0.273 | 0.391 | +0.019 [+0.003, +0.035] | 0.205 / 0.334 | 0.68 / 0.86 | 0.47 |
| P(question) alone, split 0, out of fold | 0.260 | 0.317 | +0.006 [-0.002, +0.014] | 0.209 / 0.306 | 0.71 / 0.88 | 0.47 |
| P(question) with siblings of top 1, x0.5, split 1, out of fold | 0.275 | 0.382 | +0.021 [+0.007, +0.036] | 0.210 / 0.333 | 0.69 / 0.87 | 0.47 |
| P(question) with siblings of top 1, x1, split 1, out of fold | 0.275 | 0.395 | +0.021 [+0.005, +0.037] | 0.210 / 0.333 | 0.68 / 0.86 | 0.47 |
| P(question) with siblings of top 3, x0.5, split 1, out of fold | 0.274 | 0.384 | +0.020 [+0.005, +0.035] | 0.209 / 0.333 | 0.69 / 0.88 | 0.47 |
| P(question) with siblings of top 3, x1, split 1, out of fold | 0.275 | 0.395 | +0.021 [+0.005, +0.037] | 0.211 / 0.333 | 0.68 / 0.86 | 0.47 |
| P(question) with siblings of top 5, x0.5, split 1, out of fold | 0.273 | 0.390 | +0.019 [+0.005, +0.034] | 0.208 / 0.332 | 0.69 / 0.90 | 0.47 |
| P(question) with siblings of top 5, x1, split 1, out of fold | 0.272 | 0.400 | +0.018 [+0.002, +0.035] | 0.207 / 0.330 | 0.68 / 0.87 | 0.47 |
| P(question) alone, split 1, out of fold | 0.260 | 0.317 | +0.006 [-0.002, +0.014] | 0.209 / 0.306 | 0.71 / 0.88 | 0.47 |

#### Sibling step, second version: models, splits, control, one feature left out (out of fold)

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| best without labels (r2_data_best) | 0.259 | 0.319 | +0.005 [-0.004, +0.014] | 0.210 / 0.303 | 0.71 / 0.90 | 0.47 |
| siblings of top 1, logistic, split 0 | 0.276 | 0.370 | +0.022 [+0.007, +0.038] | 0.217 / 0.329 | 0.69 / 0.82 | 0.47 |
| siblings of top 3, logistic, split 0 | 0.274 | 0.373 | +0.020 [+0.004, +0.036] | 0.214 / 0.328 | 0.69 / 0.82 | 0.47 |
| siblings of top 5, logistic, split 0 | 0.276 | 0.375 | +0.021 [+0.006, +0.037] | 0.215 / 0.330 | 0.69 / 0.82 | 0.47 |
| siblings of top 1, trees, split 0 | 0.273 | 0.401 | +0.019 [+0.004, +0.035] | 0.215 / 0.325 | 0.68 / 0.86 | 0.47 |
| siblings of top 3, trees, split 0 | 0.272 | 0.406 | +0.018 [+0.003, +0.035] | 0.213 / 0.325 | 0.66 / 0.86 | 0.47 |
| siblings of top 5, trees, split 0 | 0.271 | 0.406 | +0.017 [+0.001, +0.035] | 0.211 / 0.325 | 0.66 / 0.86 | 0.47 |
| siblings of top 1, both, split 0 | 0.279 | 0.395 | +0.025 [+0.009, +0.042] | 0.216 / 0.335 | 0.70 / 0.84 | 0.47 |
| siblings of top 3, both, split 0 | 0.277 | 0.396 | +0.022 [+0.006, +0.039] | 0.212 / 0.334 | 0.69 / 0.84 | 0.47 |
| siblings of top 5, both, split 0 | 0.277 | 0.395 | +0.023 [+0.007, +0.040] | 0.213 / 0.334 | 0.69 / 0.84 | 0.47 |
| siblings of top 3, logistic, split 1 | 0.277 | 0.374 | +0.023 [+0.008, +0.039] | 0.217 / 0.332 | 0.69 / 0.82 | 0.47 |
| siblings of top 3, trees, split 1 | 0.268 | 0.397 | +0.014 [-0.002, +0.032] | 0.206 / 0.324 | 0.68 / 0.86 | 0.47 |
| siblings of top 3, both, split 1 | 0.276 | 0.395 | +0.022 [+0.006, +0.040] | 0.213 / 0.333 | 0.69 / 0.84 | 0.47 |
| siblings of top 3, logistic, split 2 | 0.281 | 0.371 | +0.026 [+0.011, +0.043] | 0.222 / 0.334 | 0.69 / 0.81 | 0.47 |
| siblings of top 3, trees, split 2 | 0.264 | 0.403 | +0.010 [-0.006, +0.026] | 0.206 / 0.316 | 0.68 / 0.86 | 0.47 |
| siblings of top 3, both, split 2 | 0.281 | 0.389 | +0.026 [+0.010, +0.044] | 0.219 / 0.336 | 0.69 / 0.84 | 0.47 |
| siblings of top 3, logistic, mean of 3 splits | 0.278 | 0.375 | +0.024 [+0.008, +0.041] | 0.219 / 0.332 | 0.69 / 0.82 | 0.47 |
| siblings of top 3, trees, mean of 3 splits | 0.271 | 0.407 | +0.016 [+0.001, +0.033] | 0.213 / 0.322 | 0.66 / 0.86 | 0.47 |
| siblings of top 3, both, mean of 3 splits | 0.281 | 0.393 | +0.027 [+0.011, +0.044] | 0.220 / 0.336 | 0.69 / 0.84 | 0.47 |
| control: anchors drawn at random | 0.243 | 0.275 | -0.011 [-0.022, +0.001] | 0.194 / 0.287 | 0.65 / 0.79 | 0.47 |
| logistic, split 0, without names | 0.275 | 0.374 | +0.021 [+0.006, +0.037] | 0.215 / 0.330 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without rare names | 0.281 | 0.372 | +0.026 [+0.011, +0.043] | 0.224 / 0.332 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without words | 0.277 | 0.372 | +0.023 [+0.008, +0.039] | 0.217 / 0.331 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without rare words | 0.277 | 0.368 | +0.023 [+0.009, +0.038] | 0.223 / 0.326 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without word pairs | 0.274 | 0.373 | +0.020 [+0.004, +0.036] | 0.216 / 0.326 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without amounts | 0.276 | 0.373 | +0.022 [+0.006, +0.038] | 0.215 / 0.330 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without years | 0.274 | 0.383 | +0.020 [+0.005, +0.035] | 0.213 / 0.328 | 0.69 / 0.83 | 0.47 |
| logistic, split 0, without marks | 0.274 | 0.369 | +0.020 [+0.005, +0.036] | 0.214 / 0.329 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without first line | 0.275 | 0.372 | +0.021 [+0.005, +0.037] | 0.215 / 0.328 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without topics | 0.275 | 0.372 | +0.021 [+0.005, +0.038] | 0.216 / 0.328 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without last year apart | 0.278 | 0.374 | +0.023 [+0.008, +0.040] | 0.222 / 0.327 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without main year apart | 0.276 | 0.369 | +0.021 [+0.006, +0.037] | 0.214 / 0.330 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without no year | 0.276 | 0.373 | +0.022 [+0.007, +0.038] | 0.217 / 0.330 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without other has table | 0.275 | 0.374 | +0.020 [+0.005, +0.036] | 0.214 / 0.329 | 0.69 / 0.82 | 0.47 |
| logistic, split 0, without other's length | 0.275 | 0.371 | +0.021 [+0.005, +0.036] | 0.216 / 0.328 | 0.69 / 0.82 | 0.47 |

#### Sibling step, final

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| best without labels (r2_data_best) | 0.259 | 0.319 | +0.005 [-0.004, +0.014] | 0.210 / 0.303 | 0.71 / 0.90 | 0.47 |
| best + sibling step (sibling_scores), out of fold | 0.281 | 0.393 | +0.027 [+0.011, +0.044] | 0.220 / 0.336 | 0.69 / 0.84 | 0.47 |

### ConvFinQA dev (63)

#### Priors

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| A + -0.1 x length | 0.736 | 0.952 | +0.014 [-0.005, +0.036] | 0.712 / 0.827 | 1.00 / 1.00 | 0.54 |
| A + 0.1 x length | 0.707 | 0.952 | -0.015 [-0.032, -0.001] | 0.677 / 0.823 | 1.00 / 1.00 | 0.49 |
| A + 0.2 x length | 0.699 | 0.952 | -0.023 [-0.048, -0.002] | 0.666 / 0.823 | 1.00 / 1.00 | 0.48 |
| A + -0.1 x has a table | 0.722 | 0.952 | +0.000 [+0.000, +0.000] | 0.694 / 0.827 | 1.00 / 1.00 | 0.51 |
| A + 0.1 x has a table | 0.722 | 0.952 | +0.000 [+0.000, +0.000] | 0.694 / 0.827 | 1.00 / 1.00 | 0.51 |
| A + 0.2 x has a table | 0.722 | 0.952 | +0.000 [+0.000, +0.000] | 0.694 / 0.827 | 1.00 / 1.00 | 0.51 |
| A + -0.1 x number of tables | 0.722 | 0.952 | +0.000 [+0.000, +0.001] | 0.695 / 0.827 | 1.00 / 1.00 | 0.51 |
| A + 0.1 x number of tables | 0.720 | 0.952 | -0.001 [-0.003, +0.000] | 0.693 / 0.824 | 1.00 / 1.00 | 0.51 |
| A + 0.2 x number of tables | 0.694 | 0.952 | -0.028 [-0.049, -0.010] | 0.662 / 0.818 | 1.00 / 1.00 | 0.48 |
| A + -0.1 x count of numbers | 0.717 | 0.952 | -0.005 [-0.028, +0.017] | 0.690 / 0.817 | 1.00 / 1.00 | 0.51 |
| A + 0.1 x count of numbers | 0.710 | 0.952 | -0.012 [-0.031, +0.004] | 0.686 / 0.804 | 1.00 / 1.00 | 0.49 |
| A + 0.2 x count of numbers | 0.712 | 0.952 | -0.010 [-0.042, +0.021] | 0.688 / 0.804 | 1.00 / 1.00 | 0.51 |
| A + 0.3 x has a table, when the question says 'table' | 0.722 | 0.952 | +0.000 [+0.000, +0.000] | 0.694 / 0.827 | 1.00 / 1.00 | 0.51 |
| A - 0.25 x mean score over the other questions | 0.726 | 0.952 | +0.004 [-0.008, +0.019] | 0.700 / 0.827 | 1.00 / 1.00 | 0.51 |
| A - 0.5 x mean score over the other questions | 0.717 | 0.952 | -0.005 [-0.024, +0.012] | 0.690 / 0.817 | 1.00 / 1.00 | 0.49 |
| A - 1 x mean score over the other questions | 0.724 | 0.952 | +0.002 [-0.020, +0.024] | 0.699 / 0.817 | 1.00 / 1.00 | 0.51 |

#### Fields (BM25F, BM25+)

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| BM25F raw labels, equal | 0.642 | 0.952 | -0.080 [-0.136, -0.025] | 0.605 / 0.784 | 0.92 / 1.00 | 0.41 |
| BM25F raw labels, label=2 | 0.653 | 0.952 | -0.068 [-0.123, -0.018] | 0.626 / 0.760 | 0.92 / 1.00 | 0.46 |
| BM25F raw labels, label=4 | 0.671 | 0.952 | -0.051 [-0.105, +0.001] | 0.649 / 0.757 | 0.92 / 1.00 | 0.51 |
| BM25F raw labels, header=2 | 0.650 | 0.952 | -0.072 [-0.127, -0.015] | 0.615 / 0.784 | 0.92 / 1.00 | 0.43 |
| BM25F raw labels, caption=1 | 0.642 | 0.952 | -0.080 [-0.136, -0.025] | 0.605 / 0.784 | 0.92 / 1.00 | 0.41 |
| BM25F raw labels, number=0.5 | 0.642 | 0.952 | -0.080 [-0.136, -0.025] | 0.605 / 0.784 | 0.92 / 1.00 | 0.41 |
| BM25F raw labels, body=0.5 | 0.639 | 0.952 | -0.083 [-0.136, -0.028] | 0.612 / 0.744 | 0.92 / 1.00 | 0.44 |
| BM25F clean, carried headers, equal | 0.642 | 0.952 | -0.080 [-0.136, -0.025] | 0.605 / 0.784 | 0.92 / 1.00 | 0.41 |
| BM25F clean, carried headers, label=2 | 0.653 | 0.952 | -0.068 [-0.123, -0.018] | 0.626 / 0.760 | 0.92 / 1.00 | 0.46 |
| BM25F clean, carried headers, label=4 | 0.671 | 0.952 | -0.051 [-0.105, +0.001] | 0.649 / 0.757 | 0.92 / 1.00 | 0.51 |
| BM25F clean, carried headers, header=2 | 0.650 | 0.952 | -0.072 [-0.127, -0.015] | 0.615 / 0.784 | 0.92 / 1.00 | 0.43 |
| BM25F clean, carried headers, caption=1 | 0.642 | 0.952 | -0.080 [-0.136, -0.025] | 0.605 / 0.784 | 0.92 / 1.00 | 0.41 |
| BM25F clean, carried headers, number=0.5 | 0.642 | 0.952 | -0.080 [-0.136, -0.025] | 0.605 / 0.784 | 0.92 / 1.00 | 0.41 |
| BM25F clean, carried headers, body=0.5 | 0.639 | 0.952 | -0.083 [-0.136, -0.028] | 0.612 / 0.744 | 0.92 / 1.00 | 0.44 |
| BM25F label3 header2 caption1 | 0.666 | 0.952 | -0.056 [-0.105, -0.007] | 0.642 / 0.760 | 0.92 / 1.00 | 0.48 |
| BM25F .. b label/header 0.3 | 0.664 | 0.952 | -0.058 [-0.107, -0.007] | 0.639 / 0.757 | 0.92 / 1.00 | 0.48 |
| BM25F .. b body 0.9 | 0.658 | 0.952 | -0.063 [-0.114, -0.014] | 0.632 / 0.760 | 0.92 / 1.00 | 0.46 |
| BM25F .. k1=0.8 | 0.683 | 0.952 | -0.039 [-0.095, +0.014] | 0.665 / 0.752 | 0.92 / 1.00 | 0.49 |
| BM25F .. k1=3 | 0.644 | 0.952 | -0.078 [-0.131, -0.027] | 0.618 / 0.741 | 0.92 / 1.00 | 0.46 |
| BM25F+ delta=1 | 0.683 | 0.952 | -0.039 [-0.095, +0.015] | 0.665 / 0.752 | 0.92 / 1.00 | 0.49 |
| BM25F+ delta=0.5 | 0.673 | 0.952 | -0.048 [-0.103, +0.003] | 0.653 / 0.752 | 0.92 / 1.00 | 0.48 |
| A + BM25F | 0.729 | 0.952 | +0.007 [-0.015, +0.034] | 0.705 / 0.822 | 1.00 / 1.00 | 0.54 |
| A + BM25F+ (delta 1) | 0.732 | 0.952 | +0.010 [-0.011, +0.037] | 0.709 / 0.820 | 1.00 / 1.00 | 0.54 |

#### Labels and cleaning

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| views + round-1 cells, quoted run | 0.718 | 0.952 | -0.004 [-0.017, +0.006] | 0.690 / 0.827 | 1.00 / 1.00 | 0.49 |
| views + round-1 cells, any order | 0.738 | 0.952 | +0.016 [-0.011, +0.052] | 0.720 / 0.808 | 1.00 / 1.00 | 0.52 |
| views + round-1 cells, both | 0.737 | 0.952 | +0.015 [-0.011, +0.047] | 0.717 / 0.814 | 1.00 / 1.00 | 0.52 |
| views + round-1 cells, quoted run, coverage^0.5 | 0.724 | 0.952 | +0.002 [-0.015, +0.023] | 0.697 / 0.827 | 1.00 / 1.00 | 0.51 |
| views + round-1 cells, quoted run, coverage^1 | 0.712 | 0.952 | -0.010 [-0.034, +0.015] | 0.682 / 0.827 | 1.00 / 1.00 | 0.48 |
| views + clean labels, carried headers + sections, quoted run | 0.718 | 0.952 | -0.004 [-0.017, +0.006] | 0.690 / 0.827 | 1.00 / 1.00 | 0.49 |
| views + clean labels, carried headers + sections, any order | 0.738 | 0.952 | +0.016 [-0.011, +0.052] | 0.720 / 0.808 | 1.00 / 1.00 | 0.52 |
| views + clean labels, carried headers + sections, both | 0.737 | 0.952 | +0.015 [-0.011, +0.047] | 0.717 / 0.814 | 1.00 / 1.00 | 0.52 |
| views + clean labels, carried headers + sections, quoted run, coverage^0.5 | 0.724 | 0.952 | +0.002 [-0.015, +0.023] | 0.697 / 0.827 | 1.00 / 1.00 | 0.51 |
| views + clean labels, carried headers + sections, quoted run, coverage^1 | 0.712 | 0.952 | -0.010 [-0.034, +0.015] | 0.682 / 0.827 | 1.00 / 1.00 | 0.48 |
| views + clean + plural joined, quoted run | 0.722 | 0.968 | +0.001 [-0.015, +0.015] | 0.695 / 0.827 | 1.00 / 1.00 | 0.49 |
| views + clean + plural joined, any order | 0.743 | 0.968 | +0.021 [-0.008, +0.057] | 0.725 / 0.812 | 1.00 / 1.00 | 0.52 |
| views + clean + plural joined, both | 0.742 | 0.968 | +0.020 [-0.007, +0.054] | 0.722 / 0.817 | 1.00 / 1.00 | 0.52 |
| views + clean + plural joined, quoted run, coverage^0.5 | 0.729 | 0.968 | +0.007 [-0.013, +0.029] | 0.703 / 0.827 | 1.00 / 1.00 | 0.51 |
| views + clean + plural joined, quoted run, coverage^1 | 0.717 | 0.968 | -0.005 [-0.031, +0.020] | 0.688 / 0.827 | 1.00 / 1.00 | 0.48 |
| views + 0.5 x (clean labels, quoted run) | 0.713 | 0.952 | -0.008 [-0.041, +0.024] | 0.692 / 0.794 | 0.92 / 1.00 | 0.49 |
| views + 1.5 x (clean labels, quoted run) | 0.712 | 0.968 | -0.010 [-0.042, +0.022] | 0.692 / 0.788 | 1.00 / 1.00 | 0.46 |
| views + 2 x (clean labels, quoted run) | 0.702 | 0.968 | -0.020 [-0.062, +0.019] | 0.687 / 0.758 | 0.92 / 1.00 | 0.46 |
| full text | 0.647 | 0.952 | -0.074 [-0.131, -0.020] | 0.615 / 0.771 | 0.92 / 1.00 | 0.44 |
| A + full text | 0.730 | 0.952 | +0.009 [-0.013, +0.034] | 0.707 / 0.822 | 1.00 / 1.00 | 0.54 |
| full text, glued words split | 0.647 | 0.952 | -0.075 [-0.132, -0.021] | 0.615 / 0.771 | 0.92 / 1.00 | 0.44 |
| A + full text, glued words split | 0.730 | 0.952 | +0.009 [-0.013, +0.034] | 0.707 / 0.822 | 1.00 / 1.00 | 0.54 |
| full text, plurals joined | 0.627 | 0.968 | -0.094 [-0.156, -0.037] | 0.591 / 0.766 | 0.92 / 1.00 | 0.41 |
| A + full text, plurals joined | 0.735 | 0.968 | +0.013 [-0.010, +0.040] | 0.713 / 0.818 | 1.00 / 1.00 | 0.54 |

#### Word pairs within a window

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| unordered pairs, window 4, up to 1 apart in question | 0.677 | 0.952 | -0.045 [-0.135, +0.045] | 0.667 / 0.714 | 0.85 / 1.00 | 0.52 |
| A + the same | 0.736 | 0.952 | +0.014 [-0.017, +0.049] | 0.714 / 0.818 | 1.00 / 1.00 | 0.56 |
| unordered pairs, window 4, up to 2 apart in question | 0.632 | 0.937 | -0.089 [-0.188, +0.005] | 0.627 / 0.655 | 0.85 / 1.00 | 0.48 |
| A + the same | 0.749 | 0.952 | +0.027 [-0.009, +0.066] | 0.731 / 0.816 | 1.00 / 1.00 | 0.59 |
| unordered pairs, window 8, up to 1 apart in question | 0.624 | 0.937 | -0.098 [-0.178, -0.019] | 0.598 / 0.727 | 0.92 / 1.00 | 0.40 |
| A + the same | 0.729 | 0.952 | +0.007 [-0.026, +0.042] | 0.706 / 0.815 | 1.00 / 1.00 | 0.52 |
| A + half of the same | 0.735 | 0.952 | +0.013 [-0.011, +0.040] | 0.712 / 0.822 | 1.00 / 1.00 | 0.52 |
| unordered pairs, window 8, up to 2 apart in question | 0.611 | 0.937 | -0.111 [-0.205, -0.023] | 0.577 / 0.739 | 0.92 / 1.00 | 0.40 |
| A + the same | 0.735 | 0.952 | +0.014 [-0.018, +0.052] | 0.715 / 0.814 | 1.00 / 1.00 | 0.54 |
| A + half of the same | 0.740 | 0.952 | +0.019 [-0.002, +0.045] | 0.720 / 0.820 | 1.00 / 1.00 | 0.54 |
| unordered pairs, window 16, up to 1 apart in question | 0.654 | 0.937 | -0.068 [-0.156, +0.009] | 0.625 / 0.765 | 0.92 / 1.00 | 0.49 |
| A + the same | 0.741 | 0.952 | +0.019 [-0.013, +0.052] | 0.714 / 0.841 | 1.00 / 1.00 | 0.56 |
| unordered pairs, window 16, up to 2 apart in question | 0.662 | 0.937 | -0.060 [-0.136, +0.012] | 0.645 / 0.724 | 0.92 / 1.00 | 0.46 |
| A + the same | 0.763 | 0.952 | +0.041 [+0.010, +0.077] | 0.749 / 0.817 | 1.00 / 1.00 | 0.60 |

#### Pairs: settings, combinations, leave one out

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| A + pairs within 12, up to 2 apart | 0.735 | 0.952 | +0.013 [-0.008, +0.041] | 0.714 / 0.817 | 1.00 / 1.00 | 0.54 |
| A + pairs within 12, up to 3 apart | 0.752 | 0.952 | +0.030 [+0.002, +0.065] | 0.735 / 0.817 | 1.00 / 1.00 | 0.56 |
| A + pairs within 16, up to 2 apart | 0.763 | 0.952 | +0.041 [+0.010, +0.077] | 0.749 / 0.817 | 1.00 / 1.00 | 0.60 |
| A + pairs within 16, up to 3 apart | 0.763 | 0.952 | +0.041 [+0.010, +0.078] | 0.749 / 0.817 | 1.00 / 1.00 | 0.60 |
| A + pairs within 24, up to 2 apart | 0.742 | 0.952 | +0.021 [-0.009, +0.053] | 0.723 / 0.818 | 1.00 / 1.00 | 0.54 |
| A + pairs within 24, up to 3 apart | 0.739 | 0.952 | +0.018 [-0.017, +0.053] | 0.719 / 0.817 | 1.00 / 1.00 | 0.52 |
| A + pairs within 40, up to 2 apart | 0.740 | 0.952 | +0.018 [-0.011, +0.050] | 0.720 / 0.815 | 1.00 / 1.00 | 0.56 |
| A + pairs within 40, up to 3 apart | 0.751 | 0.952 | +0.030 [-0.003, +0.066] | 0.735 / 0.815 | 1.00 / 1.00 | 0.57 |
| A + 0.5 x pairs within 16, up to 2 apart | 0.760 | 0.952 | +0.038 [+0.010, +0.071] | 0.743 / 0.822 | 1.00 / 1.00 | 0.59 |
| A + 1.5 x pairs within 16, up to 2 apart | 0.749 | 0.952 | +0.027 [-0.016, +0.071] | 0.738 / 0.791 | 0.92 / 1.00 | 0.59 |
| A + 2 x pairs within 16, up to 2 apart | 0.743 | 0.952 | +0.021 [-0.029, +0.072] | 0.723 / 0.819 | 0.92 / 1.00 | 0.57 |
| views + labels both ways + pairs 16/2 | 0.767 | 0.952 | +0.045 [+0.011, +0.086] | 0.756 / 0.808 | 1.00 / 1.00 | 0.60 |
| views + labels both ways + pairs 16/2 + BM25F+ | 0.769 | 0.952 | +0.047 [+0.013, +0.086] | 0.752 / 0.835 | 1.00 / 1.00 | 0.62 |
| views + labels both ways, plurals joined + pairs 16/2 | 0.771 | 0.968 | +0.049 [+0.014, +0.091] | 0.761 / 0.808 | 1.00 / 1.00 | 0.60 |
| views + labels both ways, plurals joined + pairs 16/2 + BM25F+ | 0.774 | 0.968 | +0.052 [+0.016, +0.091] | 0.758 / 0.835 | 1.00 / 1.00 | 0.62 |
| A + pairs 16/2 + BM25F+ | 0.758 | 0.952 | +0.036 [-0.003, +0.077] | 0.741 / 0.823 | 0.92 / 1.00 | 0.62 |
| all five parts without full | 0.771 | 0.952 | +0.049 [+0.014, +0.089] | 0.761 / 0.810 | 1.00 / 1.00 | 0.60 |
| all five parts without rows+textwin | 0.768 | 0.952 | +0.047 [+0.007, +0.088] | 0.752 / 0.833 | 1.00 / 1.00 | 0.60 |
| all five parts without win128/64 | 0.778 | 0.952 | +0.056 [+0.017, +0.098] | 0.763 / 0.836 | 1.00 / 1.00 | 0.63 |
| all five parts without labels | 0.724 | 0.952 | +0.002 [-0.043, +0.045] | 0.713 / 0.766 | 0.92 / 1.00 | 0.54 |
| all five parts without pairs | 0.722 | 0.952 | +0.000 [+0.000, +0.000] | 0.694 / 0.827 | 1.00 / 1.00 | 0.51 |

#### Table cells

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| best cell (row label x column x year) | 0.362 | 0.619 | -0.360 [-0.458, -0.260] | 0.400 / 0.217 | 0.31 / 0.31 | 0.22 |
| views + best cell (row label x column x year) | 0.698 | 0.952 | -0.024 [-0.058, +0.007] | 0.664 / 0.827 | 1.00 / 1.00 | 0.46 |
| A + best cell (row label x column x year) | 0.683 | 0.952 | -0.038 [-0.080, -0.001] | 0.656 / 0.787 | 1.00 / 1.00 | 0.43 |
| sum of matched rows | 0.325 | 0.587 | -0.397 [-0.497, -0.298] | 0.363 / 0.178 | 0.23 / 0.23 | 0.19 |
| views + sum of matched rows | 0.700 | 0.952 | -0.021 [-0.060, +0.018] | 0.676 / 0.794 | 0.92 / 1.00 | 0.49 |
| A + sum of matched rows | 0.687 | 0.952 | -0.034 [-0.063, -0.008] | 0.666 / 0.771 | 1.00 / 1.00 | 0.44 |

#### Question-like expansions

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| expansions, one per cell | 0.451 | 0.762 | -0.270 [-0.374, -0.168] | 0.470 / 0.379 | 0.46 / 0.62 | 0.27 |
| A + expansions, one per cell | 0.682 | 0.952 | -0.040 [-0.086, +0.005] | 0.665 / 0.747 | 1.00 / 1.00 | 0.44 |
| expansions, one per row | 0.480 | 0.746 | -0.242 [-0.346, -0.138] | 0.514 / 0.351 | 0.46 / 0.54 | 0.35 |
| A + expansions, one per row | 0.684 | 0.952 | -0.037 [-0.084, +0.008] | 0.670 / 0.742 | 1.00 / 1.00 | 0.46 |
| expansions, appended to the passage | 0.702 | 0.952 | -0.020 [-0.075, +0.037] | 0.696 / 0.724 | 0.92 / 1.00 | 0.51 |
| A + expansions, appended to the passage | 0.727 | 0.952 | +0.005 [-0.021, +0.037] | 0.705 / 0.811 | 1.00 / 1.00 | 0.52 |

#### Corpus synonyms

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| views + clean labels with synonyms (cos>0.35, 3, x1; 21/93 labels) | 0.717 | 0.952 | -0.005 [-0.018, +0.005] | 0.688 / 0.827 | 1.00 / 1.00 | 0.49 |
| views + clean labels with synonyms (cos>0.35, 3, x0.5; 21/93 labels) | 0.717 | 0.952 | -0.004 [-0.018, +0.005] | 0.689 / 0.827 | 1.00 / 1.00 | 0.49 |
| views + clean labels with synonyms (cos>0.5, 3, x1; 10/93 labels) | 0.717 | 0.952 | -0.005 [-0.018, +0.005] | 0.688 / 0.827 | 1.00 / 1.00 | 0.49 |
| views + clean labels with synonyms (cos>0.5, 3, x0.5; 10/93 labels) | 0.717 | 0.952 | -0.004 [-0.018, +0.005] | 0.689 / 0.827 | 1.00 / 1.00 | 0.49 |
| views + clean labels with synonyms (cos>0.35, 10, x1; 21/93 labels) | 0.716 | 0.952 | -0.006 [-0.020, +0.004] | 0.687 / 0.827 | 1.00 / 1.00 | 0.49 |
| views + clean labels with synonyms (cos>0.35, 10, x0.5; 21/93 labels) | 0.717 | 0.952 | -0.004 [-0.018, +0.005] | 0.689 / 0.827 | 1.00 / 1.00 | 0.49 |

#### Diversity

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| A, diversity 0.1 in the top 10 | 0.721 | 0.952 | -0.001 [-0.013, +0.013] | 0.700 / 0.804 | 1.00 / 1.00 | 0.51 |
| A, diversity 0.2 in the top 10 | 0.703 | 0.952 | -0.019 [-0.041, +0.001] | 0.687 / 0.765 | 0.92 / 1.00 | 0.51 |
| A, diversity 0.4 in the top 10 | 0.674 | 0.952 | -0.048 [-0.087, -0.014] | 0.661 / 0.723 | 0.85 / 1.00 | 0.51 |
| A, reward near-duplicates 0.1 in the top 10 | 0.715 | 0.952 | -0.007 [-0.019, +0.002] | 0.686 / 0.827 | 1.00 / 1.00 | 0.51 |
| A, reward near-duplicates 0.2 in the top 10 | 0.716 | 0.952 | -0.006 [-0.021, +0.009] | 0.688 / 0.824 | 1.00 / 1.00 | 0.51 |

#### Pairs setup, variants

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| best: rows + windows + table labels with year + pairs within 16 words | 0.771 | 0.952 | +0.049 [+0.014, +0.089] | 0.761 / 0.810 | 1.00 / 1.00 | 0.60 |
| best, labels in both ways | 0.773 | 0.952 | +0.051 [+0.014, +0.092] | 0.765 / 0.802 | 1.00 / 1.00 | 0.60 |
| best, pairs within 24 | 0.746 | 0.952 | +0.024 [-0.012, +0.062] | 0.727 / 0.817 | 1.00 / 1.00 | 0.52 |
| best, pairs within 40 | 0.748 | 0.952 | +0.026 [-0.001, +0.059] | 0.731 / 0.814 | 1.00 / 1.00 | 0.56 |
| best, pairs x0.5 | 0.759 | 0.952 | +0.037 [+0.008, +0.071] | 0.745 / 0.814 | 1.00 / 1.00 | 0.59 |
| best, pairs x1.5 | 0.750 | 0.952 | +0.028 [-0.011, +0.069] | 0.733 / 0.818 | 1.00 / 1.00 | 0.56 |
| best + 0.5 x names from the top 3 | 0.771 | 0.952 | +0.049 [+0.014, +0.089] | 0.761 / 0.810 | 1.00 / 1.00 | 0.60 |
| best + 1 x names from the top 3 | 0.771 | 0.952 | +0.049 [+0.014, +0.089] | 0.761 / 0.810 | 1.00 / 1.00 | 0.60 |

#### Sibling step

| setup | nDCG@10 | recall@100 | against A [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| best without labels (r2_data_best) | 0.771 | 0.952 | +0.049 [+0.014, +0.089] | 0.761 / 0.810 | 1.00 / 1.00 | 0.60 |
| sibling step trained on MultiHiertt dev only | 0.771 | 0.952 | +0.050 [+0.013, +0.092] | 0.760 / 0.814 | 1.00 / 1.00 | 0.60 |
