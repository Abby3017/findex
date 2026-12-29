# MultiHiertt and ConvFinQA experiments: results

For the short list of what was tried and why, see [EXPERIMENTS.md](EXPERIMENTS.md). This file holds every number.

## Where each idea from the brief is

MultiHiertt dev nDCG@10. "Before" is the same setup without the idea, so each row is a like-for-like comparison.

| Idea in `BRIEF.md` | Code | Before | With the idea |
|---|---|---:|---:|
| **1. Pieces, scored by the best piece** | `exp1_represent.py` lines 22 to 25; cutting: `windows` and `table_text` in `text.py`; best piece: `score` in `engine.py` | | |
| 1a. Tables only | same | 0.133 | 0.119 |
| 1b. Tables apart from text | same | 0.133 | 0.156 |
| 1c. 128 words, no overlap | same | 0.133 | 0.163 |
| 1d. **128 words, 64 overlap** | same | 0.133 | **0.174** |
| 1e. 256 words, no overlap | same | 0.133 | 0.145 |
| 1f. 256 words, 128 overlap | same | 0.133 | 0.149 |
| 1d again, with word pairs and no stemming | `exp3_views.py` | 0.196 | 0.204 |
| 2. Table rows as text | `exp3_views.py`; `table_views` in `text.py` | 0.196 | 0.209 |
| 2. Rows without numbers | `exp3_views.py` | 0.209 | 0.212 |
| 3. Context line in front of each row | `exp3_views.py` ("rows+caption") | 0.209 | 0.208 |
| 4. Several views per passage | `exp3_views.py` | 0.196 | 0.226 |
| 5. Multi-hop: split and merge, cover every hop | `hops.py`, `exp4_hops.py` | 0.209 | 0.216, 0.211 |
| 5. Multi-hop: two steps | `exp5_twostep.py` | 0.209 | 0.212 |
| 5. Multi-hop: rerank per hop | `r3_focus.py` | 0.275 | 0.273 |
| 6. Row labels and headers as a separate score | `exp6_query.py` (`quoted_labels`) | 0.217 | 0.251 |
| 6. BM25F proper | `r2_data.py`, [notes](notes/data_side.md) | | no gain |
| 7. ColBERT-style matching | `r2_embed_tower.py`; own small model only | 0.254 | 0.262 |
| 8. Rerank the best setup | `r3_focus.py` | 0.262 | 0.275 |

Rows 1a to 1f used stemmed text, where the full passage scores 0.133. The round 1 table further down compares them with
unstemmed full text (0.165) instead, which makes the gain look smaller.

## Round 3 summary (dev only)

A strong reranker (`bge-reranker-v2-m3`), an outside repository, and ideas from five papers ([notes](notes/papers.md)).
The test halves are spent, so these are dev scores after several hundred trials.

| nDCG@10, dev | MultiHiertt | ConvFinQA |
|---|---:|---:|
| Round 2 setup, before the same-filing step | 0.262 | **0.784** |
| + v2-m3 reading one 1,024-character chunk, top 20 / top 50 | 0.257 / 0.259 | 0.758 / 0.760 |
| + v2-m3 reading the two best pieces, tables with their headers, top 20 | 0.275 (+0.013 [-0.000, +0.028]) | 0.755 (-0.029 [-0.069, +0.008]) |
| + the same, multi-hop questions also scored fact by fact | 0.273 | 0.760 |
| + the header-aware reranker at a lighter weight, without facts | 0.275 (+0.014 [+0.002, +0.026]) | 0.761 (-0.023 [-0.063, +0.013]) |
| Round 2 best on MultiHiertt, with the same-filing step | 0.286 | not used |
| **Header-aware reranker (lighter weight), then the same-filing step** | **0.298 / recall@100 0.396** | not used |

- **0.298 is the best MultiHiertt dev score, but its lead over 0.286 is not confirmed:** +0.012 [-0.001, +0.026]. The equal-weight version gives 0.290.
- **Headers matter to the reranker.** Used alone it goes from 0.246 to 0.259 on MultiHiertt and from 0.678 to 0.703 on ConvFinQA.
- **No reranker helped ConvFinQA.** Keep the round 2 setup there.
- **Splitting questions at reranking only** (arXiv 2606.08577) made no difference here. Our facts come from sentence rules, not a language model.
- `bfloat16` makes the reranker over 4 times faster on this CPU (0.077 s against 0.35 s per passage), with scores within 0.004.

### Passage graph without labels, after T-RAG (arXiv 2504.01346)

PageRank over links between similar passages (`r3_graph.py`), 24 variants per dataset.

| nDCG@10 / recall@100, dev | MultiHiertt | ConvFinQA |
|---|---:|---:|
| Combined search | 0.262 / 0.326 | 0.784 / 0.952 |
| Best graph on MultiHiertt: links by shared names, top-heavy start, alpha 0.5 | 0.275 / 0.369 (+0.013 [+0.000, +0.027]) | no change (its text is lower-case, so no names are found) |
| Links by bge vectors, same settings | 0.254 / 0.324 | 0.754 / 0.952 |
| The paper's own setting (vector links, search score as start, alpha 0.85) | 0.017 / 0.281 | 0.037 / 0.857 |
| Same-filing step, trained on dev labels | **0.286 / 0.395** | not used |

The best of 24 is likely flattered by chance. It is useful mainly as a version of the same-filing step that needs no labels.

### Column and section pieces, after MixRAG (arXiv 2504.09554)

A piece per table column and per table section (`r3_columns.py`), by rules instead of a language model. **No gain:** added at half weight,
columns give 0.262 on MultiHiertt (0.262 without) and 0.768 on ConvFinQA (0.784 without). At full weight both datasets lose.
The quoted-label score probably covers the same matches.

### Outside repository: shivam1423/Financial-RAG-System

It reports 0.776 on MultiHiertt and 0.759 on ConvFinQA, but its formula leaves out questions with no correct passage in the top 10
and ignores correct passages it did not return. Same dev questions, both formulas:

| | standard nDCG@10 | its formula | questions it counts |
|---|---:|---:|---:|
| MultiHiertt: its pipeline, re-created | 0.133 | 0.796 | 38% |
| MultiHiertt: plain BM25 | 0.138 | 0.735 | 44% |
| MultiHiertt: round 2 best | 0.286 | 0.759 | 75% |
| ConvFinQA: its pipeline, re-created | 0.585 | 0.838 | 70% |
| ConvFinQA: round 2 | 0.784 | 0.823 | 95% |

The re-creation (`r3_theirs.py`) leaves out its language-model question variants and approximates its text splitter.

---

## Round 2 summary (dev only)

Three subagents researched and tested the question side, the data side and the embedding side. The numbers in this summary's
two main tables were reproduced with `score.py`. **Both test halves were already used in round 1, so round 2 has no test score.** Several hundred setups were tried on
these dev questions, so expect smaller gains on new ones.

| nDCG@10 / recall@100, dev | `score.py` baseline | setup A (round 1) | **combined (round 2)** | against A [95%] |
|---|---|---|---|---|
| MultiHiertt (146) | 0.138 / 0.227 | 0.254 / 0.322 | **0.286 / 0.395** | +0.032 [+0.015, +0.049] |
| ConvFinQA (63) | 0.478 / 0.889 | 0.722 / 0.952 | **0.784 / 0.952** | +0.062 [+0.025, +0.102] |

The combined setup (`r2_combine.py`) is setup A with these changes, added in this order:

| step | MultiHiertt | ConvFinQA |
|---|---:|---:|
| Setup A | 0.254 | 0.722 |
| Word pairs within 16 words of each other, instead of the full-text score | 0.259 (noise) | 0.771 |
| Year rule: halve passages that name none of the question's years | 0.262 (noise) | 0.784 |
| Same-filing step: move up passages that look like the filing of the top 3 | 0.286 | 0.785, so left out here |

The same-filing step is **trained on MultiHiertt dev labels** and scored out of fold. It uses names, wording, amounts and years in the
text, never ids or order. Linking to random passages instead gave -0.011. It suits MultiHiertt's labelling, where a whole filing context
counts as correct, and most passages it adds do not hold the answer: multi-hop questions with every fact in the top 100 fell from 0.90 to 0.84.

### Per side

- **Question side** ([notes](notes/query.md)): the year rule helped. Parsing, part weights, splitting, routing by question type and units did not.
  Hypothetical tables written by a language model scored 0.266 and 0.792 with the year rule on setup A, but **are not counted**: some hold details that are
  not in the question, so the model may remember the real filing.
- **Data side** ([notes](notes/data_side.md)): nearby word pairs and the same-filing step helped. BM25F, BM25+, label cleaning, carried-down headers,
  rule-made expansions, corpus synonyms, diversity and priors gave nothing on MultiHiertt.
- **Embedding side** ([notes](notes/embed.md)): vectors trained on this corpus add nothing to the combined setup
  (LSA: -0.003 and -0.016), and neither did pretrained bge-small (below).

### BM25 against the 80/20 mix, with corpus-trained vectors only (LSA 512, 128-word windows)

| nDCG@10, dev | vectors alone | BM25, `rank_bm25` | BM25, standard | 80/20 with `rank_bm25` | 80/20 with standard |
|---|---:|---:|---:|---:|---:|
| MultiHiertt | 0.115 | 0.138 | 0.165 | 0.130 | 0.132 |
| ConvFinQA | 0.533 | 0.478 | 0.572 | 0.569 | 0.586 (noise) |

This fits the clue on MultiHiertt, and pretrained bge-small is compared below. The two mix columns are the embedding agent's own numbers.

### Pretrained models (`bge-small-en-v1.5`, `ms-marco-MiniLM-L6-v2` reranker), dev

Run after weight downloads were allowed. **Neither improved the combined setup.** Everything was embedded, not just candidates.

| nDCG@10 | MultiHiertt | ConvFinQA |
|---|---:|---:|
| BM25 alone, `rank_bm25` / standard weights | 0.138 / 0.165 | 0.478 / 0.572 |
| bge-small alone, whole passage (first 512 tokens) | 0.066 | 0.342 |
| bge-small alone, best 256-word piece | 0.095 | 0.441 |
| 80/20 bge pieces + BM25, `rank_bm25` / standard | 0.110 / 0.111 | 0.471 / 0.488 |
| **Combined, without the same-filing step** | **0.262** | **0.784** |
| Combined + bge pieces, equal weight | 0.254 (-0.007 [-0.020, +0.005]) | 0.731 (-0.052 [-0.097, -0.012]) |
| Reranker only, on the combined top 50 | 0.173 | 0.617 |
| Combined + reranker, equal weight | 0.252 (-0.010 [-0.023, +0.003]) | 0.724 (-0.060 [-0.113, -0.014]) |
| Same-filing step, no model / + bge pieces / + reranker | **0.286** / 0.279 / 0.263 | not run |

- **The BM25 clue holds for bge-small:** standard BM25 alone beats both the embeddings and the 80/20 mix on both datasets. Against
  `rank_bm25` on ConvFinQA the mix is level (0.471 against 0.478). The project uses `bge-m3`, which is larger and reads longer passages, so
  this is not proof for that model.
- **Splitting helps embeddings:** 256-word pieces beat whole passages on both datasets, still well below BM25.
- **Embeddings reach little that is new:** 15 more correct MultiHiertt passages in their top 100, where the combined setup has 171 of 631. ConvFinQA: 1 of 63.
- **MiniLM is a small reranker trained on web questions.** The project's larger reranker took ConvFinQA from 0.391 to 0.681 in
  earlier tests, so this result says nothing about how it would do on the combined setup.

### Is 0.5 reachable on MultiHiertt?

Not by better matching alone, as far as this shows. 54% of the correct passages hold under a third of the question's words. A perfect reranker on the top 100
would score 0.442 for setup A and 0.503 for the same-filing step (measured without the year rule).

### Next

- **Worth a GPU:** the project's own reranker and `bge-m3` on the combined setup, then the same-filing step. Not run here: larger models, a small
  ColBERT and overlapping windows, because this machine has no GPU.
- A clean check needs new labelled questions, because both test halves are spent.
- arxiv.org was blocked for the agents, so the papers in the notes were read as search summaries, not in full.
- Reproduce: `uv run python -m experiments.multihiertt.r2_combine multiheirtt siblings` (or `convfinqa+tables`).

---

## Round 1 summary

**Word search only.** huggingface.co is blocked in this environment and there is no GPU, so nothing here uses
embeddings or a reranker. Every number is search order before any reranking.

| nDCG@10 | baseline (`score.py`) | best setup (A) | difference on test [95%] | recall@100, baseline → A (test) |
|---|---:|---:|---|---|
| MultiHiertt dev (146) | 0.138 | 0.254 | | |
| **MultiHiertt test (146)** | 0.111 | **0.220** | +0.109 [+0.083, +0.137] | 0.194 → 0.277 |
| ConvFinQA dev (63) | 0.478 | 0.722 | | |
| **ConvFinQA test (63)** | 0.385 | **0.696** | +0.311 [+0.210, +0.414] | 0.857 → 0.984 |

The target of 0.5 on MultiHiertt was not reached, and does not look reachable by improving search on this text.
Setup B, the second frozen choice, scored 0.216 on the MultiHiertt test and 0.640 on the ConvFinQA test.
The earlier full setup with `bge-m3` and a reranker scored 0.180 on MultiHiertt (200 sampled queries) and 0.681 on
ConvFinQA (all 126). Those question sets differ from the halves here, so compare them only roughly.

**Setup A** (`final.py`) adds four scores with equal weights, each divided by its best value for the question:
1. BM25 on the full passage
2. BM25 on pieces: each table row as "section, row label, header: value", and text in 128-word windows
3. BM25 on 128-word windows of the whole passage, half overlapping
4. Quoted labels: which row labels and headers from the question sit in one table, plus the question's year

BM25 here uses single words and word pairs, no stemming, and drops standard stop words. ConvFinQA also needs a small
reader for its aligned-column tables.

### What helped (MultiHiertt dev)

- **Standard BM25 word weights: 0.138 → 0.165.** `rank_bm25` gives its 38 most common words here ("the", "of") a floor
  weight of 1.8, where the standard formula gives almost none. The project's own search uses the same library
  (`src/retrieval/indexing.py`), so this may help there too. That was not tested.
- **Word pairs: 0.167 → 0.196** on full text.
- **Splitting: 0.196 → 0.222** with rows and text windows as separate pieces.
- **Quoted row labels: 0.217 → 0.254** on top of the three views. The labels come from the tables, not from a written list.
- On ConvFinQA dev the year in the same table matters most: 0.666 → 0.722.

### What did not help

- Stemming: 0.167 → 0.133 on full text.
- Tables only (0.119), and the caption in front of each row (0.208 against 0.209 without).
- Cached LLM keywords: 0.110 alone, and 0.132 added to a question scoring 0.133. These runs used stemmed text.
- Dropping words that are common across questions, and learned weights (0.257 out of fold against 0.255 for equal weights).
- Two-step search: recall@100 rose from 0.298 to 0.322 on rows, but nDCG did not move, and little was left on the final mix.

### One-hop and multi-hop questions

The rule was committed before any score was seen: a question is multi-hop if sentence structure splits it into two or
more facts. It is rough, and some labels containing "and" are still split.

| MultiHiertt, setup A | one-hop | multi-hop | multi-hop, every fact in top 10 / 100 |
|---|---:|---:|---|
| dev, baseline → A | 0.121 → 0.200 | 0.152 → 0.303 | 0.40 / 0.70 → 0.71 / 0.90 |
| test, baseline → A | 0.086 → 0.177 | 0.143 → 0.273 | 0.40 / 0.58 → 0.57 / 0.80 |

- Multi-hop questions score higher, probably because they quote more row labels.
- Searching each fact separately gave a small gain on rows alone (multi-hop 0.257 → 0.270) and almost none on the final
  mix. Best score per fact and "one passage per fact first" made things worse. Top 3 then one per fact changed nothing.
- "Every fact covered" means a correct passage holding most of that fact's words is present. It is a word check, not
  proof that the answer is there.

### Is 0.5 reachable?

Not by search and reranking on this text, as far as word search can show (dev, all label signals):
- A **perfect** reranker on our top 100 would score 0.433. It needs the top 1,000 to reach 0.576.
- Only 26% of the correct passages are in the top 100, and 30% are in the bottom half of the corpus.
- Starting from the best correct passage, the others have a median similarity rank of 3,276 out of 10,475. Many share
  little wording with the question or with each other, which fits the brief's note that some are about other companies.

Embeddings could find some passages that words miss. This run could not test that.

### BM25 against the 80/20 mix

**Not answered.** It needs embeddings. BM25 alone was measured (MultiHiertt dev 0.138, or 0.165 with standard weights;
ConvFinQA dev 0.478 and 0.572). The earlier 80/20 mix scored 0.075 and 0.391 before reranking, but on different question
sets and with keywords and a year filter. That agrees with the clue without proving it.

### Worth confirming on a GPU

1. BM25 alone, embeddings alone and the 80/20 mix on these same dev questions, with standard BM25 weights.
2. The existing reranker on setup A's top 100. Setup A feeds it more correct passages than the baseline does.
3. Embeddings on the row and window pieces, added to setup A, to see whether they find passages with no shared words.

### Notes and limits

- Ids were never used as a signal. Passages are ordered by a hash of their text, so ties do not follow file order.
  The `score.py` baseline is the exception, as given.
- About 100 setups were compared on 146 dev questions, so dev scores are somewhat optimistic. Use the test scores.
- Each test half was scored once, with A and B frozen and committed first. The ConvFinQA table reader was added after
  seeing its dev half. Without it, A scores 0.641 on dev.
- Not run: embeddings, ColBERT-style matching and reranking (no models). Header/label fields were tried as a separate
  score, not as BM25F.
- `AGENTS.md` is not on this branch, so it could not be read.
- The run stopped after about 20 minutes, because both test halves were spent and further tuning would have no clean check.
- Reproduce: `uv run python -m experiments.multihiertt.final multiheirtt dev` (or `convfinqa+tables dev`).

---

# All runs

In rounds 1 to 8 the difference is against BM25 with standard weights (0.165). In the frozen-setup tables it is against
`score.py`. In the round 2 tables "w" is plain words, "x" no stop words, "s" stemmed.

## MultiHiertt dev (146 questions)

### Round 1: representation

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| baseline: raw text, plain words | 0.165 | 0.250 | +0.000 [+0.000, +0.000] | 0.146 / 0.183 | 0.52 / 0.73 | 0.25 |
| + cleaning | 0.166 | 0.246 | +0.001 [-0.001, +0.003] | 0.146 / 0.184 | 0.52 / 0.73 | 0.25 |
| + stemming, stop words | 0.133 | 0.245 | -0.033 [-0.047, -0.020] | 0.117 / 0.147 | 0.43 / 0.70 | 0.18 |
| + word pairs | 0.177 | 0.294 | +0.011 [-0.007, +0.030] | 0.140 / 0.210 | 0.57 / 0.82 | 0.24 |
| b=0.4 | 0.139 | 0.233 | -0.026 [-0.042, -0.011] | 0.128 / 0.149 | 0.45 / 0.70 | 0.19 |
| b=1.0 | 0.121 | 0.233 | -0.044 [-0.059, -0.030] | 0.108 / 0.133 | 0.39 / 0.68 | 0.17 |
| tables only (text if none) | 0.119 | 0.216 | -0.046 [-0.073, -0.020] | 0.094 / 0.142 | 0.39 / 0.65 | 0.18 |
| pieces: each table, each text run | 0.156 | 0.240 | -0.009 [-0.030, +0.013] | 0.140 / 0.171 | 0.45 / 0.66 | 0.24 |
| pieces: 128 words, overlap 0 | 0.163 | 0.257 | -0.003 [-0.024, +0.023] | 0.138 / 0.185 | 0.47 / 0.70 | 0.23 |
| pieces: 128 words, overlap 64 | 0.174 | 0.261 | +0.008 [-0.015, +0.033] | 0.150 / 0.195 | 0.53 / 0.74 | 0.27 |
| pieces: 256 words, overlap 0 | 0.145 | 0.261 | -0.020 [-0.038, -0.002] | 0.128 / 0.161 | 0.48 / 0.74 | 0.20 |
| pieces: 256 words, overlap 128 | 0.149 | 0.256 | -0.016 [-0.034, +0.003] | 0.135 / 0.162 | 0.45 / 0.73 | 0.22 |
| rows as text, whole table | 0.161 | 0.249 | -0.005 [-0.026, +0.017] | 0.139 / 0.180 | 0.49 / 0.66 | 0.23 |
| rows as text, one piece per row | 0.178 | 0.261 | +0.013 [-0.014, +0.042] | 0.146 / 0.207 | 0.44 / 0.73 | 0.30 |
| context line + table | 0.159 | 0.249 | -0.007 [-0.027, +0.014] | 0.144 / 0.172 | 0.45 / 0.68 | 0.23 |
| labels and headers only (text if no table) | 0.157 | 0.232 | -0.008 [-0.036, +0.019] | 0.115 / 0.195 | 0.51 / 0.65 | 0.27 |
| labels and headers, word pairs | 0.194 | 0.257 | +0.029 [-0.003, +0.061] | 0.132 / 0.250 | 0.55 / 0.71 | 0.34 |
| each label its own piece | 0.130 | 0.223 | -0.035 [-0.068, -0.002] | 0.106 / 0.152 | 0.44 / 0.68 | 0.17 |
| full + labels | 0.151 | 0.253 | -0.015 [-0.037, +0.007] | 0.120 / 0.179 | 0.48 / 0.75 | 0.24 |
| full + label word pairs | 0.191 | 0.288 | +0.025 [-0.003, +0.052] | 0.133 / 0.242 | 0.58 / 0.81 | 0.32 |
| max(full, table/text pieces, labels) | 0.171 | 0.267 | +0.006 [-0.012, +0.022] | 0.133 / 0.205 | 0.60 / 0.78 | 0.23 |
| full + pieces + labels | 0.160 | 0.264 | -0.006 [-0.025, +0.013] | 0.133 / 0.184 | 0.55 / 0.78 | 0.23 |
| full text, cached LLM keywords | 0.110 | 0.241 | -0.055 [-0.080, -0.032] | 0.087 / 0.131 | 0.35 / 0.70 | 0.17 |
| full text, question + keywords | 0.132 | 0.263 | -0.033 [-0.050, -0.017] | 0.118 / 0.145 | 0.48 / 0.75 | 0.17 |

### Round 2: plain words

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| full, w, up to 1-grams | 0.166 | 0.246 | +0.001 [-0.001, +0.003] | 0.146 / 0.184 | 0.52 / 0.73 | 0.25 |
| full, w, up to 2-grams | 0.184 | 0.262 | +0.018 [-0.001, +0.040] | 0.144 / 0.220 | 0.56 / 0.78 | 0.28 |
| full, w, up to 3-grams | 0.168 | 0.259 | +0.002 [-0.018, +0.023] | 0.125 / 0.206 | 0.53 / 0.77 | 0.24 |
| full, w, up to 4-grams | 0.167 | 0.259 | +0.001 [-0.022, +0.026] | 0.129 / 0.200 | 0.52 / 0.77 | 0.23 |
| win128/64, w, up to 1-grams | 0.179 | 0.264 | +0.013 [-0.009, +0.038] | 0.149 / 0.205 | 0.58 / 0.74 | 0.25 |
| win128/64, w, up to 2-grams | 0.196 | 0.274 | +0.031 [+0.001, +0.062] | 0.149 / 0.239 | 0.56 / 0.77 | 0.31 |
| win128/64, w, up to 3-grams | 0.177 | 0.257 | +0.011 [-0.021, +0.047] | 0.117 / 0.230 | 0.56 / 0.73 | 0.27 |
| win128/64, w, up to 4-grams | 0.172 | 0.259 | +0.006 [-0.026, +0.041] | 0.117 / 0.221 | 0.57 / 0.73 | 0.26 |
| labels, w, up to 1-grams | 0.140 | 0.206 | -0.025 [-0.054, +0.002] | 0.093 / 0.182 | 0.48 / 0.61 | 0.22 |
| labels, w, up to 2-grams | 0.175 | 0.226 | +0.009 [-0.023, +0.040] | 0.123 / 0.221 | 0.51 / 0.66 | 0.30 |
| labels, w, up to 3-grams | 0.170 | 0.228 | +0.004 [-0.029, +0.036] | 0.108 / 0.225 | 0.51 / 0.68 | 0.29 |
| labels, w, up to 4-grams | 0.167 | 0.227 | +0.001 [-0.032, +0.033] | 0.108 / 0.220 | 0.52 / 0.68 | 0.27 |
| rows, w, up to 1-grams | 0.153 | 0.213 | -0.012 [-0.036, +0.013] | 0.131 / 0.173 | 0.39 / 0.60 | 0.25 |
| rows, w, up to 2-grams | 0.183 | 0.268 | +0.017 [-0.009, +0.046] | 0.140 / 0.221 | 0.55 / 0.75 | 0.28 |
| rows, w, up to 3-grams | 0.172 | 0.269 | +0.006 [-0.023, +0.036] | 0.119 / 0.219 | 0.53 / 0.78 | 0.25 |
| rows, w, up to 4-grams | 0.171 | 0.269 | +0.006 [-0.025, +0.037] | 0.117 / 0.220 | 0.52 / 0.78 | 0.26 |

### Round 2: no stop words

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| full, wx, up to 1-grams | 0.167 | 0.261 | +0.002 [-0.006, +0.010] | 0.152 / 0.181 | 0.51 / 0.73 | 0.23 |
| full, wx, up to 2-grams | 0.196 | 0.297 | +0.031 [+0.012, +0.051] | 0.159 / 0.229 | 0.58 / 0.81 | 0.29 |
| full, wx, up to 3-grams | 0.194 | 0.299 | +0.029 [+0.008, +0.049] | 0.160 / 0.224 | 0.60 / 0.81 | 0.27 |
| full, wx, up to 4-grams | 0.197 | 0.299 | +0.032 [+0.010, +0.055] | 0.170 / 0.222 | 0.56 / 0.81 | 0.27 |
| win128/64, wx, up to 1-grams | 0.185 | 0.269 | +0.020 [-0.003, +0.044] | 0.166 / 0.203 | 0.57 / 0.74 | 0.27 |
| win128/64, wx, up to 2-grams | 0.205 | 0.281 | +0.040 [+0.011, +0.070] | 0.170 / 0.237 | 0.60 / 0.79 | 0.31 |
| win128/64, wx, up to 3-grams | 0.203 | 0.282 | +0.037 [+0.008, +0.068] | 0.170 / 0.232 | 0.60 / 0.81 | 0.29 |
| win128/64, wx, up to 4-grams | 0.202 | 0.282 | +0.037 [+0.008, +0.067] | 0.173 / 0.228 | 0.58 / 0.81 | 0.29 |
| labels, wx, up to 1-grams | 0.169 | 0.240 | +0.003 [-0.027, +0.032] | 0.126 / 0.207 | 0.52 / 0.68 | 0.29 |
| labels, wx, up to 2-grams | 0.196 | 0.257 | +0.030 [-0.002, +0.062] | 0.143 / 0.243 | 0.55 / 0.74 | 0.33 |
| labels, wx, up to 3-grams | 0.194 | 0.257 | +0.028 [-0.005, +0.060] | 0.143 / 0.239 | 0.55 / 0.74 | 0.33 |
| labels, wx, up to 4-grams | 0.194 | 0.257 | +0.029 [-0.004, +0.060] | 0.145 / 0.239 | 0.56 / 0.74 | 0.33 |
| rows, wx, up to 1-grams | 0.193 | 0.270 | +0.028 [+0.001, +0.056] | 0.164 / 0.219 | 0.53 / 0.75 | 0.30 |
| rows, wx, up to 2-grams | 0.211 | 0.303 | +0.046 [+0.017, +0.075] | 0.157 / 0.260 | 0.57 / 0.86 | 0.36 |
| rows, wx, up to 3-grams | 0.206 | 0.300 | +0.041 [+0.012, +0.072] | 0.156 / 0.251 | 0.56 / 0.84 | 0.34 |
| rows, wx, up to 4-grams | 0.209 | 0.300 | +0.044 [+0.015, +0.075] | 0.156 / 0.257 | 0.57 / 0.83 | 0.34 |

### Round 2: stemmed, no stop words

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| full, sx, up to 1-grams | 0.133 | 0.245 | -0.033 [-0.047, -0.020] | 0.117 / 0.147 | 0.43 / 0.70 | 0.18 |
| full, sx, up to 2-grams | 0.177 | 0.294 | +0.011 [-0.007, +0.030] | 0.140 / 0.210 | 0.57 / 0.82 | 0.24 |
| full, sx, up to 3-grams | 0.181 | 0.294 | +0.016 [-0.005, +0.036] | 0.144 / 0.215 | 0.58 / 0.82 | 0.24 |
| full, sx, up to 4-grams | 0.181 | 0.294 | +0.016 [-0.004, +0.037] | 0.147 / 0.212 | 0.57 / 0.82 | 0.24 |
| win128/64, sx, up to 1-grams | 0.174 | 0.261 | +0.008 [-0.015, +0.033] | 0.150 / 0.195 | 0.53 / 0.74 | 0.27 |
| win128/64, sx, up to 2-grams | 0.192 | 0.293 | +0.027 [-0.000, +0.057] | 0.161 / 0.220 | 0.56 / 0.81 | 0.26 |
| win128/64, sx, up to 3-grams | 0.192 | 0.288 | +0.027 [-0.002, +0.058] | 0.159 / 0.222 | 0.58 / 0.81 | 0.27 |
| win128/64, sx, up to 4-grams | 0.191 | 0.288 | +0.025 [-0.004, +0.057] | 0.162 / 0.217 | 0.56 / 0.81 | 0.27 |
| labels, sx, up to 1-grams | 0.157 | 0.232 | -0.008 [-0.036, +0.019] | 0.115 / 0.195 | 0.51 / 0.65 | 0.27 |
| labels, sx, up to 2-grams | 0.194 | 0.257 | +0.029 [-0.003, +0.061] | 0.133 / 0.250 | 0.55 / 0.71 | 0.34 |
| labels, sx, up to 3-grams | 0.194 | 0.254 | +0.029 [-0.005, +0.060] | 0.137 / 0.246 | 0.55 / 0.71 | 0.33 |
| labels, sx, up to 4-grams | 0.196 | 0.254 | +0.030 [-0.003, +0.061] | 0.139 / 0.246 | 0.56 / 0.71 | 0.34 |
| rows, sx, up to 1-grams | 0.178 | 0.261 | +0.013 [-0.014, +0.042] | 0.146 / 0.207 | 0.44 / 0.73 | 0.30 |
| rows, sx, up to 2-grams | 0.201 | 0.281 | +0.035 [+0.007, +0.066] | 0.149 / 0.248 | 0.55 / 0.82 | 0.34 |
| rows, sx, up to 3-grams | 0.202 | 0.279 | +0.037 [+0.008, +0.068] | 0.148 / 0.250 | 0.56 / 0.81 | 0.32 |
| rows, sx, up to 4-grams | 0.205 | 0.279 | +0.040 [+0.011, +0.071] | 0.150 / 0.254 | 0.57 / 0.81 | 0.32 |

### Round 3: row variants and fusion

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| full | 0.196 | 0.297 | +0.031 [+0.012, +0.051] | 0.159 / 0.229 | 0.58 / 0.81 | 0.29 |
| labels | 0.196 | 0.257 | +0.030 [-0.002, +0.062] | 0.143 / 0.243 | 0.55 / 0.74 | 0.33 |
| win128/64 | 0.204 | 0.281 | +0.039 [+0.010, +0.069] | 0.166 / 0.238 | 0.60 / 0.79 | 0.30 |
| rows | 0.209 | 0.298 | +0.044 [+0.016, +0.073] | 0.156 / 0.257 | 0.57 / 0.86 | 0.35 |
| rows+textwin | 0.222 | 0.307 | +0.057 [+0.028, +0.087] | 0.175 / 0.264 | 0.60 / 0.84 | 0.38 |
| rows+caption | 0.208 | 0.301 | +0.042 [+0.015, +0.071] | 0.167 / 0.244 | 0.55 / 0.86 | 0.36 |
| rows no numbers | 0.212 | 0.286 | +0.047 [+0.018, +0.076] | 0.161 / 0.258 | 0.58 / 0.79 | 0.34 |
| row windows | 0.216 | 0.289 | +0.050 [+0.021, +0.080] | 0.173 / 0.254 | 0.58 / 0.82 | 0.35 |
| sum: full + rows | 0.217 | 0.307 | +0.052 [+0.027, +0.077] | 0.174 / 0.256 | 0.62 / 0.86 | 0.37 |
| sum: full + labels | 0.198 | 0.295 | +0.033 [+0.005, +0.060] | 0.143 / 0.248 | 0.61 / 0.86 | 0.32 |
| sum: rows + labels | 0.206 | 0.303 | +0.041 [+0.009, +0.071] | 0.146 / 0.259 | 0.61 / 0.84 | 0.36 |
| sum: full + rows + labels | 0.213 | 0.311 | +0.047 [+0.020, +0.075] | 0.163 / 0.257 | 0.61 / 0.88 | 0.35 |
| sum: full + win128/64 + rows + labels | 0.226 | 0.303 | +0.061 [+0.035, +0.087] | 0.175 / 0.272 | 0.64 / 0.84 | 0.39 |
| max: full, rows, labels | 0.214 | 0.298 | +0.049 [+0.026, +0.072] | 0.161 / 0.262 | 0.68 / 0.81 | 0.29 |
| rank fusion: full, rows, labels | 0.193 | 0.311 | +0.028 [-0.001, +0.055] | 0.142 / 0.239 | 0.58 / 0.87 | 0.31 |

### Round 4: multi-hop on rows

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| rows: single search | 0.209 | 0.298 | +0.044 [+0.016, +0.073] | 0.156 / 0.257 | 0.57 / 0.86 | 0.35 |
| best fact score | 0.189 | 0.293 | +0.024 [-0.001, +0.052] | 0.156 / 0.219 | 0.61 / 0.83 | 0.23 |
| sum of raw fact scores | 0.216 | 0.305 | +0.050 [+0.021, +0.081] | 0.156 / 0.270 | 0.61 / 0.84 | 0.37 |
| question + mean of normed facts | 0.216 | 0.302 | +0.051 [+0.022, +0.080] | 0.156 / 0.270 | 0.64 / 0.84 | 0.37 |
| rank fusion, question + facts | 0.204 | 0.297 | +0.039 [+0.011, +0.069] | 0.156 / 0.247 | 0.62 / 0.81 | 0.32 |
| (single search again) | 0.209 | 0.298 | +0.044 [+0.016, +0.073] | 0.156 / 0.257 | 0.57 / 0.86 | 0.35 |
| cover: one per fact first | 0.194 | 0.298 | +0.029 [+0.002, +0.057] | 0.156 / 0.228 | 0.61 / 0.86 | 0.25 |
| top 1, then one per fact | 0.211 | 0.298 | +0.045 [+0.018, +0.075] | 0.156 / 0.260 | 0.61 / 0.86 | 0.35 |
| top 3, then one per fact | 0.211 | 0.298 | +0.046 [+0.019, +0.075] | 0.156 / 0.261 | 0.61 / 0.86 | 0.35 |
| top 5, then one per fact | 0.211 | 0.298 | +0.046 [+0.019, +0.075] | 0.156 / 0.261 | 0.61 / 0.86 | 0.35 |

### Round 4: multi-hop on full text

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| full: single search | 0.196 | 0.297 | +0.031 [+0.012, +0.051] | 0.159 / 0.229 | 0.58 / 0.81 | 0.29 |
| best fact score | 0.169 | 0.294 | +0.003 [-0.018, +0.025] | 0.159 / 0.178 | 0.53 / 0.81 | 0.23 |
| sum of raw fact scores | 0.194 | 0.297 | +0.028 [+0.010, +0.048] | 0.159 / 0.225 | 0.58 / 0.81 | 0.29 |
| question + mean of normed facts | 0.196 | 0.298 | +0.031 [+0.012, +0.050] | 0.159 / 0.230 | 0.61 / 0.81 | 0.29 |
| rank fusion, question + facts | 0.187 | 0.298 | +0.021 [+0.002, +0.042] | 0.159 / 0.212 | 0.61 / 0.82 | 0.27 |
| (single search again) | 0.196 | 0.297 | +0.031 [+0.012, +0.051] | 0.159 / 0.229 | 0.58 / 0.81 | 0.29 |
| cover: one per fact first | 0.181 | 0.297 | +0.015 [-0.004, +0.036] | 0.159 / 0.200 | 0.58 / 0.81 | 0.23 |
| top 1, then one per fact | 0.190 | 0.297 | +0.025 [+0.006, +0.045] | 0.159 / 0.218 | 0.58 / 0.81 | 0.29 |
| top 3, then one per fact | 0.195 | 0.297 | +0.030 [+0.011, +0.050] | 0.159 / 0.228 | 0.58 / 0.81 | 0.29 |
| top 5, then one per fact | 0.196 | 0.297 | +0.030 [+0.012, +0.050] | 0.159 / 0.229 | 0.58 / 0.81 | 0.29 |

### Round 5: two-step search

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| rows: single search | 0.209 | 0.298 | +0.044 [+0.016, +0.073] | 0.156 / 0.257 | 0.57 / 0.86 | 0.35 |
| + 10 words from top 1, weight 0.3 | 0.209 | 0.306 | +0.043 [+0.015, +0.072] | 0.155 / 0.256 | 0.58 / 0.87 | 0.34 |
| + 10 words from top 1, weight 1.0 | 0.207 | 0.322 | +0.042 [+0.012, +0.073] | 0.152 / 0.256 | 0.58 / 0.87 | 0.34 |
| + 30 words from top 1, weight 0.3 | 0.210 | 0.306 | +0.045 [+0.017, +0.074] | 0.153 / 0.261 | 0.60 / 0.87 | 0.35 |
| + 30 words from top 1, weight 1.0 | 0.212 | 0.322 | +0.047 [+0.019, +0.077] | 0.152 / 0.266 | 0.58 / 0.86 | 0.35 |
| + 10 words from top 3, weight 0.3 | 0.207 | 0.311 | +0.041 [+0.014, +0.070] | 0.149 / 0.259 | 0.60 / 0.87 | 0.36 |
| + 10 words from top 3, weight 1.0 | 0.194 | 0.314 | +0.029 [-0.000, +0.056] | 0.149 / 0.234 | 0.57 / 0.81 | 0.29 |
| + 30 words from top 3, weight 0.3 | 0.212 | 0.312 | +0.046 [+0.019, +0.076] | 0.163 / 0.255 | 0.58 / 0.87 | 0.34 |
| + 30 words from top 3, weight 1.0 | 0.205 | 0.321 | +0.040 [+0.010, +0.069] | 0.160 / 0.245 | 0.58 / 0.86 | 0.28 |
| + 10 words from top 5, weight 0.3 | 0.206 | 0.313 | +0.041 [+0.014, +0.069] | 0.152 / 0.255 | 0.58 / 0.87 | 0.32 |
| + 10 words from top 5, weight 1.0 | 0.195 | 0.323 | +0.030 [+0.000, +0.058] | 0.155 / 0.232 | 0.58 / 0.83 | 0.27 |
| + 30 words from top 5, weight 0.3 | 0.208 | 0.309 | +0.043 [+0.015, +0.073] | 0.165 / 0.247 | 0.60 / 0.87 | 0.32 |
| + 30 words from top 5, weight 1.0 | 0.196 | 0.318 | +0.031 [-0.000, +0.062] | 0.159 / 0.230 | 0.60 / 0.84 | 0.26 |

### Round 6: question weighting, quoted labels

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| quoted labels alone | 0.177 | 0.227 | +0.011 [-0.026, +0.050] | 0.117 / 0.230 | 0.57 / 0.73 | 0.29 |
| full | 0.196 | 0.297 | +0.031 [+0.012, +0.051] | 0.159 / 0.229 | 0.58 / 0.81 | 0.29 |
| full, without words in over 20% of questions | 0.191 | 0.294 | +0.026 [+0.006, +0.047] | 0.146 / 0.232 | 0.61 / 0.81 | 0.28 |
| full, without words in over 10% of questions | 0.176 | 0.291 | +0.010 [-0.009, +0.030] | 0.127 / 0.219 | 0.58 / 0.79 | 0.26 |
| full, without words in over 5% of questions | 0.158 | 0.271 | -0.007 [-0.025, +0.012] | 0.121 / 0.192 | 0.48 / 0.73 | 0.21 |
| full + quoted labels | 0.224 | 0.293 | +0.059 [+0.030, +0.089] | 0.170 / 0.274 | 0.68 / 0.88 | 0.36 |
| rows+textwin | 0.222 | 0.307 | +0.057 [+0.028, +0.087] | 0.175 / 0.264 | 0.60 / 0.84 | 0.38 |
| rows+textwin, without words in over 20% of questions | 0.219 | 0.307 | +0.053 [+0.024, +0.084] | 0.173 / 0.259 | 0.58 / 0.83 | 0.36 |
| rows+textwin, without words in over 10% of questions | 0.207 | 0.296 | +0.041 [+0.012, +0.072] | 0.161 / 0.248 | 0.57 / 0.81 | 0.32 |
| rows+textwin, without words in over 5% of questions | 0.187 | 0.292 | +0.022 [-0.008, +0.055] | 0.145 / 0.225 | 0.51 / 0.78 | 0.27 |
| rows+textwin + quoted labels | 0.223 | 0.302 | +0.058 [+0.025, +0.091] | 0.157 / 0.282 | 0.69 / 0.88 | 0.38 |
| win128/64 | 0.204 | 0.281 | +0.039 [+0.010, +0.069] | 0.166 / 0.238 | 0.60 / 0.79 | 0.30 |
| win128/64, without words in over 20% of questions | 0.204 | 0.287 | +0.038 [+0.010, +0.069] | 0.170 / 0.234 | 0.57 / 0.79 | 0.31 |
| win128/64, without words in over 10% of questions | 0.194 | 0.275 | +0.028 [-0.000, +0.059] | 0.154 / 0.230 | 0.57 / 0.79 | 0.29 |
| win128/64, without words in over 5% of questions | 0.174 | 0.273 | +0.009 [-0.018, +0.037] | 0.142 / 0.203 | 0.52 / 0.73 | 0.23 |
| win128/64 + quoted labels | 0.229 | 0.299 | +0.064 [+0.031, +0.096] | 0.173 / 0.279 | 0.68 / 0.87 | 0.38 |
| full + rows+textwin + win128/64 | 0.217 | 0.295 | +0.052 [+0.026, +0.079] | 0.173 / 0.257 | 0.60 / 0.81 | 0.36 |
| full + rows+textwin + win128/64 + quoted labels | 0.251 | 0.310 | +0.086 [+0.058, +0.115] | 0.198 / 0.299 | 0.69 / 0.87 | 0.45 |
| full + rows+textwin + win128/64 (rare question words) | 0.200 | 0.292 | +0.035 [+0.008, +0.062] | 0.153 / 0.243 | 0.60 / 0.79 | 0.32 |
| full + rows+textwin + win128/64 (rare question words) + quoted labels | 0.235 | 0.322 | +0.070 [+0.042, +0.097] | 0.174 / 0.290 | 0.70 / 0.88 | 0.40 |

### Round 7: label variants, facts, two-step

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| views | 0.217 | 0.295 | +0.052 [+0.026, +0.079] | 0.173 / 0.257 | 0.60 / 0.81 | 0.36 |
| labels in passage alone | 0.177 | 0.227 | +0.011 [-0.026, +0.050] | 0.117 / 0.230 | 0.57 / 0.73 | 0.29 |
| views + labels in passage | 0.251 | 0.310 | +0.086 [+0.058, +0.115] | 0.198 / 0.299 | 0.69 / 0.87 | 0.45 |
| labels anywhere in text alone | 0.178 | 0.264 | +0.013 [-0.019, +0.045] | 0.143 / 0.210 | 0.58 / 0.81 | 0.23 |
| views + labels anywhere in text | 0.233 | 0.312 | +0.068 [+0.042, +0.094] | 0.190 / 0.272 | 0.66 / 0.86 | 0.39 |
| labels in one table alone | 0.168 | 0.223 | +0.002 [-0.035, +0.040] | 0.102 / 0.227 | 0.57 / 0.74 | 0.27 |
| views + labels in one table | 0.251 | 0.318 | +0.085 [+0.057, +0.115] | 0.195 / 0.300 | 0.70 / 0.88 | 0.45 |
| labels + year in one table alone | 0.193 | 0.241 | +0.028 [-0.012, +0.066] | 0.124 / 0.255 | 0.61 / 0.77 | 0.34 |
| views + labels + year in one table | 0.254 | 0.322 | +0.089 [+0.060, +0.117] | 0.200 / 0.303 | 0.71 / 0.90 | 0.45 |
| views + labels in passage + text | 0.256 | 0.320 | +0.090 [+0.062, +0.119] | 0.210 / 0.296 | 0.70 / 0.90 | 0.45 |
| views + labels in passage + one table | 0.249 | 0.308 | +0.084 [+0.054, +0.113] | 0.194 / 0.298 | 0.71 / 0.88 | 0.42 |
| views + labels in passage + one table with year | 0.251 | 0.311 | +0.086 [+0.057, +0.114] | 0.197 / 0.300 | 0.71 / 0.88 | 0.43 |
| all label signals | 0.255 | 0.318 | +0.090 [+0.060, +0.119] | 0.201 / 0.304 | 0.74 / 0.90 | 0.44 |
| views/3 + all label signals/3 | 0.255 | 0.318 | +0.090 [+0.060, +0.119] | 0.201 / 0.304 | 0.74 / 0.90 | 0.44 |
| views/3 + labels in passage | 0.229 | 0.302 | +0.063 [+0.032, +0.095] | 0.169 / 0.282 | 0.66 / 0.88 | 0.40 |
| views + labels in passage + facts | 0.248 | 0.313 | +0.083 [+0.054, +0.112] | 0.198 / 0.293 | 0.69 / 0.88 | 0.45 |
| all label signals + facts | 0.257 | 0.322 | +0.092 [+0.062, +0.121] | 0.201 / 0.307 | 0.75 / 0.90 | 0.45 |
| views + labels in passage + two-step | 0.251 | 0.321 | +0.086 [+0.057, +0.115] | 0.194 / 0.302 | 0.69 / 0.87 | 0.45 |
| all label signals + two-step | 0.255 | 0.322 | +0.089 [+0.059, +0.119] | 0.201 / 0.303 | 0.71 / 0.90 | 0.44 |

### Round 8: learned weights

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| equal weights | 0.255 | 0.318 | +0.090 [+0.060, +0.119] | 0.201 / 0.304 | 0.74 / 0.90 | 0.44 |
| learned weights, out of fold: linear | 0.257 | 0.326 | +0.091 [+0.063, +0.119] | 0.209 / 0.300 | 0.70 / 0.90 | 0.45 |
| learned weights, out of fold: linear + squares | 0.255 | 0.316 | +0.089 [+0.061, +0.117] | 0.201 / 0.303 | 0.71 / 0.86 | 0.45 |

### MultiHiertt test half (single run)

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| score.py baseline (rank_bm25) | 0.111 | 0.194 | +0.000 [+0.000, +0.000] | 0.086 / 0.143 | 0.40 / 0.58 | 0.16 |
| BM25, standard word weights | 0.124 | 0.220 | +0.012 [+0.001, +0.026] | 0.101 / 0.152 | 0.40 / 0.60 | 0.21 |
| A | 0.220 | 0.277 | +0.109 [+0.083, +0.137] | 0.177 / 0.273 | 0.57 / 0.80 | 0.38 |
| B | 0.216 | 0.275 | +0.105 [+0.076, +0.135] | 0.161 / 0.284 | 0.63 / 0.82 | 0.35 |

# ConvFinQA: all runs (dev half, 63 questions)

### Frozen setups, unchanged

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| score.py baseline (rank_bm25) | 0.478 | 0.889 | +0.000 [+0.000, +0.000] | 0.436 / 0.601 | 0.75 / 0.94 | 0.29 |
| BM25, standard word weights | 0.572 | 0.952 | +0.094 [+0.040, +0.151] | 0.565 / 0.592 | 0.75 / 1.00 | 0.37 |
| A | 0.641 | 0.952 | +0.164 [+0.071, +0.257] | 0.601 / 0.762 | 0.94 / 1.00 | 0.40 |
| B | 0.636 | 0.952 | +0.158 [+0.063, +0.252] | 0.601 / 0.740 | 0.94 / 1.00 | 0.38 |

### Frozen setups, with the aligned-table reader

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| score.py baseline (rank_bm25) | 0.478 | 0.889 | +0.000 [+0.000, +0.000] | 0.457 / 0.559 | 0.69 / 0.92 | 0.29 |
| BM25, standard word weights | 0.572 | 0.952 | +0.094 [+0.040, +0.151] | 0.566 / 0.597 | 0.69 / 1.00 | 0.37 |
| A | 0.722 | 0.952 | +0.244 [+0.152, +0.339] | 0.694 / 0.827 | 1.00 / 1.00 | 0.51 |
| B | 0.658 | 0.952 | +0.180 [+0.096, +0.269] | 0.624 / 0.790 | 1.00 / 1.00 | 0.43 |

### Word pairs and views, tables not recognised

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| full, wx, up to 1-grams | 0.607 | 0.952 | +0.035 [+0.004, +0.070] | 0.610 / 0.600 | 0.75 / 1.00 | 0.41 |
| full, wx, up to 2-grams | 0.648 | 0.952 | +0.076 [-0.002, +0.151] | 0.611 / 0.755 | 0.94 / 1.00 | 0.44 |
| full, wx, up to 3-grams | 0.639 | 0.952 | +0.067 [-0.013, +0.145] | 0.586 / 0.794 | 0.94 / 1.00 | 0.44 |
| full, wx, up to 4-grams | 0.633 | 0.952 | +0.061 [-0.018, +0.137] | 0.579 / 0.794 | 0.94 / 1.00 | 0.43 |
| win128/64, wx, up to 1-grams | 0.616 | 0.952 | +0.044 [-0.031, +0.121] | 0.594 / 0.682 | 0.88 / 1.00 | 0.38 |
| win128/64, wx, up to 2-grams | 0.624 | 0.952 | +0.052 [-0.030, +0.135] | 0.601 / 0.694 | 0.94 / 1.00 | 0.35 |
| win128/64, wx, up to 3-grams | 0.603 | 0.952 | +0.031 [-0.054, +0.119] | 0.550 / 0.759 | 0.94 / 1.00 | 0.33 |
| win128/64, wx, up to 4-grams | 0.596 | 0.952 | +0.024 [-0.064, +0.115] | 0.552 / 0.725 | 0.94 / 1.00 | 0.33 |
| labels, wx, up to 1-grams | 0.609 | 0.952 | +0.037 [+0.006, +0.072] | 0.613 / 0.600 | 0.75 / 1.00 | 0.41 |
| labels, wx, up to 2-grams | 0.648 | 0.952 | +0.076 [-0.002, +0.151] | 0.611 / 0.755 | 0.94 / 1.00 | 0.44 |
| labels, wx, up to 3-grams | 0.640 | 0.952 | +0.068 [-0.013, +0.146] | 0.587 / 0.794 | 0.94 / 1.00 | 0.44 |
| labels, wx, up to 4-grams | 0.634 | 0.952 | +0.062 [-0.017, +0.137] | 0.579 / 0.794 | 0.94 / 1.00 | 0.43 |
| rows, wx, up to 1-grams | 0.609 | 0.952 | +0.037 [+0.006, +0.072] | 0.613 / 0.600 | 0.75 / 1.00 | 0.41 |
| rows, wx, up to 2-grams | 0.648 | 0.952 | +0.076 [-0.002, +0.151] | 0.611 / 0.755 | 0.94 / 1.00 | 0.44 |
| rows, wx, up to 3-grams | 0.640 | 0.952 | +0.067 [-0.013, +0.146] | 0.587 / 0.794 | 0.94 / 1.00 | 0.44 |
| rows, wx, up to 4-grams | 0.634 | 0.952 | +0.062 [-0.017, +0.137] | 0.579 / 0.794 | 0.94 / 1.00 | 0.43 |

### Views, with the table reader

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| full | 0.648 | 0.952 | +0.076 [-0.002, +0.151] | 0.616 / 0.771 | 0.92 / 1.00 | 0.44 |
| labels | 0.466 | 0.778 | -0.106 [-0.210, -0.005] | 0.493 / 0.366 | 0.46 / 0.54 | 0.33 |
| win128/64 | 0.643 | 0.952 | +0.070 [-0.015, +0.161] | 0.623 / 0.716 | 0.92 / 1.00 | 0.40 |
| rows | 0.526 | 0.952 | -0.046 [-0.125, +0.036] | 0.526 / 0.524 | 0.77 / 1.00 | 0.33 |
| rows+textwin | 0.617 | 0.952 | +0.045 [-0.042, +0.138] | 0.584 / 0.745 | 0.92 / 1.00 | 0.38 |
| rows+caption | 0.526 | 0.952 | -0.046 [-0.125, +0.036] | 0.526 / 0.524 | 0.77 / 1.00 | 0.33 |
| rows no numbers | 0.520 | 0.952 | -0.052 [-0.131, +0.027] | 0.516 / 0.534 | 0.77 / 1.00 | 0.30 |
| row windows | 0.536 | 0.952 | -0.036 [-0.121, +0.051] | 0.534 / 0.545 | 0.85 / 1.00 | 0.32 |
| sum: full + rows | 0.627 | 0.952 | +0.055 [-0.010, +0.123] | 0.626 / 0.633 | 0.85 / 1.00 | 0.43 |
| sum: full + labels | 0.580 | 0.952 | +0.008 [-0.065, +0.081] | 0.580 / 0.581 | 0.85 / 1.00 | 0.37 |
| sum: rows + labels | 0.518 | 0.937 | -0.054 [-0.141, +0.034] | 0.551 / 0.391 | 0.54 / 1.00 | 0.35 |
| sum: full + rows + labels | 0.586 | 0.952 | +0.014 [-0.056, +0.089] | 0.594 / 0.555 | 0.77 / 1.00 | 0.40 |
| sum: full + win128/64 + rows + labels | 0.604 | 0.952 | +0.032 [-0.038, +0.104] | 0.596 / 0.637 | 1.00 / 1.00 | 0.37 |
| max: full, rows, labels | 0.602 | 0.952 | +0.030 [-0.045, +0.111] | 0.596 / 0.626 | 0.92 / 1.00 | 0.35 |
| rank fusion: full, rows, labels | 0.528 | 0.952 | -0.044 [-0.125, +0.032] | 0.563 / 0.394 | 0.54 / 1.00 | 0.32 |

### Label variants, with the table reader

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| views | 0.672 | 0.952 | +0.100 [+0.017, +0.188] | 0.641 / 0.794 | 0.92 / 1.00 | 0.46 |
| labels in passage alone | 0.317 | 0.524 | -0.255 [-0.362, -0.149] | 0.350 / 0.192 | 0.23 / 0.31 | 0.17 |
| views + labels in passage | 0.666 | 0.952 | +0.094 [+0.020, +0.169] | 0.624 / 0.827 | 1.00 / 1.00 | 0.46 |
| labels anywhere in text alone | 0.322 | 0.746 | -0.250 [-0.356, -0.148] | 0.320 / 0.329 | 0.62 / 0.85 | 0.14 |
| views + labels anywhere in text | 0.662 | 0.952 | +0.089 [+0.004, +0.180] | 0.634 / 0.766 | 0.92 / 1.00 | 0.46 |
| labels in one table alone | 0.317 | 0.524 | -0.255 [-0.362, -0.149] | 0.350 / 0.192 | 0.23 / 0.31 | 0.17 |
| views + labels in one table | 0.666 | 0.952 | +0.094 [+0.020, +0.169] | 0.624 / 0.827 | 1.00 / 1.00 | 0.46 |
| labels + year in one table alone | 0.370 | 0.635 | -0.202 [-0.316, -0.087] | 0.416 / 0.192 | 0.23 / 0.31 | 0.25 |
| views + labels + year in one table | 0.722 | 0.952 | +0.150 [+0.072, +0.230] | 0.694 / 0.827 | 1.00 / 1.00 | 0.51 |
| views + labels in passage + text | 0.639 | 0.952 | +0.067 [-0.018, +0.151] | 0.607 / 0.760 | 1.00 / 1.00 | 0.43 |
| views + labels in passage + one table | 0.588 | 0.952 | +0.016 [-0.062, +0.095] | 0.572 / 0.650 | 0.85 / 1.00 | 0.37 |
| views + labels in passage + one table with year | 0.653 | 0.952 | +0.081 [+0.014, +0.151] | 0.633 / 0.732 | 0.92 / 1.00 | 0.40 |
| all label signals | 0.645 | 0.952 | +0.073 [-0.003, +0.150] | 0.624 / 0.727 | 1.00 / 1.00 | 0.40 |
| views/3 + all label signals/3 | 0.645 | 0.952 | +0.073 [-0.003, +0.150] | 0.624 / 0.727 | 1.00 / 1.00 | 0.40 |
| views/3 + labels in passage | 0.511 | 0.952 | -0.061 [-0.153, +0.029] | 0.527 / 0.447 | 0.69 / 1.00 | 0.30 |
| views + labels in passage + facts | 0.663 | 0.952 | +0.091 [+0.017, +0.165] | 0.624 / 0.812 | 1.00 / 1.00 | 0.46 |
| all label signals + facts | 0.658 | 0.952 | +0.086 [+0.014, +0.157] | 0.624 / 0.790 | 1.00 / 1.00 | 0.43 |
| views + labels in passage + two-step | 0.655 | 0.952 | +0.083 [+0.008, +0.158] | 0.609 / 0.833 | 1.00 / 1.00 | 0.46 |
| all label signals + two-step | 0.633 | 0.952 | +0.061 [-0.016, +0.138] | 0.609 / 0.727 | 1.00 / 1.00 | 0.40 |

### ConvFinQA test half (single run, table reader on)

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| score.py baseline (rank_bm25) | 0.385 | 0.857 | +0.000 [+0.000, +0.000] | 0.402 / 0.332 | 0.40 / 0.80 | 0.21 |
| BM25, standard word weights | 0.498 | 0.952 | +0.113 [+0.051, +0.173] | 0.538 / 0.370 | 0.67 / 0.93 | 0.25 |
| A | 0.696 | 0.984 | +0.311 [+0.210, +0.414] | 0.700 / 0.685 | 0.87 / 0.93 | 0.49 |
| B | 0.640 | 0.937 | +0.255 [+0.152, +0.365] | 0.626 / 0.684 | 0.87 / 0.93 | 0.44 |

# Pretrained models: all runs (dev)

Differences are against the combined setup without the same-filing step.

### MultiHiertt

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (round 2) | 0.262 | 0.326 | +0.000 [+0.000, +0.000] | 0.212 / 0.306 | 0.73 / 0.91 | 0.47 |
| BM25, rank_bm25 | 0.138 | 0.227 | -0.124 [-0.153, -0.094] | 0.121 / 0.152 | 0.40 / 0.70 | 0.22 |
| BM25, standard | 0.165 | 0.250 | -0.096 [-0.124, -0.068] | 0.146 / 0.183 | 0.52 / 0.73 | 0.25 |
| bge full alone | 0.066 | 0.146 | -0.196 [-0.227, -0.162] | 0.050 / 0.080 | 0.21 / 0.38 | 0.08 |
| 80/20 bge full + rank_bm25 | 0.083 | 0.228 | -0.179 [-0.211, -0.144] | 0.068 / 0.096 | 0.25 / 0.62 | 0.10 |
| 80/20 bge full + standard | 0.085 | 0.241 | -0.177 [-0.209, -0.142] | 0.071 / 0.097 | 0.26 / 0.73 | 0.10 |
| combined + bge full | 0.253 | 0.328 | -0.009 [-0.021, +0.003] | 0.208 / 0.293 | 0.71 / 0.90 | 0.45 |
| bge win256/0 alone | 0.095 | 0.196 | -0.167 [-0.197, -0.135] | 0.087 / 0.102 | 0.27 / 0.44 | 0.14 |
| 80/20 bge win256/0 + rank_bm25 | 0.110 | 0.235 | -0.151 [-0.182, -0.119] | 0.106 / 0.114 | 0.31 / 0.65 | 0.16 |
| 80/20 bge win256/0 + standard | 0.111 | 0.250 | -0.150 [-0.181, -0.119] | 0.107 / 0.115 | 0.32 / 0.70 | 0.15 |
| combined + bge win256/0 | 0.254 | 0.326 | -0.007 [-0.020, +0.005] | 0.212 / 0.292 | 0.70 / 0.90 | 0.46 |
| reranker only | 0.173 | 0.326 | -0.088 [-0.115, -0.060] | 0.162 / 0.183 | 0.52 / 0.91 | 0.23 |
| combined + reranker | 0.252 | 0.326 | -0.010 [-0.023, +0.003] | 0.212 / 0.287 | 0.70 / 0.91 | 0.45 |

### MultiHiertt, same-filing step

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (round 2) | 0.262 | 0.326 | +0.000 [+0.000, +0.000] | 0.212 / 0.306 | 0.73 / 0.91 | 0.47 |
| combined + reranker + same-filing | 0.263 | 0.394 | +0.002 [-0.015, +0.018] | 0.223 / 0.299 | 0.68 / 0.86 | 0.45 |
| combined + bge windows + same-filing | 0.279 | 0.404 | +0.017 [-0.002, +0.037] | 0.232 / 0.320 | 0.68 / 0.84 | 0.46 |

### ConvFinQA

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (round 2) | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| BM25, rank_bm25 | 0.478 | 0.889 | -0.306 [-0.394, -0.222] | 0.457 / 0.559 | 0.69 / 0.92 | 0.29 |
| BM25, standard | 0.572 | 0.952 | -0.211 [-0.289, -0.141] | 0.566 / 0.597 | 0.69 / 1.00 | 0.37 |
| bge full alone | 0.342 | 0.667 | -0.441 [-0.535, -0.347] | 0.320 / 0.427 | 0.62 / 0.69 | 0.19 |
| 80/20 bge full + rank_bm25 | 0.376 | 0.905 | -0.407 [-0.500, -0.319] | 0.363 / 0.427 | 0.62 / 0.92 | 0.22 |
| 80/20 bge full + standard | 0.389 | 0.921 | -0.395 [-0.488, -0.304] | 0.379 / 0.427 | 0.62 / 0.92 | 0.24 |
| combined + bge full | 0.729 | 0.952 | -0.054 [-0.089, -0.023] | 0.706 / 0.817 | 1.00 / 1.00 | 0.51 |
| bge win256/0 alone | 0.441 | 0.873 | -0.343 [-0.445, -0.239] | 0.444 / 0.428 | 0.54 / 0.92 | 0.29 |
| 80/20 bge win256/0 + rank_bm25 | 0.471 | 0.921 | -0.312 [-0.416, -0.214] | 0.479 / 0.443 | 0.54 / 0.92 | 0.33 |
| 80/20 bge win256/0 + standard | 0.488 | 0.921 | -0.296 [-0.400, -0.201] | 0.499 / 0.443 | 0.54 / 0.92 | 0.35 |
| combined + bge win256/0 | 0.731 | 0.952 | -0.052 [-0.097, -0.012] | 0.711 / 0.810 | 1.00 / 1.00 | 0.49 |
| reranker only | 0.617 | 0.952 | -0.167 [-0.258, -0.083] | 0.596 / 0.698 | 0.85 / 1.00 | 0.41 |
| combined + reranker | 0.724 | 0.952 | -0.060 [-0.113, -0.014] | 0.709 / 0.779 | 1.00 / 1.00 | 0.46 |

# Round 3: all runs (dev)

Differences are against the round 2 setup without the same-filing step.

### One chunk per passage, top 50 (ConvFinQA, then MultiHiertt)

| setup | nDCG@10 | recall@100 | difference [95%] | one / multi-hop | all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (search) | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| BAAI/bge-reranker-v2-m3 only, top 50 | 0.658 | 0.952 | -0.125 [-0.202, -0.054] | 0.620 / 0.807 | 1.00 / 1.00 | 0.46 |
| combined + BAAI/bge-reranker-v2-m3, equal weight, top 50 | 0.760 | 0.952 | -0.024 [-0.075, +0.026] | 0.742 / 0.827 | 1.00 / 1.00 | 0.57 |
| combined (search) | 0.262 | 0.326 | +0.000 [+0.000, +0.000] | 0.212 / 0.306 | 0.73 / 0.91 | 0.47 |
| BAAI/bge-reranker-v2-m3 only, top 50 | 0.236 | 0.326 | -0.026 [-0.048, -0.005] | 0.201 / 0.267 | 0.66 / 0.91 | 0.38 |
| combined + BAAI/bge-reranker-v2-m3, equal weight, top 50 | 0.259 | 0.326 | -0.003 [-0.018, +0.011] | 0.207 / 0.305 | 0.71 / 0.91 | 0.43 |

### One chunk, top 20, ConvFinQA

| setup | nDCG@10 | recall@100 | difference [95%] | one / multi-hop | all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (search) | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| BAAI/bge-reranker-v2-m3 only, top 20 | 0.678 | 0.952 | -0.105 [-0.178, -0.037] | 0.641 / 0.819 | 1.00 / 1.00 | 0.48 |
| combined + BAAI/bge-reranker-v2-m3, equal weight, top 20 | 0.758 | 0.952 | -0.026 [-0.070, +0.019] | 0.740 / 0.827 | 1.00 / 1.00 | 0.56 |

### One chunk, top 20, MultiHiertt

| setup | nDCG@10 | recall@100 | difference [95%] | one / multi-hop | all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (search) | 0.262 | 0.326 | +0.000 [+0.000, +0.000] | 0.212 / 0.306 | 0.73 / 0.91 | 0.47 |
| BAAI/bge-reranker-v2-m3 only, top 20 | 0.246 | 0.326 | -0.016 [-0.036, +0.004] | 0.207 / 0.281 | 0.69 / 0.91 | 0.40 |
| combined + BAAI/bge-reranker-v2-m3, equal weight, top 20 | 0.257 | 0.326 | -0.005 [-0.018, +0.008] | 0.201 / 0.306 | 0.74 / 0.91 | 0.42 |

### Headers and facts, top 20 (ConvFinQA, then MultiHiertt)

| setup | nDCG@10 | recall@100 | difference [95%] | one / multi-hop | all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (search) | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| focus only, top 20 | 0.703 | 0.952 | -0.080 [-0.164, -0.006] | 0.670 / 0.833 | 1.00 / 1.00 | 0.52 |
| combined + focus, equal weight, top 20 | 0.755 | 0.952 | -0.029 [-0.069, +0.008] | 0.736 / 0.827 | 1.00 / 1.00 | 0.54 |
| focus + facts only, top 20 | 0.704 | 0.952 | -0.079 [-0.163, +0.001] | 0.670 / 0.838 | 0.92 / 1.00 | 0.54 |
| combined + focus + facts, equal weight, top 20 | 0.760 | 0.952 | -0.024 [-0.066, +0.014] | 0.736 / 0.850 | 1.00 / 1.00 | 0.56 |
| combined (search) | 0.262 | 0.326 | +0.000 [+0.000, +0.000] | 0.212 / 0.306 | 0.73 / 0.91 | 0.47 |
| focus only, top 20 | 0.259 | 0.326 | -0.003 [-0.022, +0.018] | 0.216 / 0.297 | 0.70 / 0.91 | 0.44 |
| combined + focus, equal weight, top 20 | 0.275 | 0.326 | +0.013 [-0.000, +0.028] | 0.217 / 0.327 | 0.77 / 0.91 | 0.50 |
| focus + facts only, top 20 | 0.259 | 0.326 | -0.002 [-0.022, +0.017] | 0.216 / 0.298 | 0.74 / 0.91 | 0.45 |
| combined + focus + facts, equal weight, top 20 | 0.273 | 0.326 | +0.011 [-0.002, +0.026] | 0.217 / 0.323 | 0.75 / 0.91 | 0.49 |

### With the same-filing step, MultiHiertt (`score.py`)

```
none, before the same-filing step: n=146 nDCG@10=0.262 recall@100=0.326 any@100=0.890 | nDCG vs baseline +0.000 [+0.000, +0.000]
none, with the same-filing step: n=146 nDCG@10=0.286 recall@100=0.395 any@100=0.897 | nDCG vs baseline +0.024 [+0.011, +0.039]
blend, before the same-filing step: n=146 nDCG@10=0.275 recall@100=0.326 any@100=0.890 | nDCG vs baseline +0.013 [-0.000, +0.028]
blend, with the same-filing step: n=146 nDCG@10=0.290 recall@100=0.394 any@100=0.877 | nDCG vs baseline +0.029 [+0.013, +0.046]
add, before the same-filing step: n=146 nDCG@10=0.275 recall@100=0.326 any@100=0.890 | nDCG vs baseline +0.014 [+0.002, +0.026]
add, with the same-filing step: n=146 nDCG@10=0.298 recall@100=0.396 any@100=0.884 | nDCG vs baseline +0.037 [+0.019, +0.055]
ConvFinQA add: n=63 nDCG@10=0.761 recall@100=0.952 any@100=0.952 | nDCG vs baseline -0.023 [-0.063, +0.013]
```

### Passage graph, MultiHiertt

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (search) | 0.262 | 0.326 | +0.000 [+0.000, +0.000] | 0.212 / 0.306 | 0.73 / 0.91 | 0.47 |
| names, score as is, alpha 0.15 | 0.255 | 0.342 | -0.007 [-0.016, +0.004] | 0.208 / 0.297 | 0.70 / 0.91 | 0.47 |
| names, score as is, alpha 0.5 | 0.183 | 0.347 | -0.079 [-0.104, -0.055] | 0.144 / 0.217 | 0.61 / 0.87 | 0.29 |
| names, score as is, alpha 0.5, added to the search score | 0.257 | 0.343 | -0.005 [-0.015, +0.005] | 0.215 / 0.293 | 0.70 / 0.92 | 0.47 |
| names, score as is, alpha 0.85 | 0.053 | 0.307 | -0.208 [-0.247, -0.170] | 0.060 / 0.047 | 0.17 / 0.74 | 0.07 |
| names, top-heavy start, alpha 0.15 | 0.265 | 0.365 | +0.003 [-0.003, +0.011] | 0.208 / 0.315 | 0.70 / 0.92 | 0.47 |
| names, top-heavy start, alpha 0.5 | 0.275 | 0.369 | +0.013 [+0.000, +0.027] | 0.214 / 0.329 | 0.73 / 0.90 | 0.47 |
| names, top-heavy start, alpha 0.5, added to the search score | 0.260 | 0.338 | -0.001 [-0.007, +0.005] | 0.210 / 0.306 | 0.73 / 0.92 | 0.47 |
| names, top-heavy start, alpha 0.85 | 0.236 | 0.354 | -0.025 [-0.049, -0.002] | 0.187 / 0.280 | 0.60 / 0.87 | 0.40 |
| rare words, score as is, alpha 0.15 | 0.246 | 0.326 | -0.015 [-0.026, -0.005] | 0.205 / 0.283 | 0.70 / 0.90 | 0.44 |
| rare words, score as is, alpha 0.5 | 0.179 | 0.331 | -0.082 [-0.107, -0.058] | 0.156 / 0.200 | 0.62 / 0.86 | 0.23 |
| rare words, score as is, alpha 0.5, added to the search score | 0.248 | 0.328 | -0.014 [-0.025, -0.002] | 0.208 / 0.283 | 0.69 / 0.91 | 0.44 |
| rare words, score as is, alpha 0.85 | 0.061 | 0.330 | -0.201 [-0.237, -0.166] | 0.073 / 0.049 | 0.22 / 0.83 | 0.05 |
| rare words, top-heavy start, alpha 0.15 | 0.262 | 0.360 | +0.001 [-0.007, +0.009] | 0.211 / 0.309 | 0.71 / 0.90 | 0.45 |
| rare words, top-heavy start, alpha 0.5 | 0.259 | 0.363 | -0.003 [-0.017, +0.014] | 0.205 / 0.307 | 0.69 / 0.88 | 0.43 |
| rare words, top-heavy start, alpha 0.5, added to the search score | 0.250 | 0.337 | -0.011 [-0.019, -0.003] | 0.206 / 0.290 | 0.70 / 0.91 | 0.43 |
| rare words, top-heavy start, alpha 0.85 | 0.242 | 0.363 | -0.019 [-0.039, +0.002] | 0.195 / 0.285 | 0.65 / 0.86 | 0.42 |
| bge vectors, score as is, alpha 0.15 | 0.243 | 0.309 | -0.018 [-0.029, -0.007] | 0.188 / 0.293 | 0.71 / 0.86 | 0.43 |
| bge vectors, score as is, alpha 0.5 | 0.093 | 0.303 | -0.169 [-0.201, -0.137] | 0.056 / 0.125 | 0.38 / 0.83 | 0.12 |
| bge vectors, score as is, alpha 0.5, added to the search score | 0.248 | 0.311 | -0.013 [-0.024, -0.002] | 0.197 / 0.294 | 0.71 / 0.87 | 0.44 |
| bge vectors, score as is, alpha 0.85 | 0.017 | 0.281 | -0.244 [-0.279, -0.210] | 0.012 / 0.022 | 0.06 / 0.81 | 0.01 |
| bge vectors, top-heavy start, alpha 0.15 | 0.261 | 0.336 | -0.000 [-0.005, +0.005] | 0.210 / 0.308 | 0.73 / 0.90 | 0.47 |
| bge vectors, top-heavy start, alpha 0.5 | 0.254 | 0.324 | -0.008 [-0.018, +0.002] | 0.203 / 0.299 | 0.71 / 0.84 | 0.46 |
| bge vectors, top-heavy start, alpha 0.5, added to the search score | 0.256 | 0.328 | -0.005 [-0.013, +0.002] | 0.209 / 0.299 | 0.73 / 0.91 | 0.45 |
| bge vectors, top-heavy start, alpha 0.85 | 0.192 | 0.309 | -0.070 [-0.091, -0.049] | 0.141 / 0.237 | 0.57 / 0.83 | 0.32 |

### Passage graph, ConvFinQA

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (search) | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| names, score as is, alpha 0.15 | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| names, score as is, alpha 0.5 | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| names, score as is, alpha 0.5, added to the search score | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| names, score as is, alpha 0.85 | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| names, top-heavy start, alpha 0.15 | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| names, top-heavy start, alpha 0.5 | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| names, top-heavy start, alpha 0.5, added to the search score | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| names, top-heavy start, alpha 0.85 | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| rare words, score as is, alpha 0.15 | 0.779 | 0.952 | -0.004 [-0.031, +0.021] | 0.775 / 0.795 | 1.00 / 1.00 | 0.59 |
| rare words, score as is, alpha 0.5 | 0.762 | 0.952 | -0.022 [-0.069, +0.026] | 0.770 / 0.731 | 1.00 / 1.00 | 0.59 |
| rare words, score as is, alpha 0.5, added to the search score | 0.783 | 0.952 | -0.001 [-0.028, +0.025] | 0.779 / 0.795 | 1.00 / 1.00 | 0.59 |
| rare words, score as is, alpha 0.85 | 0.339 | 0.952 | -0.444 [-0.546, -0.340] | 0.357 / 0.272 | 0.54 / 1.00 | 0.13 |
| rare words, top-heavy start, alpha 0.15 | 0.785 | 0.952 | +0.001 [-0.016, +0.019] | 0.768 / 0.849 | 1.00 / 1.00 | 0.60 |
| rare words, top-heavy start, alpha 0.5 | 0.786 | 0.952 | +0.002 [-0.022, +0.025] | 0.783 / 0.795 | 1.00 / 1.00 | 0.60 |
| rare words, top-heavy start, alpha 0.5, added to the search score | 0.779 | 0.952 | -0.005 [-0.026, +0.016] | 0.776 / 0.792 | 1.00 / 1.00 | 0.59 |
| rare words, top-heavy start, alpha 0.85 | 0.754 | 0.952 | -0.030 [-0.076, +0.014] | 0.761 / 0.728 | 0.92 / 1.00 | 0.59 |
| bge vectors, score as is, alpha 0.15 | 0.751 | 0.952 | -0.033 [-0.063, -0.004] | 0.733 / 0.820 | 1.00 / 1.00 | 0.56 |
| bge vectors, score as is, alpha 0.5 | 0.476 | 0.952 | -0.308 [-0.388, -0.224] | 0.436 / 0.629 | 0.92 / 1.00 | 0.25 |
| bge vectors, score as is, alpha 0.5, added to the search score | 0.751 | 0.952 | -0.032 [-0.063, -0.004] | 0.734 / 0.818 | 1.00 / 1.00 | 0.57 |
| bge vectors, score as is, alpha 0.85 | 0.037 | 0.857 | -0.747 [-0.818, -0.674] | 0.040 / 0.024 | 0.08 / 1.00 | 0.00 |
| bge vectors, top-heavy start, alpha 0.15 | 0.778 | 0.952 | -0.006 [-0.021, +0.006] | 0.766 / 0.824 | 1.00 / 1.00 | 0.59 |
| bge vectors, top-heavy start, alpha 0.5 | 0.754 | 0.952 | -0.029 [-0.057, -0.006] | 0.736 / 0.824 | 1.00 / 1.00 | 0.57 |
| bge vectors, top-heavy start, alpha 0.5, added to the search score | 0.771 | 0.952 | -0.012 [-0.032, +0.003] | 0.758 / 0.822 | 1.00 / 1.00 | 0.59 |
| bge vectors, top-heavy start, alpha 0.85 | 0.662 | 0.952 | -0.122 [-0.178, -0.064] | 0.661 / 0.666 | 0.92 / 1.00 | 0.51 |

### Column and section pieces, MultiHiertt

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (search) | 0.262 | 0.326 | +0.000 [+0.000, +0.000] | 0.212 / 0.306 | 0.73 / 0.91 | 0.47 |
| columns alone | 0.154 | 0.235 | -0.108 [-0.138, -0.081] | 0.100 / 0.202 | 0.47 / 0.70 | 0.25 |
| combined + columns | 0.255 | 0.322 | -0.007 [-0.015, +0.002] | 0.205 / 0.299 | 0.69 / 0.90 | 0.45 |
| combined + half columns | 0.262 | 0.324 | +0.000 [-0.005, +0.007] | 0.211 / 0.308 | 0.71 / 0.90 | 0.49 |
| sections alone | 0.172 | 0.249 | -0.090 [-0.117, -0.064] | 0.118 / 0.219 | 0.56 / 0.73 | 0.26 |
| combined + sections | 0.254 | 0.319 | -0.008 [-0.016, -0.000] | 0.208 / 0.295 | 0.69 / 0.90 | 0.45 |
| combined + half sections | 0.258 | 0.324 | -0.003 [-0.008, +0.001] | 0.207 / 0.304 | 0.71 / 0.90 | 0.47 |
| columns and sections alone | 0.177 | 0.247 | -0.085 [-0.112, -0.059] | 0.122 / 0.226 | 0.55 / 0.71 | 0.27 |
| combined + columns and sections | 0.254 | 0.319 | -0.007 [-0.016, +0.001] | 0.207 / 0.296 | 0.69 / 0.90 | 0.45 |
| combined + half columns and sections | 0.260 | 0.324 | -0.002 [-0.008, +0.005] | 0.210 / 0.305 | 0.71 / 0.90 | 0.48 |

### Column and section pieces, ConvFinQA

| setup | nDCG@10 | recall@100 | nDCG vs baseline [95%] | one / multi-hop nDCG | multi-hop: all facts @10 / @100 | P@1 |
|---|---:|---:|---|---|---|---:|
| combined (search) | 0.784 | 0.952 | +0.000 [+0.000, +0.000] | 0.777 / 0.810 | 1.00 / 1.00 | 0.60 |
| columns alone | 0.494 | 0.825 | -0.289 [-0.380, -0.201] | 0.526 / 0.371 | 0.46 / 0.62 | 0.32 |
| combined + columns | 0.748 | 0.952 | -0.036 [-0.067, -0.007] | 0.753 / 0.727 | 0.92 / 1.00 | 0.54 |
| combined + half columns | 0.768 | 0.952 | -0.015 [-0.039, +0.005] | 0.773 / 0.749 | 1.00 / 1.00 | 0.57 |
| sections alone | 0.505 | 0.825 | -0.279 [-0.369, -0.186] | 0.537 / 0.379 | 0.46 / 0.62 | 0.35 |
| combined + sections | 0.748 | 0.952 | -0.036 [-0.069, -0.007] | 0.754 / 0.722 | 0.92 / 1.00 | 0.56 |
| combined + half sections | 0.771 | 0.952 | -0.013 [-0.034, +0.004] | 0.776 / 0.749 | 1.00 / 1.00 | 0.57 |
| columns and sections alone | 0.491 | 0.825 | -0.293 [-0.382, -0.205] | 0.521 / 0.374 | 0.46 / 0.62 | 0.32 |
| combined + columns and sections | 0.747 | 0.952 | -0.036 [-0.067, -0.007] | 0.754 / 0.722 | 0.92 / 1.00 | 0.54 |
| combined + half columns and sections | 0.766 | 0.952 | -0.017 [-0.040, +0.003] | 0.771 / 0.749 | 1.00 / 1.00 | 0.57 |

# Round 4: all runs

### Idea 1, against the starting setup

| Idea | Setup | MultiHiertt nDCG@10 | difference [95%] | recall@100 | ConvFinQA nDCG@10 | difference [95%] | recall@100 | pieces per passage |
|---|---|---:|---|---:|---:|---|---:|---:|
|  | starting setup | 0.263 | +0.000 [+0.000, +0.000] | 0.335 | 0.769 | +0.000 [+0.000, +0.000] | 0.952 | 12 / 14 |
| 1 | text and numbers cleaned | 0.259 | -0.003 [-0.014, +0.007] | 0.333 | 0.765 | -0.005 [-0.023, +0.013] | 0.952 | 12 / 14 |

### Ideas 2 to 5 alone, against the cleaned setup

| Idea | Setup | MultiHiertt nDCG@10 | difference [95%] | recall@100 | ConvFinQA nDCG@10 | difference [95%] | recall@100 | pieces per passage |
|---|---|---:|---|---:|---:|---|---:|---:|
| 2 | rows removed, text only | 0.230 | -0.029 [-0.042, -0.016] | 0.313 | 0.734 | -0.030 [-0.067, +0.004] | 0.952 | 5 / 9 |
| 2 | + embeddings of rows | 0.260 | +0.001 [-0.008, +0.010] | 0.337 | 0.757 | -0.007 [-0.028, +0.010] | 0.968 | 12 / 14 |
| 2 | + embeddings of rows and text | 0.261 | +0.002 [-0.007, +0.010] | 0.339 | 0.767 | +0.002 [-0.018, +0.022] | 0.968 | 12 / 14 |
| 3 | caption on every row | 0.259 | -0.000 [-0.006, +0.005] | 0.332 | 0.763 | -0.002 [-0.006, +0.000] | 0.952 | 12 / 14 |
| 3 | caption, section, unit and years on every row | 0.255 | -0.004 [-0.009, +0.001] | 0.335 | 0.757 | -0.008 [-0.022, +0.000] | 0.952 | 12 / 14 |
| 3 | + one summary per table | 0.252 | -0.007 [-0.014, -0.001] | 0.330 | 0.748 | -0.017 [-0.042, +0.005] | 0.952 | 13 / 15 |
| 4a | row groups instead of rows | 0.252 | -0.007 [-0.015, +0.001] | 0.316 | 0.750 | -0.015 [-0.034, -0.001] | 0.952 | 7 / 10 |
| 4a | row groups compete with rows | 0.258 | -0.002 [-0.005, +0.001] | 0.330 | 0.765 | +0.000 [+0.000, +0.000] | 0.952 | 13 / 16 |
| 4a | + row groups as a separate score | 0.254 | -0.005 [-0.011, +0.000] | 0.330 | 0.748 | -0.016 [-0.042, +0.005] | 0.952 | 13 / 16 |
| 4b | columns instead of rows | 0.250 | -0.009 [-0.019, +0.000] | 0.320 | 0.758 | -0.007 [-0.022, +0.005] | 0.952 | 9 / 12 |
| 4b | columns compete with rows | 0.258 | -0.001 [-0.007, +0.004] | 0.334 | 0.764 | -0.001 [-0.002, +0.000] | 0.952 | 15 / 17 |
| 4b | + columns as a separate score | 0.253 | -0.006 [-0.014, +0.001] | 0.330 | 0.747 | -0.018 [-0.042, +0.002] | 0.952 | 15 / 17 |
| 5 | + a quarter of the other kind | 0.256 | -0.004 [-0.009, +0.001] | 0.334 | 0.763 | -0.001 [-0.007, +0.003] | 0.952 | 12 / 14 |
| 5 | + half of the other kind | 0.250 | -0.009 [-0.016, -0.003] | 0.331 | 0.766 | +0.001 [-0.005, +0.007] | 0.952 | 12 / 14 |
| 5 | table and text added in full | 0.248 | -0.011 [-0.020, -0.003] | 0.327 | 0.744 | -0.020 [-0.044, -0.000] | 0.952 | 12 / 14 |

### Best version of each idea, added one by one

| Idea | Setup | MultiHiertt nDCG@10 | difference [95%] | recall@100 | ConvFinQA nDCG@10 | difference [95%] | recall@100 | pieces per passage |
|---|---|---:|---|---:|---:|---|---:|---:|
| 2 | + embeddings of rows and text | 0.261 | +0.002 [-0.007, +0.010] | 0.339 | 0.767 | +0.002 [-0.018, +0.022] | 0.968 | 12 / 14 |
| 4a | + row groups compete with rows | 0.258 | -0.002 [-0.005, +0.001] | 0.330 | 0.765 | +0.000 [+0.000, +0.000] | 0.952 | 13 / 16 |
| 4b | + columns compete with rows | 0.258 | -0.001 [-0.007, +0.004] | 0.334 | 0.764 | -0.001 [-0.002, +0.000] | 0.952 | 15 / 17 |
| 3 | + caption on every row | 0.259 | -0.000 [-0.006, +0.005] | 0.332 | 0.763 | -0.002 [-0.006, +0.000] | 0.952 | 12 / 14 |
| 5 | + a quarter of the other kind | 0.256 | -0.004 [-0.009, +0.001] | 0.334 | 0.763 | -0.001 [-0.007, +0.003] | 0.952 | 12 / 14 |

Kept: nothing

### The combination, and what each kept idea adds to it

| Idea | Setup | MultiHiertt nDCG@10 | difference [95%] | recall@100 | ConvFinQA nDCG@10 | difference [95%] | recall@100 | pieces per passage |
|---|---|---:|---|---:|---:|---|---:|---:|
|  | combination | 0.259 | +0.000 [+0.000, +0.000] | 0.333 | 0.765 | +0.000 [+0.000, +0.000] | 0.952 | 12 / 14 |

### Final check, tatqa

| Setup | nDCG@10 | difference [95%] | recall@100 | correct first | any correct in top 10 |
|---|---:|---|---:|---:|---:|
| BM25, rank_bm25, whole passages | 0.433 | +0.000 [+0.000, +0.000] | 0.845 | 0.30 | 0.59 |
| BM25, standard weights and word pairs, whole passages | 0.591 | +0.158 [+0.130, +0.187] | 0.938 | 0.45 | 0.75 |
| starting setup | 0.653 | +0.220 [+0.188, +0.252] | 0.954 | 0.51 | 0.81 |
| frozen combination | 0.663 | +0.230 [+0.199, +0.262] | 0.954 | 0.53 | 0.82 |

### Final check, finqa

| Setup | nDCG@10 | difference [95%] | recall@100 | correct first | any correct in top 10 |
|---|---:|---|---:|---:|---:|
| BM25, rank_bm25, whole passages | 0.459 | +0.000 [+0.000, +0.000] | 0.895 | 0.30 | 0.65 |
| BM25, standard weights and word pairs, whole passages | 0.625 | +0.167 [+0.131, +0.204] | 0.974 | 0.45 | 0.81 |
| starting setup | 0.699 | +0.240 [+0.202, +0.279] | 0.983 | 0.54 | 0.87 |
| frozen combination | 0.697 | +0.239 [+0.202, +0.276] | 0.977 | 0.53 | 0.88 |

### All ideas together, multiheirtt

### multiheirtt: all ideas together

| Setup | nDCG@10 | difference [95%] | recall@100 |
|---|---:|---|---:|
| current setup | 0.259 | | 0.333 |
| all pieces in one pool, captions, table and text bonus | 0.248 | -0.012 [-0.020, -0.003] | 0.330 |
| the same + embeddings | 0.266 | +0.006 [-0.004, +0.016] | 0.335 |
| every signal added, equal weight | 0.224 | -0.035 [-0.059, -0.014] | 0.323 |
| every signal added, shared weight of 1 | 0.248 | -0.011 [-0.023, -0.000] | 0.330 |
| every signal by rank fusion | 0.184 | -0.076 [-0.103, -0.050] | 0.304 |
| only the table signals, no labels or nearby words | 0.194 | -0.065 [-0.093, -0.040] | 0.297 |

| Signal alone | finds a correct passage in its top 10 | of these, missed by the current setup |
|---|---:|---:|
| current setup | 108 of 146 | |
| text windows | 60 | 4 |
| rows | 75 | 4 |
| row groups | 70 | 3 |
| columns | 69 | 2 |
| table summaries | 77 | 5 |
| embeddings | 87 | 9 |
| any of them | | 17 |

### All ideas together, convfinqa

| Setup | nDCG@10 | difference [95%] | recall@100 |
|---|---:|---|---:|
| current setup | 0.765 | | 0.952 |
| all pieces in one pool, captions, table and text bonus | 0.760 | -0.005 [-0.012, +0.001] | 0.952 |
| the same + embeddings | 0.754 | -0.010 [-0.042, +0.019] | 0.968 |
| every signal added, equal weight | 0.667 | -0.098 [-0.164, -0.040] | 0.968 |
| every signal added, shared weight of 1 | 0.743 | -0.022 [-0.060, +0.012] | 0.968 |
| every signal by rank fusion | 0.545 | -0.220 [-0.310, -0.132] | 0.952 |
| only the table signals, no labels or nearby words | 0.629 | -0.136 [-0.215, -0.061] | 0.968 |

| Signal alone | finds a correct passage in its top 10 | of these, missed by the current setup |
|---|---:|---:|
| current setup | 59 of 63 | |
| text windows | 45 | 0 |
| rows | 42 | 1 |
| row groups | 40 | 0 |
| columns | 41 | 0 |
| table summaries | 42 | 0 |
| embeddings | 52 | 0 |
| any of them | | 1 |

### Table formats, embeddings only

ConvFinQA first, then MultiHiertt.


| Table format (text windows are always included) | nDCG@10 | difference [95%] | recall@100 |
|---|---:|---|---:|
| raw markup, 128-word windows | 0.523 | | 0.984 |
| rows as key-value | 0.627 | +0.103 [+0.017, +0.200] | 0.937 |
| rows with caption | 0.601 | +0.078 [+0.009, +0.152] | 0.952 |
| rows with caption, section, unit and years | 0.581 | +0.058 [-0.012, +0.130] | 0.968 |
| row groups | 0.578 | +0.054 [-0.026, +0.144] | 0.968 |
| columns | 0.596 | +0.072 [-0.010, +0.163] | 0.905 |
| table summaries | 0.490 | -0.034 [-0.110, +0.043] | 0.937 |
| rows, row groups and columns | 0.643 | +0.120 [+0.033, +0.214] | 0.968 |

| Table format (text windows are always included) | nDCG@10 | difference [95%] | recall@100 |
|---|---:|---|---:|
| raw markup, 128-word windows | 0.114 | | 0.230 |
| rows as key-value | 0.179 | +0.065 [+0.036, +0.093] | 0.270 |
| rows with caption | 0.150 | +0.036 [+0.013, +0.061] | 0.240 |
| rows with caption, section, unit and years | 0.151 | +0.037 [+0.017, +0.059] | 0.250 |
| row groups | 0.146 | +0.032 [+0.012, +0.052] | 0.232 |
| columns | 0.131 | +0.017 [-0.007, +0.041] | 0.229 |
| table summaries | 0.106 | -0.009 [-0.027, +0.010] | 0.207 |
| rows, row groups and columns | 0.187 | +0.073 [+0.044, +0.101] | 0.261 |

