# Experiment log: what we tried, why, and what happened

Goal: find the right passages for questions about financial tables, on MultiHiertt and ConvFinQA.
All scores are nDCG@10 on the development questions unless a row says "test". Higher is better, 1.0 is perfect.
Difference ranges and every variant are in [RESULTS.md](RESULTS.md). Gains under about 0.02 may be chance: several hundred setups were
compared on the same 146 and 63 questions.

## Why the scores are low

These five problems are the reason for almost every experiment below.

| | Problem | Example |
|---|---|---|
| **P1** | **The question is ambiguous.** No company, and often no year. | "In which section the sum of Net sales has the highest value?" At least 137 passages have a "Net sales" row. |
| **P2** | **The context was cut off.** The organisers' split separates a table from its title or its introduction. | BlackRock's table begins with "Beginning balance"; the sentence that says which balance is at the end of another passage. |
| **P3** | **The split hides the table.** One long passage mixes tables and text, so a matching row is diluted. Some passages even join two companies' reports. | NVIDIA's notes follow Con Edison's in one passage. |
| **P4** | **Numbers and symbols are inconsistent.** Units, brackets, footnote marks, broken characters. | In ConvFinQA a dash became "2014" and "company's" became "company 2019s". |
| **P5** | **Tables have several levels.** A row means nothing without the heading above it. | "Active" appears under both "Equity" and "Fixed income". |

A sixth problem is in the labels, and no search can fix it: MultiHiertt marks whole report sections as correct. 54% of its correct
passages hold under a third of the question's words.

## Round 1: splitting, wording and multi-hop search

Start: the project's BM25, 0.138 on MultiHiertt and 0.478 on ConvFinQA.

| Experiment | Problem | Why we tried it | Before | After (MultiHiertt) | What we learned |
|---|---|---|---:|---:|---|
| Standard BM25 word weights | | The library gives words such as "the" too much weight | 0.138 | **0.165** | Kept. ConvFinQA 0.478 to 0.572 |
| Stemming ("sales" to "sale") | | Match different word forms | 0.167 | 0.133 | Hurts: labels are quoted exactly |
| Word pairs | P1 | "net sales" is more precise than "net" and "sales" | 0.167 | **0.196** | Kept |
| Tables only | P3 | Tables hold most answers | 0.133 | 0.119 | Hurts: 36% of correct passages have no table |
| Tables apart from text | P3 | Stop text from diluting the table | 0.133 | 0.156 | Helps |
| 128 words, 64 overlap | P2, P3 | Small pieces, nothing cut in half | 0.133 | **0.174** | Kept. 256 words is worse (0.149) |
| Each table row as text | P3, P5 | A row with its headers can be matched alone | 0.196 | **0.209** | Kept |
| Line before the table on each row | P2 | Give the row its context back | 0.209 | 0.208 | No gain |
| Several views added up | P3 | Different questions need different pieces | 0.196 | **0.226** | Kept |
| Quoted row labels and year in one table | P1 | Questions quote row labels word for word | 0.217 | **0.254** | Kept. Largest single gain |
| Split the question, search each fact | | Multi-hop questions ask for two things | 0.209 | 0.216 | Too small to trust |
| Two-step search | P2 | Use words of the first result to find the rest | 0.209 | 0.212 | Finds more passages, ranks them no better |
| Cached keywords from a language model | P1 | Add missing terms | 0.133 | 0.110 | Hurts: the keywords are too general |

**Test score, one run: MultiHiertt 0.111 to 0.220, ConvFinQA 0.385 to 0.696.**

## Round 2: questions, data and embeddings

Start: 0.254 on MultiHiertt, 0.722 on ConvFinQA.

| Experiment | Problem | Why we tried it | MultiHiertt | ConvFinQA | What we learned |
|---|---|---|---:|---:|---|
| Question words close together (16 words) | P3 | Long passages match by accident | 0.259 | **0.771** | Kept |
| + half score without the question's year | P1 | The year is often the only clue | 0.262 | **0.784** | Kept |
| + move up passages from the same filing as the top 3 | P2 | The labels cover whole sections | **0.286** | 0.785 | Kept for MultiHiertt only. Uses dev labels, scored out of fold |
| Made-up answer tables (HyDE) | P1 | A guess may be closer to the real table | 0.266 | 0.792 | Not counted: the model may remember the real filing |
| Question type routing, part weights | P1 | Different questions, different search | 0.260 | 0.710 | No reliable gain |
| BM25 per field, synonyms, generated text | P5 | Treat labels, headers and text differently | about 0.254 | | No gain |
| Embeddings trained on our passages | P1 | Match meaning, not words | 0.256 | 0.754 | No gain on both |
| Pretrained embeddings, `bge-small` | P1 | Same, with a real model | 0.254 | 0.731 | Hurts. Alone: 0.095 and 0.441 |
| 80/20 mix of embeddings and BM25 | | The project's setting | 0.111 | 0.488 | BM25 alone is better: 0.165 and 0.572 |

## Round 3: rerankers and ideas from papers

Start: 0.262 on MultiHiertt (before the same-filing step), 0.784 on ConvFinQA.

| Experiment | Problem | Why we tried it | MultiHiertt | ConvFinQA | What we learned |
|---|---|---|---:|---:|---|
| Small reranker, MiniLM | P1 | Reads question and passage together | 0.252 | 0.724 | Hurts |
| Strong reranker, `bge-reranker-v2-m3` | P1 | Used by another project | 0.259 | 0.760 | No gain |
| Same, shown tables with their headers | P2, P5 | It could not see which year a number belonged to | **0.275** | 0.755 | Helps MultiHiertt only |
| + same-filing step | P2 | Both helped | **0.298** | | Best MultiHiertt dev score; +0.012 over 0.286 is unproven |
| Split questions at reranking only | | A paper reports gains | 0.273 | 0.760 | No gain |
| Graph of similar passages (T-RAG paper) | P2 | Link related passages without labels | 0.275 | 0.784 | Links by names help a little |
| Column and section labels (MixRAG paper) | P5 | Describe columns as well as rows | 0.262 | 0.768 | No gain |
| Another project's full pipeline, re-created | | It reports 0.776 and 0.759 | 0.133 | 0.585 | Its scoring leaves out failed questions |

## Round 4: your table ideas, in a new clean package

Code: [`table_search/`](table_search/README.md). Versions and the keep rule were fixed before scoring: gain at least 0.003 on average, lose no more than
0.005 on either dataset. The new code starts at 0.263 and 0.769, close to the old code's 0.262 and 0.784.

| Idea | Problem | Why we tried it | Best version | MultiHiertt | ConvFinQA | What we learned |
|---|---|---|---|---:|---:|---|
| Starting setup | | Table rows, text windows, labels, nearby words, year | | 0.263 | 0.769 | |
| 1. Clean numbers and text | P4 | False years and broken words mislead the search | | 0.259 | 0.765 | No real change. Kept, because the text is now right |
| 2. Rows as key-value | P3, P5 | A clear meaning for each row | **already in the setup** | **0.259** | **0.765** | Removing rows costs 0.029 and 0.030, so they matter |
| 2. Embeddings of rows and text | P1 | Match meaning, not only words | added at half weight | 0.261 | 0.767 | Within chance |
| 3. Caption, section, unit, years on every row | P2 | Rows lose their context | caption only | 0.259 | 0.763 | No gain. Most captions here are guessed from the line above |
| 3. One summary per table | P2, P5 | A row cannot show what else is in the table | | 0.252 | 0.748 | Hurts |
| 4a. Row groups | P5 | Keep a heading and its subtotal together | compete with rows | 0.258 | 0.765 | No gain. Instead of rows: 0.252, 0.750 with about a third fewer pieces |
| 4b. Columns with values | P5 | "Total of everything in 2017" is a column | compete with rows | 0.258 | 0.764 | No gain, about 3 more pieces per passage |
| 5. Table and text scored together | P3 | Some answers need both | a quarter of the other kind | 0.256 | 0.763 | No gain; more bonus is worse on MultiHiertt |
| 6. Table continuation | P3 | Tables run over pages | | | | Not testable: page breaks are not in this data |

**No new version passed the rule, so there was nothing to combine.** The likely reason: the quoted-label score, nearby words and rows already use the same information,
and the questions that still fail are ambiguous (P1) or have unrelated labels, which no table format can fix.

### Final check on data never used before

The setup was frozen and committed first. One run each, all labelled questions.

| nDCG@10 | TAT-QA (498) | FinQA (344) |
|---|---:|---:|
| BM25 as in the project (`rank_bm25`, whole passages) | 0.433 | 0.459 |
| BM25, standard word weights and word pairs | 0.591 | 0.625 |
| Starting setup | 0.653 | 0.699 |
| **Frozen setup (cleaned)** | **0.663** | **0.697** |
| Gain over the project's BM25 [95%] | +0.230 [+0.199, +0.262] | +0.239 [+0.202, +0.276] |

**The setup works on new data.** Most of the gain comes from the simplest change, standard word weights with word pairs. FinQA uses the same documents
as ConvFinQA, so TAT-QA is the cleaner check. No reranker and no embeddings are used here.

### Does the table format matter to embeddings alone?

Why: in the full setup, word matching can hide what embeddings gain. `bge-small`, text windows always included, difference against raw markup.

| Table format | MultiHiertt | difference [95%] | ConvFinQA | difference [95%] |
|---|---:|---|---:|---|
| Raw table markup | 0.114 | | 0.523 | |
| **Rows as key-value** | **0.179** | +0.065 [+0.036, +0.093] | **0.627** | +0.103 [+0.017, +0.200] |
| Rows with caption | 0.150 | +0.036 [+0.013, +0.061] | 0.601 | +0.078 [+0.009, +0.152] |
| Rows with caption, section, unit and years | 0.151 | +0.037 [+0.017, +0.059] | 0.581 | +0.058 [-0.012, +0.130] |
| Row groups | 0.146 | +0.032 [+0.012, +0.052] | 0.578 | +0.054 [-0.026, +0.144] |
| Columns | 0.131 | +0.017 [-0.007, +0.041] | 0.596 | +0.072 [-0.010, +0.163] |
| Table summaries | 0.106 | -0.009 [-0.027, +0.010] | 0.490 | -0.034 [-0.110, +0.043] |
| **Rows, row groups and columns together** | **0.187** | +0.073 [+0.044, +0.101] | **0.643** | +0.120 [+0.033, +0.214] |

**Key-value rows are clearly better than raw tables for embeddings, on both datasets.** Adding groups and columns is highest on both, but its lead over rows alone is small.
Captions made rows worse here, probably because most of them are guessed from the line above the table.

### All ideas at once, as an ensemble

Why: signals that are weak alone can help together, if they find different passages.

| Combination | MultiHiertt | ConvFinQA |
|---|---:|---:|
| Current setup | 0.259 | 0.765 |
| All pieces in one pool, with captions and the table and text bonus | 0.248 | 0.760 |
| The same + embeddings | 0.266 | 0.754 |
| Every signal added, equal weight | 0.224 | 0.667 |
| Every signal added, sharing one weight | 0.248 | 0.743 |
| Rank fusion of every signal | 0.184 | 0.545 |

No combination beats the current setup on both. The two datasets differ in why:

| | MultiHiertt | ConvFinQA |
|---|---:|---:|
| Questions with no correct passage in the top 10 | 38 of 146 | 4 of 63 |
| Of these, found by at least one table signal | 17 | 1 |
| Of these, found by embeddings | 9 | 0 |

On MultiHiertt the signals do find different passages, but simple adding cannot tell when to trust them. The 17 is a best case: it assumes the right signal is
always known. It also counts any passage with a correct label, which on MultiHiertt often does not hold the answer.

## Round 5: a full-length reranker on Colab

Why: the correct passage is usually in the top 10 but first for only about half the questions. Code: `src/run_table_rerank.py` on the branch
`worktree-long-context-colab`. The reranker reads the 100 best passages of the frozen setup, up to 2,048 tokens each.

Checked from the raw files of the run (Tesla T4, half precision, batch size 4). Scores are mixed half and half with the search. This mix was the best
one for both models on ConvFinQA and MultiHiertt.

| nDCG@10 | Questions | Search only | + BGE, top 100 | BGE's own gain [95%] | + BGE, top 30 |
|---|---:|---:|---:|---|---:|
| TAT-QA | 498 | 0.663 | **0.678** | +0.015 [+0.003, +0.027] | **0.678** |
| FinQA | 344 | 0.697 | **0.731** | +0.034 [+0.015, +0.053] | 0.722 |
| MultiHiertt | 146 | 0.259 | **0.274** | +0.015 [+0.001, +0.029] | **0.274** |
| ConvFinQA | 63 | 0.765 | 0.762 | -0.003 [-0.046, +0.037] | 0.773 |

**BGE adds a small, real gain on three datasets, and 30 passages keep nearly all of it.** Thirty was also the best depth on the two development
datasets. The reranker alone is below the search on all four.

### BGE against Qwen3-Reranker-0.6B, top 100, same questions

| nDCG@10 | Questions | Search | BGE | Qwen | Both | Qwen against BGE [95%] |
|---|---:|---:|---:|---:|---:|---|
| FinQA | 302 of 344 | 0.700 | 0.735 | **0.759** | 0.758 | +0.024 [+0.003, +0.045] |
| ConvFinQA | 63 | 0.765 | 0.762 | **0.785** | 0.780 | +0.023 [-0.013, +0.064] |
| MultiHiertt | 146 | 0.259 | **0.274** | 0.243 | 0.264 | -0.031 [-0.053, -0.012] |
| TAT-QA | 5 of 498 | | | | | not finished |

FinQA and ConvFinQA use the same documents, so Qwen's lead there is one kind of data, not two. TAT-QA has to decide.

### Cost on a T4

| | BGE, top 100 | BGE, top 30 (estimated) | Qwen, top 100 |
|---|---:|---:|---:|
| Seconds per question | 3.0 to 6.5 | 0.9 to 1.9 | about 14 (8 on 5 TAT-QA questions) |
| GPU memory | 1.3 GB | 1.3 GB | 2.4 GB |
| Energy per 1,000 questions | 59 to 125 Wh | 18 to 38 Wh | about 260 Wh |

The search itself needs no GPU: 15 seconds for all 498 TAT-QA questions, indexing included.

### Against the old setup, as reported by the owner

`bge-m3`, BM25, language model keywords and BGE, on the questions both runs share. These come from the owner's summary and were not recomputed here.

| nDCG@10 | Questions | Old setup | New search + BGE | Gain [95%] |
|---|---:|---:|---:|---|
| TAT-QA | 200 | 0.523 | **0.676** | +0.153 [+0.105, +0.201] |
| FinQA | 200 | 0.629 | **0.729** | +0.100 [+0.061, +0.140] |
| MultiHiertt | 103 | 0.190 | **0.275** | +0.085 [+0.056, +0.116] |
| ConvFinQA | 63 | 0.710 | **0.762** | +0.052 [+0.016, +0.090] |

## Round 6: does training on financial tables carry over?

Why: before training a model ourselves, we test ready-made ones. `bge-small-finance-matryoshka` is `bge-small` trained by its author on 17,643 pairs from
the TAT-QA training set. Its page names no other training data, so the other three datasets show whether the skill carries over.
`finance-retriever-bge-small` was trained on 6,000 questions about 10-K text. All read the same key-value rows and text windows.

**Embeddings alone, nDCG@10**

| | bge-small | trained on TAT-QA | gain [95%] | trained on 10-K text |
|---|---:|---:|---|---:|
| FinQA (344) | 0.504 | **0.594** | +0.090 [+0.057, +0.124] | 0.498 |
| ConvFinQA (63) | 0.627 | **0.689** | +0.062 [+0.003, +0.118] | 0.653 |
| MultiHiertt (146) | 0.179 | 0.186 | +0.007 [-0.019, +0.033] | 0.177 |
| TAT-QA (498), its own kind of data | 0.425 | **0.541** | +0.115 [+0.088, +0.143] | 0.475 |

**Added to our search at half weight, nDCG@10**

| | search only | + bge-small | + trained on TAT-QA | gain [95%] |
|---|---:|---:|---:|---|
| FinQA | 0.697 | 0.697 | **0.715** | +0.018 [+0.004, +0.034] |
| TAT-QA | 0.663 | 0.659 | 0.673 | +0.010 [+0.003, +0.019] |
| ConvFinQA | 0.765 | 0.767 | 0.757 | -0.008 [-0.037, +0.018] |
| MultiHiertt | 0.259 | 0.261 | 0.261 | +0.002 [-0.007, +0.010] |

- **Training on tables carries over** to FinQA and ConvFinQA. Training on 10-K text did not, except on TAT-QA.
- **It does not help MultiHiertt**, where many correct passages share almost nothing with the question.
- It is the first embedding model that adds to our search on FinQA. The gain is smaller than BGE reranking (+0.034).
- Not used, because they were trained on this challenge's own questions: the `stella ... FinanceRAG` models.
- No BGE or Qwen reranker trained on English financial tables was found on Hugging Face or GitHub.


## Round 7: row groups, columns and voting in the full search

Why: earlier we added only rows and text windows to the full search as embeddings. Row groups, columns and "several matching pieces count" had been tested
on embeddings alone, never in the full search. Details: `notes/embedding_voting.md`.

The setup was chosen on ConvFinQA and MultiHiertt from 16 (two models, four mixes, best piece or voting): `bge-small`, rows + columns, best piece.

| nDCG@10 | Search only | + rows | + rows and columns | against search [95%] |
|---|---:|---:|---:|---|
| ConvFinQA (63), used to choose | 0.765 | 0.767 | 0.769 | +0.004 [-0.017, +0.024] |
| MultiHiertt (146), used to choose | 0.259 | 0.262 | 0.260 | +0.001 [-0.008, +0.009] |
| FinQA (344), check | 0.697 | 0.697 | 0.703 | +0.005 [-0.007, +0.019] |
| TAT-QA (498), check | 0.663 | 0.659 | 0.663 | -0.000 [-0.008, +0.008] |

- **It does not help.** Every range includes zero, for all 16 setups.
- **Columns help embeddings alone** by 0.007 to 0.017, but the word search already finds the same passages.
- **Voting is worse than the best piece** when embeddings are used alone, by 0.045 to 0.214. Added to the search it makes no clear difference.

**Lesson:** cutting tables in more ways does not improve the full search. We stop here with new kinds of pieces for these small models.

## Round 8: an agent that follows linked passages (20 questions)

Why: on MultiHiertt the other correct passages are mostly parts of the same report section and share few words with the question. A person would find them by
reading on from a good passage. We test if an agent can, and if simple text clues are enough. Details: `notes/agent_pilot.md`.

Per question the agent had 5 searches and 15 reads. It never saw ids or labels, and all answers were saved before scoring.

| MultiHiertt, nDCG@10 | 20 random development questions | All 146 |
|---|---:|---:|
| Search only | 0.286 | 0.259 |
| Simple text clues, no language model | 0.304 | **0.241** |
| **Agent** | **0.443** | not run |

- **The agent gains 0.157** [+0.072, +0.241]. It was better on 11 questions, equal on 8 and worse on 1. Recomputed with separate scoring code.
- **About half of the gain is a better first passage**: correct for 16 of 20 questions, against 11. The rest is related passages below it.
- **The simple clues fail.** On all 146 questions they lose 0.018. The same names and years appear all over a report.
- **Most of the added passages do not help to answer.** Only 3 of the 10 hold any of the figures asked for. The other 7 match the labels only.
- **The ceiling is low.** The agent was shown only 30 of the 79 correct passages, and at least 13 of the 79 are about another company.
- **Estimated cost:** 37 seconds and about 0.28 dollars per question.

**Limits:** 20 questions, one run and one model. These are public reports, so the model may remember some. It declared outside knowledge on 6 questions.

**Lesson:** reading the candidates is what helps, above all to choose the first passage. Next to test, if wanted: a language model that only orders the top
passages, which is cheaper, against the agent on the other 126 development questions.

## Round 9: is the agent worth it, or is reordering enough? (126 new questions)

Why: 20 questions were too few to trust the agent's gain. About half of it was a better first passage, which a language model could also give by reading our
top 20 once, without searching. Both were run on the 126 development questions that round 8 did not use. All answers were saved before scoring.
Details: `notes/reorder.md` and `notes/agent_full_run.md`.

| MultiHiertt, 126 questions | nDCG@10 | against search [95%] | First passage correct | Correct in top 10, of 552 | Seconds per question |
|---|---:|---|---:|---:|---:|
| Search only | 0.255 | | 45% | 101 | |
| Reordering the top 20 | 0.291 | +0.036 [+0.012, +0.061] | 55% | 108 | 9 |
| **Agent** | **0.350** | +0.095 [+0.059, +0.133] | **58%** | **138** | 45 |

- **The agent beats reordering** by 0.059 [+0.030, +0.090] on the same questions: better on 40, equal on 70, worse on 16.
- **The gain is real, but smaller than in round 8** (+0.157 on 20 questions).
- **Both choose the first passage about equally well.** The agent's lead comes from passages outside our top 20, which reordering cannot reach.
- **Our top 20 is the limit for reordering:** even a perfect order would score 0.347.
- **Price is about the same as run here:** an estimated 0.27 dollars per question for reordering and 0.28 for the agent.
- Placing the reordered passages below the agent's list adds nothing clear: +0.005 [-0.001, +0.011]. Tried after scoring.
- On all 146 questions the agent scores 0.363, against 0.259 for the search.

All scores were recomputed with separate code. **Limits:** one run and one model. The agent declared outside knowledge on 34 questions; without them its gain is
+0.108. The scores measure agreement with the labels. In round 8 only 3 of 10 added passages held figures that were asked for.

**Lesson:** on MultiHiertt, finding new passages matters more than a better order. The agent is the best setup so far there, but it is slow.
