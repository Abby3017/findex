# MultiHiertt experiments: brief

Goal: find out which ways of splitting, cleaning and embedding the passages help
search on MultiHiertt, our weakest dataset. Focus on how the data is represented.
Trying more rerankers or larger models is not the point.

## Where we are

| | nDCG@10 | recall@100 |
|---|---:|---:|
| Dense `bge-base` (200 sampled queries) | 0.063 | |
| One setup, BM25 + `bge-m3` + reranker (same 200) | **0.180** | 0.227 |
| Perfect reranker on that pool (same 200) | 0.321 | 0.227 |

Search is the limit: 77% of the correct passages never reach the top 100.

## What the data looks like (all 292 labelled queries)

- 10,475 passages, no titles, median 414 words. 6,863 contain a table. In those,
  the table is about a fifth of the words (median 117 of 548).
- 36% of the correct passages contain no table at all.
- **Most correct passages do not match the question.** Ranking each query's correct
  passages by BM25, the best one has a median rank of 18, the second 1,399 and the
  third 4,019. The labels seem to cover everything the question was built from,
  including text about other companies.
- If a method finds only one correct passage per query and puts it first, nDCG@10
  is 0.40. With two it is 0.64. So **0.5 needs more than one correct passage per
  query**, and may not be reachable from the text. Say so if that is what you find.
- Tables only (cv-lee's rule) is worse than full text for BM25 with our keywords:
  recall@100 0.196 against 0.234.

## Rules

1. **Never use the ids.** Query and passage ids are nearly the same number, so
   sorting by id distance scores 0.276 here and 0.978 on TAT-QA. That is a leak.
   Do not use ids, id order or neighbouring ids as a signal, a tie-break or a
   way to group passages.
2. Choose ideas on `dev` only. Score `test` once, for the final one or two.
3. No hand-written word lists and nothing specific to these questions.
4. One change at a time against the same baseline, then combine what helped.
5. Record every result, including failures. If something could not run, say why.
6. Never commit data, labels or keys. This repository is public.

## Ideas, in order

1. Split passages into pieces and score a passage by its best piece: tables apart
   from text, then fixed sizes (128, 256 words) with and without overlap.
2. Table rows as text: "row label, column header: value", headers repeated. Two-level
   headers need care. Also try labels and headers without the numbers.
3. A short context line in front of each piece: section heading, table caption or
   the sentence before the table.
4. Several vectors per passage (full, table, pieces), keeping the best score.
5. Break the question into its named line items, search each, and merge.
6. BM25 fields: row labels and headers separately from the body.
7. ColBERT-style word matching over the top 1,000.
8. Rerank the best one or two only, if there is time.

There is probably no GPU. Start with BM25, which takes seconds, and use a small
embedding model. If embedding everything is too slow, embed only the BM25 top 1,000
per dev query, and say that you did.

## Output

`experiments/multihiertt/RESULTS.md`: one table with every experiment (dev nDCG@10,
recall@100, difference and 95% range), what worked, what did not and why, the single
test score, and what to confirm on a GPU. Commit after each finished experiment.
