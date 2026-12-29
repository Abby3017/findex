# Table search

Finds the passage that answers a question about financial reports. Each passage is cleaned, read into paragraphs and tables, cut into
pieces, and ranked by its best pieces. The code follows the Google Python style guide.

| File | What it does |
|---|---|
| `text_cleanup.py` | Repairs broken characters, numbers and labels (idea 1) |
| `table_parser.py` | Reads headers, parent rows, caption, section and unit |
| `pieces.py` | Cuts rows, row groups, columns, table summaries and text windows (ideas 2 to 4) |
| `bm25.py`, `embeddings.py` | Score pieces by words or by meaning |
| `signals.py` | Quoted labels, nearby words, question year |
| `ranking.py` | Turns piece scores into one score per passage (idea 5) |
| `pipeline.py` | Puts the parts together from a `SearchConfig` |
| `experiment_plan.py` | The experiments, and the frozen setup `FINAL` |

```
uv run python -m pytest experiments/multihiertt/table_search/table_search_test.py
```

What was tried and why is in `experiments/multihiertt/EXPERIMENTS.md` on the branch `claude/multihiertt-experiments`, together with the scripts
that ran those experiments. This branch holds only the search setup itself, for `src/run_table_rerank.py`.
