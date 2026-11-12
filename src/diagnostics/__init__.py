"""Retrieval-diagnostics tooling for the FinDER pool-recall investigation.

Implements Tasks 2 and 3 of task/task_finder.md: explain why FinDER reaches
only ~0.839 pool Recall@100 while other datasets reach 1.000, *without*
changing any existing retrieval component.

Design contract (see the task's implementation constraints):

  - read-only consumer of the persisted production indexes
    (indexes/finder for dense BGE, indexes/finder_keyword for BM25);
  - reuses src.evaluate metric implementations (validated against them);
  - reuses src.data_reader for datasets/qrels — no data or label changes;
  - all outputs are plain JSONL/CSV/Markdown under results/finder_analysis/;
  - failure classification is left to manual inspection (empty
    `failure_type` field) — no automatic category assignment from scores.

Modules:
  fusion            pure rank-fusion helpers (RRF, candidate union)
  retrieval_runs    top-100 dense + BM25 runs per eval query (cached)
  failure_records   Task 2: missing-relevant-document diagnostic records
  coverage          Task 3: candidate-coverage comparison and diagnostics
"""
