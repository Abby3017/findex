# Shared rules for round 2 (every agent)

Read first: `BRIEF.md` (rules), the summary at the top of `RESULTS.md`, then `common.py`, `fast.py`, `views.py`,
`exp6_query.py`, `exp7_labels.py`, `final.py`. Setup A in `final.py` is the baseline to beat: MultiHiertt dev 0.254, ConvFinQA dev 0.722
(dataset name `convfinqa+tables`).

1. **Never use query ids, passage ids, id order, file order or neighbouring ids** as a signal, tie-break or grouping. They leak the answers.
2. **Dev only.** The test halves are spent. Never call `Data(..., "test")`, `final.py ... test`, or read test labels. Test
   question texts are also off limits for tuning.
3. Labels (`d.rel`) are for scoring only. Anything trained on them must be scored out of fold and say so.
4. No hand-written word lists or templates copied from the dev questions.
5. Pretrained weights are still blocked: huggingface.co opens, but its weight host us.aws.cdn.hf.co is refused, and so was the request to
   allow it. Do not look for another route to them (mirrors, packages that bundle models, other hosts). List what you would run with them.
6. Do not edit shared files, commit, push or touch git. Write code only in `experiments/multihiertt/r2_<area>*.py` and notes in
   `experiments/multihiertt/notes/<area>.md`. Large or temporary files go in your scratch folder, never in the repository.
7. Four cores and 15 GB are shared by three agents. Set `OMP_NUM_THREADS` to 1 (embedding agent: 2), wrap commands in `timeout`, and aim for
   runs of about a minute. Cache slow features in scratch. Stop only processes you started.
8. Run as `uv run python -W ignore -m experiments.multihiertt.<module>` from the repository root.
9. Report every variant tried, including failures, with nDCG@10, recall@100, the 95% range against setup A, and one-hop / multi-hop.
   About 100 setups were already compared on this dev half, so a gain under about 0.02 is noise unless it also holds on ConvFinQA dev.
