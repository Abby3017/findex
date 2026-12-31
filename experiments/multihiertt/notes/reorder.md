# Reordering: does one reading of the top 20 passages give the agent's gain?

**Status: the plan below was fixed and committed before the first answer. No results yet.**

## Plan

- **Question.** An agent that searches and reads scored nDCG@10 0.443 against 0.286 for the frozen search on 20 questions ([agent_pilot.md](agent_pilot.md)).
  How much of such a gain do we get if a language model reads the top passages once and only reorders them, with no search?
- **Questions used.** The 126 MultiHiertt development questions that were not in the pilot, named Q021 to Q146 in ascending order of their place in the development half.
  Test 3b runs the full agent on the same handles.
- **Candidates.** The 20 best passages of the frozen search (`experiment_plan.FINAL`), in random order with random letter codes and a fixed seed.
  The reader sees no rank, score, id or place.
- **Reader.** Fresh subagents, four questions each, one question after the other. The tool shows whole passages over several pages and takes one ranking of all
  20 codes per question, only after every page was shown. There is no search. The instructions are in `agent_pilot/reorder/reader_instructions.md`.
- **Final ranking.** The 20 in the reader's order, then the frozen search order.
- **Main comparison.** Reordered against the frozen search, nDCG@10, 126 questions, paired bootstrap 95% range.
- **Also reported.** recall@10, correct first passage, correct passages in the top 10; only the reader's first passage moved up; the perfect order of these 20;
  the scores without questions with declared outside knowledge (anything other than "none"); seconds, tokens and estimated price per question.
- **One run.** The instructions are not changed after a score was seen. All answers are committed before the labels are used.
