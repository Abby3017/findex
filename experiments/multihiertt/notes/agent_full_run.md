# Agent on the other 126 development questions

**Status: the plan below was committed before the first agent started. No score has been seen yet.**

## Plan

- **Main comparison:** agent against the frozen search, nDCG@10, on the 126 new questions (Q021 to Q146), paired bootstrap 95% range.
- **The agent is the one of the pilot, unchanged:** same tool, same instructions word for word, 5 searches and 15 reads, same frozen search.
  Scoring is the same too: the listed passages first, then the search.
- **Also reported:** recall@10, correct first passage, correct passages in the top 10, only the agent's first passage and then the search, time, tokens and
  estimated price, the results without questions with declared outside knowledge, and all 146 questions together with the pilot.
- **Questions:** all development questions that were not in the pilot, in ascending order of their place in the development set.
- **Agents:** a fresh one for every four questions, at most four at once.
- **Outside knowledge** counts as declared when that field of the answer does not start with "none". On the pilot this gives the same six questions as its note.
- Scores are computed only after all answers are committed and the commands of every agent are checked.

**Known deviation:** the message that carries the instructions starts with these lines, because some output was cut off in the pilot:

> Make one tool call per command: every Bash call runs the program below exactly once. The letter codes are random and carry no information. Do not change or commit anything in the repository.
