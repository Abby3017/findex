# Reordering: does one reading of the top 20 passages give the agent's gain?

## Summary

**Only a small part of it. Reading the top 20 passages once and reordering them helps, but far less than the agent did in the pilot.**

| 126 questions | nDCG@10 | difference to A [95%] |
|---|---:|---|
| A. Frozen search | 0.255 | |
| **D. Reordered** | **0.291** | **+0.036 [+0.012, +0.061]** |
| Best possible order of the same 20 | 0.347 | +0.092 [+0.067, +0.119] |

- **The gain is real but small.** The agent gained 0.157 in the pilot, on 20 other questions. The fair comparison is on the same questions, with the results of Test 3b.
- **Most of the gain is the first passage.** It is correct for 55% of the questions, against 45%. Moving up only that passage gives +0.026.
- **The 20 candidates set the limit.** They hold only 112 of the 552 correct passages, and none at all for 26 questions.
  Even a perfect order would gain only 0.092. To gain as much as the agent did in the pilot, new passages must be found.
- **It can also do harm.** 32 questions got better, 17 got worse and 77 stayed the same.
- **Cost:** about 9 seconds and 0.27 dollars per question. The price is as high as the agent's in the pilot, because of how it was run (see Cost).

## Scores

126 questions, 552 correct passages. Differences are against A.

| | nDCG@10 | difference [95%] | recall@10 | difference [95%] | Correct in top 10 | Correct first |
|---|---:|---|---:|---|---:|---:|
| A. Frozen search | 0.255 | | 0.218 | | 101 | 0.45 |
| **D. Reordered (main comparison)** | **0.291** | +0.036 [+0.012, +0.061] | 0.232 | +0.013 [-0.003, +0.030] | 108 | 0.55 |
| Only the reader's first passage moved up | 0.281 | +0.026 [+0.008, +0.046] | 0.224 | +0.006 [-0.004, +0.017] | 104 | 0.55 |
| Perfect order of the 20 | 0.347 | +0.092 [+0.067, +0.119] | 0.242 | +0.023 [+0.010, +0.038] | 112 | 0.79 |

- The recall gain is within chance.
- No reader declared outside knowledge, so the scores without such questions are the same.

These checks were chosen after the scores were known:

- The rest of the reader's order adds 0.010 to its first passage (range -0.002 to +0.024), which is within chance.
- The reader gets 39% of the gain that a perfect order would give.
- For the 100 questions with a correct passage among the 20, nDCG@10 is 0.321 for the search, 0.366 reordered and 0.437 for the perfect order.
  The reader reached the perfect score for 67 of them.

## Cost

| Per question | Mean |
|---|---:|
| Seconds from first page to answer | 8 |
| Seconds, all work of the readers divided by 126 | 9 |
| Characters of passages and questions shown | 85,814 |
| New input tokens (written to the cache) | 38,702 |
| Tokens read again from the cache | 307,332 |
| Output tokens | 870 |
| **Estimated price** | **0.27 dollars** |

- **Same price assumptions as the pilot:** 4 dollars per million input tokens and 20 per million output tokens, cache writes at 1.25 times and cache reads at 0.05 times
  the input price. This is an estimate, not a bill. All 126 questions together: 34 dollars. With cache writes at 2 times the input price it is 0.39 dollars per question.
- **One plain request per question would be cheaper,** at most about 0.17 dollars: 38,702 input tokens at the normal price and 870 output tokens.
  Here one reader answered four questions in one conversation and read the earlier text again at every step. This was not run.

## Limits

- **Not yet paired with the agent.** The 0.157 of the pilot comes from 20 other questions. Do not read the two gains as a measured difference.
- **One run, one model.** Another run would give somewhat different orders. The range covers the choice of questions, not this.
- **Quick answers.** The readers took about 8 seconds and wrote little. A reader that thinks longer could do better. This was not tried.
- **Four questions per reader.** Later questions were answered with the earlier ones still in view.
- **The labels are narrow.** Reports of consecutive years often hold the same figures, and some questions name no company or year. The readers said so for many questions.
  A sensible first passage can count as wrong.
- **Blind by instruction only.** The readers could have opened the files. The transcripts show that they did not.
  Unnoticed use of memory cannot be excluded, because these are real public reports.
- This development half was used for many earlier experiments. The frozen search was chosen on it. The reader's instructions were not tuned on it.

## Checks and deviations from the plan

- **Every page arrived uncut.** This was tested with made-up text before the start, and checked in the transcripts for all 559 pages of the 126 questions.
- **Only the tool was used.** The audit of all 32 readers found four other commands, all by one reader: `cat` with its own answer as input, to pass it to the tool.
- **Every question was answered once,** and all answers were pushed before the labels were used.
- **Small addition after the plan was committed:** the readers printed the instructions with `ask instructions`, instead of finding them in their first message.
  The text is the committed one, with the path filled in. The first message repeated the main bans and gave the handles.
- **More readers at once than planned:** up to about 11 instead of "a few". Each question has its own files, so they could not affect each other.
- The handles stand for the same questions as in Test 3b. This was checked in the code of both.

## Per question

"First only" moves up only the reader's first passage. "Perfect" is the best order of the 20.

| | Correct passages | Among the 20 | nDCG A | nDCG D | First only | Perfect | Found A | Found D | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q021 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 7 |
| Q022 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 11 |
| Q023 | 5 | 1 | 0.339 | 0.339 | 0.339 | 0.339 | 1 | 1 | 7 |
| Q024 | 2 | 1 | 0.613 | 0.613 | 0.613 | 0.613 | 1 | 1 | 6 |
| Q025 | 9 | 1 | 0.118 | 0.148 | 0.101 | 0.235 | 1 | 1 | 11 |
| Q026 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 10 |
| Q027 | 4 | 2 | 0.248 | 0.637 | 0.508 | 0.637 | 2 | 2 | 10 |
| Q028 | 1 | 1 | 0.631 | 1.000 | 1.000 | 1.000 | 1 | 1 | 5 |
| Q029 | 4 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 10 |
| Q030 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 6 |
| Q031 | 4 | 1 | 0.390 | 0.195 | 0.246 | 0.390 | 1 | 1 | 11 |
| Q032 | 2 | 1 | 0.613 | 0.613 | 0.613 | 0.613 | 1 | 1 | 6 |
| Q033 | 3 | 1 | 0.235 | 0.469 | 0.469 | 0.469 | 1 | 1 | 7 |
| Q034 | 4 | 1 | 0.246 | 0.246 | 0.246 | 0.390 | 1 | 1 | 6 |
| Q035 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 5 |
| Q036 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 5 |
| Q037 | 6 | 1 | 0.303 | 0.303 | 0.303 | 0.303 | 1 | 1 | 8 |
| Q038 | 2 | 1 | 0.613 | 0.613 | 0.613 | 0.613 | 1 | 1 | 7 |
| Q039 | 9 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 11 |
| Q040 | 2 | 1 | 0.613 | 0.613 | 0.613 | 0.613 | 1 | 1 | 5 |
| Q041 | 3 | 2 | 0.167 | 0.704 | 0.469 | 0.765 | 1 | 2 | 7 |
| Q042 | 3 | 1 | 0.235 | 0.469 | 0.469 | 0.469 | 1 | 1 | 7 |
| Q043 | 9 | 1 | 0.235 | 0.235 | 0.235 | 0.235 | 1 | 1 | 4 |
| Q044 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 4 |
| Q045 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 9 |
| Q046 | 3 | 1 | 0.000 | 0.000 | 0.000 | 0.469 | 0 | 0 | 11 |
| Q047 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 8 |
| Q048 | 6 | 1 | 0.087 | 0.303 | 0.303 | 0.303 | 1 | 1 | 6 |
| Q049 | 5 | 1 | 0.339 | 0.214 | 0.214 | 0.339 | 1 | 1 | 9 |
| Q050 | 7 | 1 | 0.137 | 0.275 | 0.275 | 0.275 | 1 | 1 | 6 |
| Q051 | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 11 |
| Q052 | 4 | 2 | 0.390 | 0.637 | 0.390 | 0.637 | 1 | 2 | 6 |
| Q053 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 12 |
| Q054 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 5 |
| Q055 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 6 |
| Q056 | 7 | 1 | 0.000 | 0.137 | 0.000 | 0.275 | 0 | 1 | 9 |
| Q057 | 8 | 1 | 0.160 | 0.160 | 0.160 | 0.253 | 1 | 1 | 9 |
| Q058 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 8 |
| Q059 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 5 |
| Q060 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 4 |
| Q061 | 5 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 10 |
| Q062 | 6 | 1 | 0.130 | 0.087 | 0.130 | 0.303 | 1 | 1 | 6 |
| Q063 | 6 | 1 | 0.303 | 0.191 | 0.191 | 0.303 | 1 | 1 | 10 |
| Q064 | 8 | 1 | 0.000 | 0.253 | 0.253 | 0.253 | 0 | 1 | 6 |
| Q065 | 5 | 1 | 0.170 | 0.146 | 0.170 | 0.339 | 1 | 1 | 11 |
| Q066 | 3 | 1 | 0.296 | 0.296 | 0.296 | 0.469 | 1 | 1 | 8 |
| Q067 | 3 | 1 | 0.296 | 0.469 | 0.469 | 0.469 | 1 | 1 | 5 |
| Q068 | 7 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 6 |
| Q069 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 6 |
| Q070 | 2 | 1 | 0.613 | 0.613 | 0.613 | 0.613 | 1 | 1 | 6 |
| Q071 | 4 | 1 | 0.246 | 0.390 | 0.390 | 0.390 | 1 | 1 | 12 |
| Q072 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 7 |
| Q073 | 4 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 9 |
| Q074 | 8 | 1 | 0.098 | 0.160 | 0.098 | 0.253 | 1 | 1 | 8 |
| Q075 | 5 | 1 | 0.339 | 0.339 | 0.339 | 0.339 | 1 | 1 | 6 |
| Q076 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 6 |
| Q077 | 4 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 8 |
| Q078 | 3 | 2 | 0.605 | 0.182 | 0.432 | 0.765 | 2 | 1 | 12 |
| Q079 | 2 | 1 | 0.000 | 0.613 | 0.613 | 0.613 | 0 | 1 | 8 |
| Q080 | 4 | 1 | 0.139 | 0.000 | 0.130 | 0.390 | 1 | 0 | 7 |
| Q081 | 2 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 7 |
| Q082 | 4 | 2 | 0.637 | 0.637 | 0.637 | 0.637 | 2 | 2 | 7 |
| Q083 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 4 |
| Q084 | 3 | 1 | 0.156 | 0.235 | 0.156 | 0.469 | 1 | 1 | 11 |
| Q085 | 4 | 2 | 0.637 | 0.637 | 0.637 | 0.637 | 2 | 2 | 8 |
| Q086 | 13 | 1 | 0.139 | 0.220 | 0.220 | 0.220 | 1 | 1 | 6 |
| Q087 | 3 | 1 | 0.235 | 0.202 | 0.202 | 0.469 | 1 | 1 | 7 |
| Q088 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 6 |
| Q089 | 2 | 1 | 0.613 | 0.613 | 0.613 | 0.613 | 1 | 1 | 6 |
| Q090 | 2 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 13 |
| Q091 | 4 | 1 | 0.390 | 0.246 | 0.246 | 0.390 | 1 | 1 | 7 |
| Q092 | 11 | 1 | 0.220 | 0.220 | 0.220 | 0.220 | 1 | 1 | 5 |
| Q093 | 4 | 1 | 0.000 | 0.390 | 0.390 | 0.390 | 0 | 1 | 11 |
| Q094 | 9 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 5 |
| Q095 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 5 |
| Q096 | 5 | 1 | 0.339 | 0.339 | 0.339 | 0.339 | 1 | 1 | 7 |
| Q097 | 4 | 1 | 0.139 | 0.113 | 0.130 | 0.390 | 1 | 1 | 9 |
| Q098 | 4 | 1 | 0.246 | 0.195 | 0.246 | 0.390 | 1 | 1 | 7 |
| Q099 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 7 |
| Q100 | 7 | 2 | 0.173 | 0.381 | 0.275 | 0.448 | 1 | 2 | 4 |
| Q101 | 4 | 1 | 0.168 | 0.130 | 0.151 | 0.390 | 1 | 1 | 9 |
| Q102 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 9 |
| Q103 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 7 |
| Q104 | 6 | 2 | 0.494 | 0.494 | 0.494 | 0.494 | 2 | 2 | 9 |
| Q105 | 4 | 1 | 0.168 | 0.390 | 0.390 | 0.390 | 1 | 1 | 9 |
| Q106 | 3 | 1 | 0.235 | 0.469 | 0.469 | 0.469 | 1 | 1 | 7 |
| Q107 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 5 |
| Q108 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 6 |
| Q109 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 7 |
| Q110 | 1 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 17 |
| Q111 | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 8 |
| Q112 | 6 | 1 | 0.303 | 0.303 | 0.303 | 0.303 | 1 | 1 | 5 |
| Q113 | 3 | 1 | 0.000 | 0.296 | 0.000 | 0.469 | 0 | 1 | 6 |
| Q114 | 6 | 1 | 0.191 | 0.303 | 0.303 | 0.303 | 1 | 1 | 5 |
| Q115 | 5 | 1 | 0.121 | 0.170 | 0.121 | 0.339 | 1 | 1 | 18 |
| Q116 | 3 | 1 | 0.235 | 0.202 | 0.202 | 0.469 | 1 | 1 | 5 |
| Q117 | 6 | 1 | 0.000 | 0.303 | 0.303 | 0.303 | 0 | 1 | 10 |
| Q118 | 1 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 22 |
| Q119 | 4 | 1 | 0.390 | 0.246 | 0.246 | 0.390 | 1 | 1 | 8 |
| Q120 | 3 | 1 | 0.469 | 0.235 | 0.296 | 0.469 | 1 | 1 | 6 |
| Q121 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 9 |
| Q122 | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 11 |
| Q123 | 4 | 1 | 0.246 | 0.390 | 0.390 | 0.390 | 1 | 1 | 8 |
| Q124 | 8 | 1 | 0.073 | 0.080 | 0.073 | 0.253 | 1 | 1 | 7 |
| Q125 | 6 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 10 |
| Q126 | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 8 |
| Q127 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 6 |
| Q128 | 7 | 1 | 0.275 | 0.275 | 0.275 | 0.275 | 1 | 1 | 6 |
| Q129 | 3 | 1 | 0.136 | 0.296 | 0.000 | 0.469 | 1 | 1 | 10 |
| Q130 | 4 | 1 | 0.390 | 0.390 | 0.390 | 0.390 | 1 | 1 | 8 |
| Q131 | 3 | 1 | 0.202 | 0.235 | 0.182 | 0.469 | 1 | 1 | 10 |
| Q132 | 3 | 2 | 0.141 | 0.531 | 0.141 | 0.765 | 1 | 2 | 6 |
| Q133 | 4 | 2 | 0.637 | 0.637 | 0.637 | 0.637 | 2 | 2 | 4 |
| Q134 | 3 | 1 | 0.156 | 0.000 | 0.148 | 0.469 | 1 | 0 | 7 |
| Q135 | 4 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 16 |
| Q136 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 5 |
| Q137 | 5 | 1 | 0.339 | 0.339 | 0.339 | 0.339 | 1 | 1 | 7 |
| Q138 | 3 | 1 | 0.469 | 0.469 | 0.469 | 0.469 | 1 | 1 | 5 |
| Q139 | 3 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 11 |
| Q140 | 7 | 1 | 0.275 | 0.275 | 0.275 | 0.275 | 1 | 1 | 5 |
| Q141 | 2 | 1 | 0.613 | 0.613 | 0.613 | 0.613 | 1 | 1 | 8 |
| Q142 | 7 | 2 | 0.448 | 0.448 | 0.448 | 0.448 | 2 | 2 | 5 |
| Q143 | 3 | 1 | 0.469 | 0.167 | 0.296 | 0.469 | 1 | 1 | 17 |
| Q144 | 8 | 0 | 0.000 | 0.000 | 0.000 | 0.000 | 0 | 0 | 6 |
| Q145 | 4 | 2 | 0.559 | 0.637 | 0.637 | 0.637 | 2 | 2 | 6 |
| Q146 | 3 | 1 | 0.296 | 0.469 | 0.469 | 0.469 | 1 | 1 | 4 |

## Plan, as committed before the first answer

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

## Files

| File in `agent_pilot/reorder/` | What it does |
|---|---|
| `prepare.py` | Names the questions, shuffles the candidates and gives them codes |
| `tool.py`, `reader_instructions.md` | What the readers used and were told |
| `collect.py`, `audit.py` | Gather the answers, check the transcripts and count tokens |
| `score_reorder.py` | The scores and the table per question |
| `answers.jsonl` | All rankings with the reason for the first passage |
