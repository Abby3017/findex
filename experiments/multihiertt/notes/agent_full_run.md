# Agent on the other 126 development questions

## Summary

**The gain is real, but smaller than in the pilot. The agent scores nDCG@10 0.350, against 0.255 for the frozen search.**

- **Main comparison, fixed before scoring:** +0.095 on 126 new questions (95% range +0.060 to +0.133). The pilot showed +0.157 on 20 questions.
- **It is better on 47 questions, the same on 62 and worse on 17.**
- **The first passage is correct for 58% of the questions, against 45%.** The top 10 hold 138 of the 552 correct passages, against 101.
- **About a third of the gain comes from the better first passage** (+0.033). The rest comes from the related passages below it.
- **Most correct passages stay out of reach.** The agent was shown only 168 of the 552.
- **Outside knowledge does not explain the gain.** Without the 34 questions where the agent declared some, the gain is +0.108.
- **Cost:** about 45 seconds and an estimated 0.28 dollars per question.

This is still one run with one model. The scores measure agreement with the labels, not whether a reader can answer the question.

## Scores

Differences are against the frozen search, paired by question, with the 95% bootstrap range.

### Main result: 126 new questions, 552 correct passages

| | nDCG@10 | difference [95%] | recall@10 | difference [95%] | Correct in top 10 | Correct first |
|---|---:|---|---:|---|---:|---:|
| Frozen search | 0.255 | | 0.218 | | 101 | 0.45 |
| Only the agent's first passage, then the search | 0.288 | +0.033 [+0.012, +0.059] | 0.230 | +0.012 [-0.003, +0.033] | 104 | 0.58 |
| **Agent** | **0.350** | **+0.095 [+0.060, +0.133]** | **0.296** | +0.078 [+0.046, +0.113] | **138** | **0.58** |

### Second line: all 146 questions, together with the pilot, 631 correct passages

| | nDCG@10 | difference [95%] | recall@10 | difference [95%] | Correct in top 10 | Correct first |
|---|---:|---|---:|---|---:|---:|
| Frozen search | 0.259 | | 0.219 | | 118 | 0.47 |
| Only the agent's first passage, then the search | 0.298 | +0.039 [+0.018, +0.063] | 0.233 | +0.014 [+0.000, +0.032] | 123 | 0.61 |
| Agent | 0.363 | +0.103 [+0.070, +0.138] | 0.304 | +0.084 [+0.055, +0.118] | 165 | 0.61 |

The 126 new questions are the cleaner test, because the pilot result is the reason this run was made.

### Without questions with declared outside knowledge

| | Questions | Frozen search | Agent | difference [95%] |
|---|---:|---:|---:|---|
| New questions | 92 | 0.266 | 0.374 | +0.108 [+0.065, +0.154] |
| All, with the pilot | 106 | 0.263 | 0.383 | +0.119 [+0.079, +0.162] |
| New questions, stricter (chosen after scoring) | 87 | 0.265 | 0.373 | +0.108 [+0.062, +0.156] |

- The agent declared outside knowledge for 34 of the 126 questions (27%), mostly a company name that the text did not show.
  On those 34 the gain is +0.059 (+0.005 to +0.117).
- The stricter line also leaves out Q028, Q060, Q093 and Q101, whose field starts with "none" but adds a remark, and Q066, where the agent said only in
  its closing message that one company name was not in the text.

### What the agent listed

| | Listed | Marked as correct |
|---|---:|---:|
| First passage | 125 | 73 (58%) |
| Same section | 246 | 43 (17%) |
| Further "answers" passages | 45 | 9 (20%) |

For Q090 it listed nothing, so the ranking is that of the search. For Q125 it said that nothing fits, but still listed one weak guess, which was scored.

## Cost

| Per question | Full run | Pilot |
|---|---:|---:|
| Seconds of agent time | 45 | 37 |
| New input tokens | 31,200 | 34,800 |
| Input read again from the cache | 457,900 | 332,400 |
| Output tokens | 1,860 | 1,800 |
| Estimated price, dollars | 0.28 | 0.28 |
| Searches | 4.8 | 4.9 |
| Passages read | 3.9 | 4.8 |

- Prices are assumed as in the pilot: 4 dollars per million input tokens and 20 per million output tokens, cache writes at 1.25 times and cache reads at
  0.05 times the input price. With cache writes at 2 times it is 0.38 dollars. The 126 questions cost about 36 dollars by this estimate. It is not a bill.
- The work of the four agents that were cut off is included.
- One call per command means more turns, which is a likely reason for the higher cache reading.
- 109 of 126 questions used all five searches. None needed more than 12 of the 15 reads.

## Was it blind?

- `audit.py` checked all 1,401 commands of all 34 agents before scoring. They ran only the tool. The one addition was a harmless `true` in 8 first calls.
  No question was dropped.
- As in the pilot, the agents could have opened files. Only the instructions stopped them.
- All 126 answers were committed before any score was computed. Nothing was changed after the scores were seen.
- The tool was checked first: it gave the same output length as the pilot for all 221 logged requests that were compared.

## Deviations from the plan

1. **One tool call per command**, asked for in the message that carries the instructions (text below). No tool output was cut off this time.
   So the agent saw all it asked for, which the pilot agents did not always do.
2. **A usage limit stopped four agents.** 79 questions were answered before the break and 47 after it. Q096, Q100, Q102 and Q105 had been started but not answered.
   They were restarted from a clean session with a fresh agent. The average gain is similar before (+0.090) and after (+0.102).
3. **Small slips by agents.** Several used a wrong handle in their first call, such as Q01 or Q57, which the tool refused. Two of these commands ran the tool twice.
   Some agents sent the answer to one question together with the start of the next.
4. **A test request for Q146** was sent by the main session before its agent started. The tool refused it and it used up nothing, but it makes the recorded time in
   `answers.jsonl` wrong (4,498 seconds). The table below shows the time from the agent's own start.

The scores of the sibling test (3a) reached the branch during the break. They were not read and not passed to any agent.

## Limits

- One run, one model. A second run would give other lists, and the ranges do not include that.
- The questions come from the development half that earlier experiments used to choose the frozen search. That should favour the search, not the agent.
- Many questions name no company or year, so several tables fit equally well. The agent called these answers guesses.
- The reports are public, so an agent may remember them without noticing it.
- It was not checked here whether the added passages help to answer the question. In the pilot only 3 of 10 did.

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

**Deviation known in advance:** the message that carries the instructions starts with these lines, because some output was cut off in the pilot:

> Make one tool call per command: every Bash call runs the program below exactly once. The letter codes are random and carry no information. Do not change or commit anything in the repository.

## Per question

"First only" is the agent's first passage, then the search. "Shown" counts the correct passages that the agent saw.

| | Correct passages | nDCG search | First only | Agent | Found by search | By agent | Listed | Of these correct | Shown | Outside knowledge | Searches | Reads | Seconds |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|---:|---:|
| Q021 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1 | 0 | 1 | yes | 5 | 2 | 42 |
| Q022 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 2 | 0 | 0 | yes | 5 | 2 | 41 |
| Q023 | 5 | 0.339 | 0.339 | 0.553 | 1 | 2 | 2 | 2 | 2 |  | 5 | 2 | 35 |
| Q024 | 2 | 0.613 | 0.613 | 0.613 | 1 | 1 | 2 | 1 | 1 |  | 4 | 2 | 29 |
| Q025 | 9 | 0.118 | 0.101 | 0.148 | 1 | 1 | 2 | 1 | 1 | yes | 5 | 4 | 68 |
| Q026 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 2 | 0 | 0 |  | 5 | 1 | 83 |
| Q027 | 4 | 0.248 | 0.236 | 0.118 | 2 | 1 | 3 | 0 | 0 |  | 5 | 3 | 100 |
| Q028 | 1 | 0.631 | 1.000 | 1.000 | 1 | 1 | 2 | 1 | 1 |  | 5 | 2 | 84 |
| Q029 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0 | 3 | 0 | 0 |  | 5 | 8 | 54 |
| Q030 | 3 | 0.469 | 0.469 | 0.765 | 1 | 2 | 3 | 2 | 2 |  | 5 | 3 | 36 |
| Q031 | 4 | 0.390 | 0.246 | 0.139 | 1 | 1 | 5 | 0 | 1 |  | 5 | 4 | 45 |
| Q032 | 2 | 0.613 | 0.613 | 0.613 | 1 | 1 | 4 | 1 | 1 |  | 5 | 2 | 33 |
| Q033 | 3 | 0.235 | 0.469 | 0.765 | 1 | 2 | 3 | 2 | 2 |  | 5 | 2 | 30 |
| Q034 | 4 | 0.246 | 0.390 | 0.637 | 1 | 2 | 3 | 2 | 2 |  | 5 | 7 | 50 |
| Q035 | 4 | 0.390 | 0.390 | 0.637 | 1 | 2 | 5 | 2 | 2 |  | 5 | 1 | 36 |
| Q036 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 1 | 1 | 1 | yes | 5 | 1 | 36 |
| Q037 | 6 | 0.303 | 0.303 | 0.494 | 1 | 2 | 2 | 2 | 2 |  | 5 | 4 | 36 |
| Q038 | 2 | 0.613 | 0.613 | 1.000 | 1 | 2 | 5 | 2 | 2 |  | 5 | 5 | 44 |
| Q039 | 9 | 0.000 | 0.000 | 0.000 | 0 | 0 | 3 | 0 | 0 |  | 5 | 8 | 65 |
| Q040 | 2 | 0.613 | 0.613 | 0.613 | 1 | 1 | 1 | 1 | 1 |  | 5 | 1 | 29 |
| Q041 | 3 | 0.167 | 0.469 | 0.469 | 1 | 1 | 1 | 1 | 1 |  | 5 | 5 | 42 |
| Q042 | 3 | 0.235 | 0.469 | 0.469 | 1 | 1 | 1 | 1 | 1 |  | 5 | 1 | 34 |
| Q043 | 9 | 0.235 | 0.235 | 0.383 | 1 | 2 | 2 | 2 | 2 |  | 5 | 3 | 36 |
| Q044 | 3 | 0.469 | 0.469 | 0.765 | 1 | 2 | 3 | 2 | 2 |  | 5 | 3 | 35 |
| Q045 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 4 | 1 | 1 |  | 5 | 2 | 34 |
| Q046 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 6 | 0 | 1 | yes | 5 | 6 | 53 |
| Q047 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 2 | 0 | 0 |  | 5 | 1 | 35 |
| Q048 | 6 | 0.087 | 0.303 | 0.303 | 1 | 1 | 4 | 1 | 2 |  | 5 | 3 | 38 |
| Q049 | 5 | 0.339 | 0.214 | 0.131 | 1 | 1 | 5 | 1 | 2 |  | 5 | 6 | 56 |
| Q050 | 7 | 0.137 | 0.275 | 0.275 | 1 | 1 | 3 | 1 | 1 |  | 5 | 3 | 37 |
| Q051 | 8 | 0.000 | 0.000 | 0.084 | 0 | 1 | 7 | 1 | 1 |  | 4 | 9 | 54 |
| Q052 | 4 | 0.390 | 0.390 | 0.637 | 1 | 2 | 5 | 2 | 2 | yes | 4 | 3 | 33 |
| Q053 | 3 | 0.469 | 0.469 | 0.469 | 1 | 1 | 3 | 1 | 1 |  | 5 | 5 | 48 |
| Q054 | 4 | 0.390 | 0.390 | 0.637 | 1 | 2 | 4 | 2 | 3 |  | 5 | 5 | 47 |
| Q055 | 3 | 0.469 | 0.469 | 0.469 | 1 | 1 | 1 | 1 | 1 |  | 5 | 2 | 35 |
| Q056 | 7 | 0.000 | 0.000 | 0.000 | 0 | 0 | 7 | 0 | 2 |  | 5 | 9 | 65 |
| Q057 | 8 | 0.160 | 0.253 | 0.413 | 1 | 2 | 6 | 2 | 2 |  | 5 | 11 | 71 |
| Q058 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 2 | 0 | 1 | yes | 5 | 2 | 35 |
| Q059 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 1 | 1 | 1 | yes | 5 | 1 | 36 |
| Q060 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 1 | 1 | 2 |  | 5 | 2 | 32 |
| Q061 | 5 | 0.000 | 0.000 | 0.000 | 0 | 0 | 2 | 0 | 0 | yes | 5 | 5 | 52 |
| Q062 | 6 | 0.130 | 0.130 | 0.095 | 1 | 1 | 5 | 0 | 1 | yes | 5 | 7 | 57 |
| Q063 | 6 | 0.303 | 0.303 | 0.454 | 1 | 2 | 5 | 2 | 2 |  | 4 | 9 | 62 |
| Q064 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0 | 6 | 0 | 0 | yes | 5 | 1 | 34 |
| Q065 | 5 | 0.170 | 0.339 | 0.339 | 1 | 1 | 8 | 1 | 1 |  | 5 | 9 | 67 |
| Q066 | 3 | 0.296 | 0.469 | 0.469 | 1 | 1 | 2 | 1 | 1 |  | 5 | 2 | 37 |
| Q067 | 3 | 0.296 | 0.469 | 0.765 | 1 | 2 | 2 | 2 | 2 |  | 5 | 2 | 32 |
| Q068 | 7 | 0.000 | 0.275 | 0.448 | 0 | 2 | 3 | 2 | 2 | yes | 5 | 5 | 45 |
| Q069 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 1 | 1 | 2 | yes | 5 | 1 | 32 |
| Q070 | 2 | 0.613 | 0.613 | 0.613 | 1 | 1 | 4 | 1 | 1 |  | 5 | 4 | 43 |
| Q071 | 4 | 0.246 | 0.195 | 0.246 | 1 | 1 | 8 | 1 | 1 |  | 5 | 9 | 70 |
| Q072 | 3 | 0.469 | 0.469 | 0.469 | 1 | 1 | 3 | 1 | 1 |  | 5 | 6 | 52 |
| Q073 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0 | 5 | 0 | 0 |  | 5 | 5 | 64 |
| Q074 | 8 | 0.098 | 0.253 | 0.413 | 1 | 2 | 3 | 2 | 2 |  | 5 | 2 | 85 |
| Q075 | 5 | 0.339 | 0.339 | 0.339 | 1 | 1 | 1 | 1 | 2 |  | 5 | 1 | 107 |
| Q076 | 4 | 0.390 | 0.390 | 0.637 | 1 | 2 | 2 | 2 | 2 |  | 5 | 2 | 107 |
| Q077 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0 | 2 | 0 | 0 |  | 5 | 3 | 191 |
| Q078 | 3 | 0.605 | 0.432 | 0.202 | 2 | 1 | 3 | 0 | 1 |  | 5 | 5 | 161 |
| Q079 | 2 | 0.000 | 0.613 | 1.000 | 0 | 2 | 2 | 2 | 2 |  | 5 | 3 | 111 |
| Q080 | 4 | 0.139 | 0.139 | 0.123 | 1 | 1 | 6 | 0 | 0 |  | 4 | 6 | 111 |
| Q081 | 2 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1 | 0 | 0 | yes | 4 | 1 | 26 |
| Q082 | 4 | 0.637 | 0.637 | 0.637 | 2 | 2 | 3 | 2 | 2 | yes | 5 | 3 | 39 |
| Q083 | 3 | 0.469 | 0.469 | 0.469 | 1 | 1 | 2 | 1 | 1 |  | 4 | 2 | 29 |
| Q084 | 3 | 0.156 | 0.156 | 0.141 | 1 | 1 | 4 | 0 | 0 | yes | 5 | 5 | 44 |
| Q085 | 4 | 0.637 | 0.637 | 0.637 | 2 | 2 | 4 | 2 | 2 |  | 5 | 2 | 35 |
| Q086 | 13 | 0.139 | 0.220 | 0.359 | 1 | 2 | 2 | 2 | 2 | yes | 5 | 2 | 36 |
| Q087 | 3 | 0.235 | 0.202 | 0.167 | 1 | 1 | 5 | 0 | 2 |  | 5 | 6 | 51 |
| Q088 | 4 | 0.390 | 0.390 | 0.637 | 1 | 2 | 2 | 2 | 2 | yes | 4 | 2 | 31 |
| Q089 | 2 | 0.613 | 0.613 | 0.613 | 1 | 1 | 1 | 1 | 1 |  | 5 | 1 | 51 |
| Q090 | 2 | 0.000 | 0.000 | 0.000 | 0 | 0 | 0 | 0 | 0 |  | 5 | 9 | 133 |
| Q091 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 2 | 1 | 1 |  | 5 | 2 | 134 |
| Q092 | 11 | 0.220 | 0.220 | 0.220 | 1 | 1 | 1 | 1 | 1 |  | 4 | 1 | 86 |
| Q093 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0 | 5 | 0 | 0 |  | 5 | 10 | 75 |
| Q094 | 9 | 0.000 | 0.000 | 0.000 | 0 | 0 | 4 | 0 | 0 |  | 5 | 5 | 46 |
| Q095 | 3 | 0.469 | 0.469 | 0.765 | 1 | 2 | 2 | 2 | 2 | yes | 5 | 2 | 34 |
| Q096 | 5 | 0.339 | 0.339 | 0.339 | 1 | 1 | 3 | 1 | 1 |  | 4 | 3 | 31 |
| Q097 | 4 | 0.139 | 0.139 | 0.000 | 1 | 0 | 9 | 0 | 1 |  | 5 | 6 | 55 |
| Q098 | 4 | 0.246 | 0.246 | 0.123 | 1 | 1 | 7 | 0 | 1 | yes | 5 | 7 | 51 |
| Q099 | 3 | 0.469 | 0.469 | 0.469 | 1 | 1 | 2 | 1 | 3 |  | 5 | 3 | 43 |
| Q100 | 7 | 0.173 | 0.275 | 0.448 | 1 | 2 | 3 | 2 | 3 |  | 5 | 2 | 27 |
| Q101 | 4 | 0.168 | 0.168 | 0.139 | 1 | 1 | 3 | 0 | 1 |  | 5 | 5 | 49 |
| Q102 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 4 | 0 | 1 | yes | 5 | 4 | 36 |
| Q103 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 2 | 1 | 3 |  | 5 | 2 | 26 |
| Q104 | 6 | 0.494 | 0.494 | 0.494 | 2 | 2 | 2 | 2 | 3 | yes | 5 | 4 | 36 |
| Q105 | 4 | 0.168 | 0.168 | 0.318 | 1 | 2 | 10 | 2 | 2 |  | 5 | 12 | 57 |
| Q106 | 3 | 0.235 | 0.469 | 0.469 | 1 | 1 | 1 | 1 | 1 |  | 2 | 2 | 16 |
| Q107 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 1 | 1 | 1 | yes | 5 | 2 | 30 |
| Q108 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 1 | 1 | 2 | yes | 5 | 2 | 29 |
| Q109 | 3 | 0.469 | 0.469 | 0.765 | 1 | 2 | 3 | 2 | 3 | yes | 5 | 3 | 33 |
| Q110 | 1 | 0.000 | 0.000 | 0.000 | 0 | 0 | 3 | 0 | 0 |  | 5 | 7 | 41 |
| Q111 | 6 | 0.000 | 0.000 | 0.000 | 0 | 0 | 3 | 0 | 0 | yes | 5 | 6 | 43 |
| Q112 | 6 | 0.303 | 0.303 | 0.494 | 1 | 2 | 2 | 2 | 2 |  | 5 | 4 | 39 |
| Q113 | 3 | 0.000 | 0.000 | 0.531 | 0 | 2 | 6 | 2 | 2 |  | 5 | 6 | 42 |
| Q114 | 6 | 0.191 | 0.303 | 0.584 | 1 | 3 | 5 | 3 | 3 | yes | 5 | 6 | 46 |
| Q115 | 5 | 0.121 | 0.121 | 0.170 | 1 | 1 | 4 | 1 | 1 |  | 5 | 6 | 48 |
| Q116 | 3 | 0.235 | 0.202 | 0.202 | 1 | 1 | 4 | 1 | 1 |  | 5 | 5 | 41 |
| Q117 | 6 | 0.000 | 0.303 | 0.494 | 0 | 2 | 4 | 2 | 2 | yes | 5 | 5 | 34 |
| Q118 | 1 | 0.000 | 1.000 | 1.000 | 0 | 1 | 2 | 1 | 1 |  | 5 | 2 | 29 |
| Q119 | 4 | 0.390 | 0.246 | 0.168 | 1 | 1 | 3 | 0 | 1 | yes | 5 | 4 | 34 |
| Q120 | 3 | 0.469 | 0.296 | 0.235 | 1 | 1 | 3 | 1 | 1 |  | 5 | 3 | 37 |
| Q121 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 1 | 1 | 2 |  | 5 | 3 | 40 |
| Q122 | 6 | 0.000 | 0.000 | 0.000 | 0 | 0 | 7 | 0 | 0 |  | 5 | 9 | 46 |
| Q123 | 4 | 0.246 | 0.390 | 0.390 | 1 | 1 | 1 | 1 | 1 |  | 4 | 1 | 21 |
| Q124 | 8 | 0.073 | 0.073 | 0.073 | 1 | 1 | 5 | 0 | 3 | yes | 5 | 3 | 35 |
| Q125 | 6 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1 | 0 | 4 | yes | 5 | 6 | 46 |
| Q126 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0 | 4 | 0 | 0 |  | 5 | 2 | 29 |
| Q127 | 3 | 0.000 | 0.000 | 0.296 | 0 | 1 | 3 | 1 | 1 |  | 5 | 3 | 30 |
| Q128 | 7 | 0.275 | 0.275 | 0.448 | 1 | 2 | 4 | 2 | 3 |  | 4 | 4 | 31 |
| Q129 | 3 | 0.136 | 0.000 | 0.296 | 1 | 1 | 2 | 1 | 1 |  | 5 | 2 | 33 |
| Q130 | 4 | 0.390 | 0.390 | 0.390 | 1 | 1 | 7 | 1 | 1 |  | 5 | 9 | 52 |
| Q131 | 3 | 0.202 | 0.182 | 0.167 | 1 | 1 | 2 | 0 | 1 |  | 5 | 7 | 47 |
| Q132 | 3 | 0.141 | 0.141 | 0.531 | 1 | 2 | 5 | 2 | 2 |  | 4 | 5 | 35 |
| Q133 | 4 | 0.637 | 0.637 | 0.637 | 2 | 2 | 2 | 2 | 2 |  | 4 | 2 | 23 |
| Q134 | 3 | 0.156 | 0.148 | 0.000 | 1 | 0 | 4 | 0 | 1 |  | 5 | 6 | 47 |
| Q135 | 4 | 0.000 | 0.000 | 0.000 | 0 | 0 | 1 | 0 | 0 |  | 5 | 4 | 34 |
| Q136 | 3 | 0.469 | 0.469 | 0.469 | 1 | 1 | 1 | 1 | 1 | yes | 5 | 1 | 27 |
| Q137 | 5 | 0.339 | 0.339 | 0.339 | 1 | 1 | 1 | 1 | 1 |  | 5 | 3 | 39 |
| Q138 | 3 | 0.469 | 0.469 | 0.469 | 1 | 1 | 2 | 1 | 1 |  | 4 | 2 | 26 |
| Q139 | 3 | 0.000 | 0.000 | 0.000 | 0 | 0 | 4 | 0 | 0 |  | 4 | 4 | 38 |
| Q140 | 7 | 0.275 | 0.275 | 0.275 | 1 | 1 | 8 | 1 | 1 |  | 5 | 4 | 40 |
| Q141 | 2 | 0.613 | 0.613 | 0.613 | 1 | 1 | 3 | 1 | 2 |  | 5 | 3 | 27 |
| Q142 | 7 | 0.448 | 0.448 | 0.448 | 2 | 2 | 3 | 2 | 2 | yes | 5 | 4 | 41 |
| Q143 | 3 | 0.469 | 0.296 | 0.202 | 1 | 1 | 3 | 0 | 1 | yes | 5 | 6 | 52 |
| Q144 | 8 | 0.000 | 0.000 | 0.000 | 0 | 0 | 2 | 0 | 1 |  | 5 | 1 | 31 |
| Q145 | 4 | 0.559 | 0.559 | 0.832 | 2 | 3 | 11 | 3 | 3 |  | 5 | 2 | 31 |
| Q146 | 3 | 0.296 | 0.469 | 1.000 | 1 | 3 | 6 | 3 | 3 |  | 5 | 4 | 33 |

## Files

In `agent_pilot/full_run/`: `answers.jsonl` and `log.jsonl` (all answers and requests), `score_full.py` (the scores) and `full_run_test.py`.

`uv run python -m experiments.multihiertt.agent_pilot.prepare --state_dir=DIR --part=rest` rebuilds what the tool needs.
