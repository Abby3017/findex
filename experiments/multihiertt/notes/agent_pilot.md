# Agent pilot: can an agent find the related passages?

## Summary

**Yes, on this small sample. An agent that reads passages clearly beats the search. Simple rules do not.**

| nDCG@10 | 20 pilot questions | All 146 development questions |
|---|---:|---:|
| A. Frozen search | 0.286 | 0.259 |
| B. Simple rule, no language model | 0.304 | **0.241** |
| **C. Agent** | **0.443** | not run |

- **The agent gains 0.157 over the search** (95% range 0.072 to 0.241). It has 27 of the 79 correct passages in the top 10, against 17, and lost none that the search had.
- **About half of the gain is a better first passage** (correct for 16 of 20 questions, against 11). The other half is related passages placed below it.
- **The simple rule does not work.** Its small gain on the 20 questions is within chance (-0.026 to +0.066), and on all 146 it loses 0.018 (range -0.034 to -0.003).
- **Most correct passages stay out of reach.** The agent was shown only 30 of the 79. At least 13 of the 79 are about another company than the question, so no reading of the report can lead to them.
- **Only 3 of the 10 correct passages the agent added help to answer the question.** The other 7 are parts of the same section: they match the labels but do not hold the figures asked for.
- **Cost:** about 37 seconds and 0.28 dollars per question, estimated at 4 dollars per million input tokens and 20 per million output tokens.

**Is it worth building with a paid model?** Worth one larger test, not yet a build. Running all 146 development questions would cost about 40 dollars and
would show whether the gain is real. If the aim is right answers rather than label scores, the part to keep is choosing the first passage.

**Twenty questions can show only large differences.** The range for the agent is wide, and there was one run, with one model.

## How it was done

1. 20 questions were drawn from the 146 with a fixed seed (20), before any score per question was seen.
2. The rule for B, the tool, the instructions and the scoring code were committed before the first agent started.
3. Five agents answered four questions each, at most three at once. All answers were committed before the labels were used.
4. The test half was not touched. Ids, file order and neighbouring ids are not used anywhere. The tool shows random letter codes.

**B, the simple rule.** It starts at the five best passages of the search. Two passages are related when they share rare names, exact amounts, years, or wording
where one ends and the other begins. The strength doubles when one ends by announcing a table, or inside a sentence, and the other can continue it. A related
passage gets up to 0.7 of the score of the passage that led to it. These numbers were set so that about three of the ten first passages change, without labels.

**C, the agent.** Its `search` uses BM25 on text windows and table rows. It leaves out the quoted-label and nearby-word scores of the frozen search, which take
too long for single queries. `related` uses the clues of B.

## Scores

20 questions, 79 correct passages. Differences are against A.

| | nDCG@10 | difference [95%] | recall@10 | difference [95%] | Correct in top 10 | Correct first |
|---|---:|---|---:|---|---:|---:|
| A. Frozen search | 0.286 | | 0.226 | | 17 | 0.55 |
| B. Simple rule | 0.304 | +0.018 [-0.026, +0.066] | 0.251 | +0.025 [+0.000, +0.062] | 19 | 0.55 |
| **C. Agent** | **0.443** | +0.157 [+0.072, +0.241] | **0.350** | +0.124 [+0.054, +0.202] | **27** | **0.80** |

All 146 development questions, 631 correct passages:

| | nDCG@10 | difference [95%] | recall@10 | difference [95%] | Correct in top 10 | Correct first |
|---|---:|---|---:|---|---:|---:|
| A. Frozen search | 0.259 | | 0.219 | | 118 | 0.47 |
| B. Simple rule | 0.241 | -0.018 [-0.034, -0.003] | 0.227 | +0.007 [-0.005, +0.020] | 122 | 0.37 |

### Where the agent's gain comes from

These checks were chosen after the scores were known.

| | nDCG@10 | difference to A [95%] | Correct in top 10 |
|---|---:|---|---:|
| Only the agent's first passage, then the search | 0.358 | +0.072 [+0.012, +0.138] | 19 |
| The whole list | 0.443 | +0.157 [+0.072, +0.241] | 27 |
| The whole list, without Q12 (19 questions, A is 0.301) | 0.448 | +0.147 [+0.059, +0.233] | 26 |
| The whole list, without the 6 questions with outside knowledge (14 questions, A is 0.241) | 0.437 | +0.195 [+0.102, +0.289] | 20 |

| Passages the agent listed | Listed | Marked as correct |
|---|---:|---:|
| First passage | 20 | 16 |
| Same section | 33 | 9 |
| Alternative answers | 12 | 2 |

The agent's own free-text searches first showed 7 of the 10 added passages, and `related` showed 3.

### Why the simple rule fails

- It moves up relatives of all five first results, and the first result itself is wrong for about half of the questions.
- Even when it starts at a correct passage, only 32 of 485 other correct passages (7%) are among the ten it finds, and 99 (20%) among its first hundred.
- Many annual reports repeat the same names, years and phrases in hundreds of passages. The rule finds the right company, but not the right section.

## Per question

| | Correct passages | nDCG A | B | C | Found A | B | C | Listed by agent | Of these correct | Shown to agent |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Q01 | 6 | 0.13 | 0.10 | 0.30 | 1 | 1 | 1 | 6 | 1 | 1 |
| Q02 | 4 | 0.39 | 0.15 | 0.83 | 1 | 1 | 3 | 6 | 3 | 3 |
| Q03 | 4 | 0.00 | 0.39 | 0.00 | 0 | 1 | 0 | 6 | 0 | 2 |
| Q04 | 6 | 0.00 | 0.00 | 0.12 | 0 | 0 | 1 | 6 | 1 | 1 |
| Q05 | 5 | 0.34 | 0.34 | 0.34 | 1 | 1 | 1 | 3 | 1 | 1 |
| Q06 | 4 | 0.39 | 0.39 | 0.83 | 1 | 1 | 3 | 3 | 3 | 3 |
| Q07 | 3 | 0.47 | 0.47 | 0.23 | 1 | 1 | 1 | 3 | 1 | 1 |
| Q08 | 5 | 0.34 | 0.34 | 0.34 | 1 | 1 | 1 | 1 | 1 | 2 |
| Q09 | 3 | 0.47 | 0.47 | 0.47 | 1 | 1 | 1 | 1 | 1 | 1 |
| Q10 | 4 | 0.14 | 0.13 | 0.39 | 1 | 1 | 1 | 5 | 1 | 1 |
| Q11 | 3 | 0.47 | 0.47 | 0.47 | 1 | 1 | 1 | 2 | 1 | 1 |
| Q12 | 5 | 0.00 | 0.00 | 0.34 | 0 | 0 | 1 | 1 | 1 | 1 |
| Q13 | 4 | 0.41 | 0.44 | 0.64 | 2 | 2 | 2 | 5 | 2 | 2 |
| Q14 | 3 | 0.47 | 0.47 | 0.47 | 1 | 1 | 1 | 4 | 1 | 1 |
| Q15 | 3 | 0.47 | 0.47 | 0.77 | 1 | 1 | 2 | 2 | 2 | 2 |
| Q16 | 2 | 0.00 | 0.00 | 0.00 | 0 | 0 | 0 | 3 | 0 | 0 |
| Q17 | 3 | 0.47 | 0.47 | 0.47 | 1 | 1 | 1 | 1 | 1 | 1 |
| Q18 | 4 | 0.64 | 0.77 | 0.83 | 2 | 3 | 3 | 3 | 3 | 3 |
| Q19 | 3 | 0.00 | 0.00 | 0.47 | 0 | 0 | 1 | 1 | 1 | 1 |
| Q20 | 5 | 0.13 | 0.21 | 0.55 | 1 | 1 | 2 | 3 | 2 | 2 |

### Cost per question

| | Searches | Passages read | Seconds from start to answer | Characters of tool output |
|---|---:|---:|---:|---:|
| Q01 | 5 | 9 | 55 | 91,026 |
| Q02 | 5 | 9 | 49 | 67,578 |
| Q03 | 5 | 7 | 39 | 71,587 |
| Q04 | 4 | 9 | 53 | 101,836 |
| Q05 | 5 | 5 | 123 | 73,661 |
| Q06 | 5 | 4 | 91 | 64,711 |
| Q07 | 5 | 4 | 91 | 48,704 |
| Q08 | 5 | 2 | 91 | 53,044 |
| Q09 | 5 | 1 | 36 | 52,434 |
| Q10 | 5 | 9 | 63 | 73,494 |
| Q11 | 5 | 4 | 89 | 54,388 |
| Q12 | 5 | 1 | 109 | 47,680 |
| Q13 | 5 | 7 | 84 | 78,173 |
| Q14 | 5 | 4 | 87 | 92,503 |
| Q15 | 5 | 2 | 80 | 57,061 |
| Q16 | 5 | 6 | 83 | 61,594 |
| Q17 | 5 | 2 | 113 | 57,455 |
| Q18 | 4 | 3 | 97 | 47,284 |
| Q19 | 5 | 4 | 101 | 65,660 |
| Q20 | 5 | 4 | 96 | 62,191 |
| **Mean** | **4.9** | **4.8** | **82** | **66,103** |

- **Time:** agents opened several questions at once, so the seconds above overlap. The five agents worked 740 seconds in total, or 37 seconds per question.
- **Tokens, from the agents' own logs, per question:** 34,800 new input, 332,400 read again from the cache, 1,800 output. The instructions of the agent program
  itself are included. The tool output alone is about 16,500 tokens, estimated at four characters per token.
- **Price:** 0.28 dollars, with cache writes at 1.25 times and cache reads at 0.05 times the input price. This is an estimate, not a bill.
  With cache writes at 2 times the input price it is 0.38 dollars.
- The search limit was the real limit: 18 of 20 questions used all five searches, and none came near 15 reads.

## Did it follow the wrong company?

**Once in 20 questions.** In Q16 it chose American Water Works, but both correct passages are from Everest Re. The question ("the sum of all Shares that are
positive in 2017") names no company, and the text of both fits. In Q10 and Q16 it also listed a second company, marked as a less likely alternative.

The wrong report of the right company was as large a problem. In Q04 and Q07 the correct table was in its list, but below the same table from another year's report.
In Q03 it chose the right company, but other passages than the labels.

## Do the added passages help to answer?

The agent put ten correct passages in the top 10 that the search did not have. Each was checked in the text.

| | Passages | Questions |
|---|---:|---|
| Hold the answer or part of it | 3 | Q04 (the table), Q12 (the reserve, not the total expenses), Q19 (the table) |
| Same section, without the figures asked for | 7 | Q02 (two), Q06 (two), Q15, Q18, Q20 |

So most of the recall gain matches the labels only. The better first passage is what helps a reader.
24 of the 33 "same section" passages are not marked as correct. Some do look like the same section, for example Q14, where the net credit losses add up.

## Was it blind?

- **No direct access.** Every command of all five agents was checked with `audit.py`. They ran only the tool, so no question was dropped.
  The agents could have opened the files. Only the instructions stopped them, not the system.
- **Outside knowledge was declared for 6 questions.** In Q09, Q15 and Q17 it was only the name of the parent company, and in Q07 the name of the company.
  In Q11 it supported a second passage, which was not correct. **In Q12 it supported the choice of the correct passage.** Without Q12 the gain is +0.147.
- An agent may use memory without noticing it, and these are real, public reports. This cannot be excluded.
- **Not as instructed:** four of the five agents opened several questions at once instead of one at a time. In Q01, Q05, Q14, Q19 and Q20 part of the tool
  output was cut off on screen. The agents did not open the saved copy, so they saw less than they paid for. The tool refused three requests.

## Worked examples

**Q06, found by reading on (nDCG 0.39 to 0.83).** The question asks for the sum of four operating cost lines in 2013. The first result of the search is Waste Management's
table of operating expenses. The agent then found "Depreciation and Amortization ..." (rank 540 in the search) and "Restructuring The following table
summarizes ..." (rank 212). Its reason for the second: the same acquisitions and the same 2012 restructuring are named in both. Neither shares the question's words.

**Q02, a chain of cut passages (0.39 to 0.83).** The best result is a table of gas deliveries for 2017 and 2016.

1. One passage ends "CECONY's results of gas operations for the year ended December 31, 2017 compared with ... 2016 is as follows" (rank 6,301).
2. The next opens with that table and ends "CECONY's gas sales and deliveries ... in 2017 compared with 2016 were" (rank 1,760).
3. The best result opens with the table announced there.

The agent rebuilt this chain, and all three are marked as correct. The fourth correct passage is about Aon Hewitt, another company.

**Q07, the right table in the wrong report (0.47 to 0.23).** The question asks for the change in fuel surcharge revenue from 2012 to 2013. Union Pacific's 2013 and 2014 reports both give
2.6 billion dollars for both years. The agent put the 2013 report first, which is a sensible choice, but the labels mark the 2014 report. The other two correct passages
are about a toy company and a bank.

## Files

| File in `agent_pilot/` | What it does |
|---|---|
| `clues.py`, `simple_rule.py` | The clues and approach B |
| `tool.py`, `session.py`, `cards.py`, `text_search.py` | The agent's tool, its limits, the cards and the search |
| `prepare.py`, `collect.py`, `audit.py` | Draw the questions, gather the answers, check the agents' commands |
| `score_pilot.py`, `explain.py` | The scores and the checks above |
| `answers.jsonl`, `log.jsonl` | All answers with reasons, and every request |

## The agent instructions, word for word

`ASK_PATH` stood for the path of the tool. The last line was followed by four question handles.

`````text
You answer search tasks over passages from annual reports of many companies. The reports were cut into pieces, so one report section is usually spread over several passages. A passage may end with "as follows:" while the table it announces opens another passage.

For each question handle listed at the end, do this, one question at a time and in the given order:

1. Find the passage that answers the question.
2. Then find other parts of the same report section: the text before it, the text after it, and tables or notes that belong to it. Use the names, years and amounts, and how one passage ends and another begins.

You have one tool, a command line program. Its path is:

    ASK_PATH

    ASK_PATH start Q01                the question and five passages to begin with, in random order
    ASK_PATH search Q01 "free text"   ten passages for your own search words
    ASK_PATH related Q01 ABC          ten passages that may be neighbours of passage ABC
    ASK_PATH read Q01 ABC             the whole passage ABC
    ASK_PATH submit Q01 - <<'EOF'     your final answer as JSON, once per question
    {...}
    EOF

Results show a letter code, a snippet and a card with names, years, units, first and last line and row labels. The cards and the `related` results are made by simple rules and can be wrong. Per question you have 5 calls of `search` and `related` together, and 15 reads. The tool refuses more.

Rules:

- Run only this program. Do not open, list or search any other file or folder, do not run other commands, do not use the internet and do not start other agents.
- Use only the text the tool shows you. Do not use what you remember about companies or their reports. If a choice does rest on something you remember, say so in "outside_knowledge".
- Similar tables from other companies or other years are common. Check that names, years and amounts agree before you call a passage part of the same section.
- It is fine to say that no passage fits.

The final answer is a ranked list, best first, of at most 15 passages. Put the passage that answers the question first, then the other parts of its section, surest first. Leave out passages you do not believe in. Format:

    {
      "none_fits": false,
      "company": "the company the section is about, if the text shows it, else unknown",
      "passages": [
        {"code": "ABC", "role": "answers", "reason": "one line"},
        {"code": "DEF", "role": "same section", "reason": "one line"}
      ],
      "outside_knowledge": "none, or what you used"
    }

"role" is "answers" or "same section". After the last question, reply with one line per question: the handle and how sure you are (high, medium, low). Do not repeat the answers.

Your questions:
`````
