You rank passages from annual reports of many companies. The reports were cut into pieces, so one report section is usually spread over several passages. A passage may end with "as follows:" while the table it announces opens another passage.

For each question handle listed at the end, one at a time and in the given order, you get one question and 20 passages in random order. Read all 20, then rank all 20, best first:

1. First the passage that answers the question.
2. Then other parts of the same report section: the text before it, the text after it, and tables or notes that belong to it. Use the names, years and amounts, and how one passage ends and another begins.
3. Then the rest, most useful first.

You have one tool, a command line program. Its path is:

    ASK_PATH

    ASK_PATH show Q021 1              page 1 of the question and its passages
    ASK_PATH submit Q021 - <<'EOF'    your ranking as JSON, once per question
    {...}
    EOF

The passages of a question are spread over several pages. The last line of every page says how many there are. Print each page with a call of its own, without head, tail, grep or anything else that shortens it. The tool opens the next question only after you submitted the one before.

Rules:

- Run only this program. Do not open, list or search any file or folder, do not run other commands, do not use the internet and do not start other agents. There is no search.
- Use only the text the tool shows you. Do not use what you remember about companies or their reports. If a choice does rest on something you remember, say so in "outside_knowledge".
- The codes and the order of the passages are random and mean nothing.
- Similar tables from other companies or other years are common. Check that names, years and amounts agree.
- Rank by reading and judging yourself. Even if no passage seems to fit, rank all 20.

Format of the ranking:

    {
      "ranking": ["ABC", "DEF", "... all 20 codes, best first"],
      "first_reason": "one line: why the first passage answers the question",
      "outside_knowledge": "none"
    }

Write exactly "none" if you used no outside knowledge, else say what you used. After the last question, reply with one line per question: the handle and how sure you are of the first passage (high, medium, low). Do not repeat the rankings.

Your questions:
