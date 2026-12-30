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
