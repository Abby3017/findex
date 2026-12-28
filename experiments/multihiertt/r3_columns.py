"""Row-and-column pieces after MixRAG (arXiv 2504.09554), built by rules instead of a language model. Dev only.
python -m ...r3_columns <dataset>
column piece  = caption, column header (all its levels), and every row label below it with the section it sits in
section piece = section label, its row labels, and the column headers (one level up in the row hierarchy)"""
import sys

from experiments.multihiertt.common import HEADER
from experiments.multihiertt.engine import norm
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_combine import year_rule
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.text import blocks, header_rows
from experiments.multihiertt.views import bm25


def table_pieces(t):
    cols, secs, caption = [], [], ""
    for kind, rows in blocks(t):
        if kind == "text":
            caption = " ".join(rows[-1].split()[-25:])
            continue
        h, width, section, path = header_rows(rows), max(map(len, rows)), "", []
        head = [" ".join(dict.fromkeys(r[j] for r in rows[:h] if j < len(r) and r[j])) for j in range(width)]
        for r in rows[h:]:
            if not any(r[1:]):
                section = r[0]
            path.append((section, r))
        for j in range(1, width):
            below = [f"{s} {r[0]}" if s != r[0] else s for s, r in path if j < len(r) and r[j]]
            if below:
                cols.append(f"{caption} {head[0]} {head[j]} : " + " ; ".join(below))
        for s in dict.fromkeys(s for s, _ in path):
            secs.append(f"{caption} {s} : " + " ; ".join(r[0] for x, r in path if x == s) + " : " + " ; ".join(head))
        caption = ""
    return cols, secs


if __name__ == "__main__":
    name = sys.argv[1]
    d, _ = get(name)
    P = best_scores(d)
    made = [table_pieces(t) for t in d.text]
    show = lambda n, s: d.eval(n, year_rule(d, s))
    show("combined (search)", P)
    print(HEADER)
    for n, pick in (("columns", lambda c, s: c), ("sections", lambda c, s: s), ("columns and sections", lambda c, s: c + s)):
        x = norm(bm25(Fast([pick(*m) or [""] for m in made], "wx"), d.q))
        show(f"{n} alone", x)
        show(f"combined + {n}", P + x)
        show(f"combined + half {n}", P + .5 * x)
