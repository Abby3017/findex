"""Round 1: cleaning, tokens, pieces, rows, context, fields. BM25 only, one change at a time."""
import re
import sys

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import BM25, norm, terms
from experiments.multihiertt.text import blocks, table_text, table_views, windows

d = Data(*sys.argv[1:2])
print(HEADER)
plain = lambda s: re.findall(r"[a-z0-9]+", s.lower())
bi = lambda s: terms(s, True)
run = lambda name, pieces, tok=terms, **k: (d.eval(name, (s := BM25(pieces, tok, **k).score(d.q))), s)[1]

run("baseline: raw text, plain words", [[t] for t in d.raw], plain)
run("+ cleaning", [[t] for t in d.text], plain)
full = run("+ stemming, stop words", [[t] for t in d.text])
run("+ word pairs", [[t] for t in d.text], bi)
run("b=0.4", [[t] for t in d.text], b=0.4)
run("b=1.0", [[t] for t in d.text], b=1.0)

run("tables only (text if none)", [["\n".join(" ".join(r) for k, b in blocks(t) if k == "table" for r in b) or t] for t in d.text])
split = run("pieces: each table, each text run", [table_text(t) for t in d.text])
for size, over in ((128, 0), (128, 64), (256, 0), (256, 128)):
    run(f"pieces: {size} words, overlap {over}", [windows(t, size, over) for t in d.text])

views = [table_views(t) for t in d.text]
texts = [[" ".join(b) for k, b in blocks(t) if k == "text"] for t in d.text]
run("rows as text, whole table", [x + ["\n".join(ls) for _, _, ls in v] for x, v in zip(texts, views)])
run("rows as text, one piece per row", [x + [l for _, _, ls in v for l in ls] for x, v in zip(texts, views)])
run("context line + table", [x + [f"{c} {h} " + "\n".join(ls) for c, h, ls in v] for x, v in zip(texts, views)])
nonum = lambda s: re.sub(r"[\d.,$%]+", " ", s)
lab = run("labels and headers only (text if no table)", [[" . ".join(ls)] if ls else [t] for ls, t in zip(d.labels, d.text)])
labbi = run("labels and headers, word pairs", [[" . ".join(ls)] if ls else [t] for ls, t in zip(d.labels, d.text)], bi)
run("each label its own piece", [ls or [""] for ls in d.labels])

d.eval("full + labels", norm(full) + norm(lab))
d.eval("full + label word pairs", norm(full) + norm(labbi))
d.eval("max(full, table/text pieces, labels)", __import__("numpy").maximum.reduce([norm(full), norm(split), norm(lab)]))
d.eval("full + pieces + labels", norm(full) + norm(split) + norm(lab))
kw = BM25([[t] for t in d.text]).score(d.kw)
d.eval("full text, cached LLM keywords", kw)
d.eval("full text, question + keywords", norm(full) + norm(kw))
