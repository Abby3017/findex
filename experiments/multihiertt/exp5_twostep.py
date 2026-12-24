"""Round 5: two steps. Take the rarest words of the best passages, then search again."""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.text import FUNCTION_WORDS, words
from experiments.multihiertt.views import bm25, view

name = sys.argv[1]
d = Data(*sys.argv[2:3])
d.eval("(baseline)", Fast([[t] for t in d.raw]).score(d.q))
print(HEADER)
f = Fast(view(name, d), "wx")
first = bm25(f, d.q)
d.eval(f"{name}: single search", first)
whole = Fast(view("full", d), "wx")
sets = [{w for w in words(t) if w not in FUNCTION_WORDS and not w.isdigit() and len(w) > 2} for t in d.text]
df = {}
for s in sets:
    for w in s:
        df[w] = df.get(w, 0) + 1
N = len(sets)


def expansion(row, k, n):
    """Words shared by the top k (rarest first for k=1), at least 5 passages wide so they can match."""
    top = np.argsort(-row, kind="stable")[:k]
    count = {}
    for j in top:
        for w in sets[j]:
            count[w] = count.get(w, 0) + 1
    best = sorted((w for w in count if df[w] >= 5), key=lambda w: (-count[w] * np.log(N / df[w]), w))
    return " ".join(best[:n])


for k in (1, 3, 5):
    for n in (10, 30):
        ex = whole.score([expansion(r, k, n) for r in first])
        for w in (0.3, 1.0):
            d.eval(f"+ {n} words from top {k}, weight {w}", norm(first) + w * norm(ex))
# Reach: how near are the other correct passages to the best-ranked correct one? (diagnosis only)
pos = {i: n for n, i in enumerate(d.ids)}
hit = []
for i, q in enumerate(d.qids):
    gold = sorted((pos[g] for g in d.rel[q]), key=lambda j: -first[i, j])
    if len(gold) > 1:
        s = whole.score([" ".join(sorted(sets[gold[0]]))])[0]
        s[gold[0]] = -1
        r = np.argsort(np.argsort(-s, kind="stable"))
        hit += [r[j] for j in gold[1:]]
hit = np.array(hit)
print(f"\nother correct passages, ranked by similarity to the best correct one: median {np.median(hit):.0f}, "
      f"in top 10 {np.mean(hit < 10):.2f}, top 100 {np.mean(hit < 100):.2f}, n={len(hit)}")
