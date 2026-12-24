"""Round 4: multi-hop search on one representation. The full question is always one of the searches."""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm, rrf
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.views import bm25, view

name = sys.argv[1]
d = Data(*sys.argv[2:3])
d.eval("(baseline)", Fast([[t] for t in d.raw]).score(d.q))
print(HEADER)
f = Fast(view(name, d), "wx")
full = bm25(f, d.q)
flat = [x for fs in d.facts for x in fs]
at = np.cumsum([0] + [len(fs) for fs in d.facts])
fact = bm25(f, flat)
per = [fact[a:b] for a, b in zip(at, at[1:])]
only = lambda s: np.where(d.multi[:, None], s, full)          # one-hop questions keep the single search
d.eval(f"{name}: single search", full)
F = norm(full)
d.eval("best fact score", only(np.array([np.maximum(a, norm(p).max(0)) for a, p in zip(F, per)])))
d.eval("sum of raw fact scores", only(np.array([p.sum(0) for p in per])))
d.eval("question + mean of normed facts", only(np.array([a + norm(p).mean(0) for a, p in zip(F, per)])))
d.eval("rank fusion, question + facts", only(np.concatenate([rrf([a[None]] + [x[None] for x in p]) for a, p in zip(full, per)])))


def cover(row, p, slots):
    """Each fact puts its best new passage first, in turn; then the single search fills the rest."""
    order, out = np.argsort(-row, kind="stable")[:1000], []
    lists = [np.argsort(-x, kind="stable")[:50] for x in p]
    for _ in range(slots):
        for ls in lists:
            out += [next(j for j in ls if j not in out)]
    return [d.ids[j] for j in list(dict.fromkeys(out + order.tolist()))]


def top_then_cover(row, p, keep):
    order = np.argsort(-row, kind="stable")[:1000].tolist()
    out = order[:keep]
    for x in p:
        out.append(next(j for j in np.argsort(-x, kind="stable") if j not in out))
    return [d.ids[j] for j in dict.fromkeys(out + order)]


base = d.eval("(single search again)", full)
d.eval("cover: one per fact first", {q: cover(full[i], per[i], 1) if d.multi[i] else base[q] for i, q in enumerate(d.qids)})
for keep in (1, 3, 5):
    d.eval(f"top {keep}, then one per fact", {q: top_then_cover(full[i], per[i], keep) if d.multi[i] else base[q] for i, q in enumerate(d.qids)})
