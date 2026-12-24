"""Round 3: row variants, then several views per passage fused."""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm, rrf
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.views import bm25, view

d = Data(*sys.argv[1:2])
d.eval("(baseline)", Fast([[t] for t in d.raw]).score(d.q))
print(HEADER)
S = {}
for v in ("full", "labels", "win128/64", "rows", "rows+textwin", "rows+caption", "rows no numbers", "row windows"):
    S[v] = bm25(Fast(view(v, d), "wx"), d.q)
    d.eval(v, S[v])
for combo in (("full", "rows"), ("full", "labels"), ("rows", "labels"), ("full", "rows", "labels"), ("full", "win128/64", "rows", "labels")):
    d.eval("sum: " + " + ".join(combo), sum(norm(S[v]) for v in combo))
three = [S[v] for v in ("full", "rows", "labels")]
d.eval("max: full, rows, labels", np.maximum.reduce([norm(x) for x in three]))
d.eval("rank fusion: full, rows, labels", rrf(three))
