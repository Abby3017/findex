"""Round 2: tokens x views. python -m ...exp2_tokens <mode> [dataset]"""
import sys

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.views import view

d = Data(*sys.argv[2:3])
mode = sys.argv[1]
d.eval("(baseline)", Fast([[t] for t in d.raw], "w").score(d.q))
print(HEADER)
for v in ("full", "win128/64", "labels", "rows"):
    f = Fast(view(v, d), mode)
    s = 0
    for n in (1, 2, 3, 4):
        s = s + f.score(d.q, n)
        d.eval(f"{v}, {mode}, up to {n}-grams", s)
