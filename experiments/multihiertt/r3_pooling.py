"""How to turn piece scores into one passage score. Dev only. python -m ...r3_pooling <dataset>
Pieces: table rows and 128-word text windows. Each way is scored alone, then in place of the rows view in the combined setup."""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER
from experiments.multihiertt.engine import norm
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_combine import year_rule
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.text import table_views, windows
from experiments.multihiertt.views import text_of

name = sys.argv[1]
d, _ = get(name)
groups, is_row = [], []
for t in d.text:
    text = [w for x in text_of(t) for w in windows(x, 128, 64)]
    rows = [r for _, _, ls in table_views(t) for r in ls]
    groups.append(text + rows or [""])
    is_row += [False] * len(text) + [True] * len(rows) or [False]
f, is_row = Fast(groups, "wx"), np.array(is_row)
s = f.score(d.q, 1, best=False) + f.score(d.q, 2, best=False)
end = np.append(f.start[1:], s.shape[1])
top = np.zeros((5, len(d.q), len(f.start)))                 # the five best pieces of every passage, best first
for p, (a, b) in enumerate(zip(f.start, end)):
    k = min(5, b - a)
    top[:k, :, p] = -np.sort(-s[:, a:b], 1)[:, :k].T
part = lambda m: np.maximum.reduceat(np.where(m, s, 0), f.start, axis=1)
ways = {"best piece": top[0], "best 2 added": top[:2].sum(0), "best 3 added": top[:3].sum(0),
        "best + half of 2nd": top[0] + .5 * top[1], "all pieces added": np.add.reduceat(s, f.start, axis=1),
        "average of all": np.add.reduceat(s, f.start, axis=1) / (end - f.start),
        "best row + best text": part(is_row) + part(~is_row), "best + half of the other kind": top[0] + .5 * np.minimum(part(is_row), part(~is_row))}
C = best_scores(d)
d.eval("combined (search)", year_rule(d, C))
print(HEADER)
for n, x in ways.items():
    d.eval(f"{n}, alone", x)
for n, x in ways.items():
    d.eval(f"combined, rows view by: {n}", year_rule(d, C - norm(top[0]) + norm(x)))
