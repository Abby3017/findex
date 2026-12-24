"""The two frozen setups. python -m ...final <dataset> <dev|test>   (test: once per dataset)
A: three views (full text, rows + text windows, 128-word windows) + quoted labels and year in one table
B: three views + all label signals + one search per fact on multi-hop questions
"""
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm, rank
from experiments.multihiertt.exp6_query import quoted_labels
from experiments.multihiertt.exp7_labels import by_table, in_text, spans, views_sum
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.score import report


def setups(d):
    sp = spans(d)
    V, table = views_sum(d), norm(by_table(d, sp, True))
    flat = [x for f in d.facts for x in f]
    at = np.cumsum([0] + [len(f) for f in d.facts])
    pf = views_sum(d, flat)
    fact = np.array([pf[a:b].mean(0) for a, b in zip(at, at[1:])]) * d.multi[:, None]
    return V + table, V + table + norm(quoted_labels(d)) + norm(in_text(d, sp)) + fact


if __name__ == "__main__":
    d = Data(sys.argv[1], sys.argv[2])
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    okapi = BM25Okapi([tok(t) for t in d.raw])
    old = np.array([okapi.get_scores(tok(q)) for q in d.q])
    A, B = setups(d)
    rows = [("score.py baseline (rank_bm25)", old), ("BM25, standard word weights", Fast([[t] for t in d.raw]).score(d.q)), ("A", A), ("B", B)]
    print(f"{len(d.qids)} questions, {d.multi.sum()} multi-hop\n{HEADER}")
    ranked = [d.eval(n, s) for n, s in rows]
    for (n, _), r in zip(rows, ranked):
        report(n, r, d.rel, ranked[0])
