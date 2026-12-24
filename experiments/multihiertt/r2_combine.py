"""Round 2 combined: python -m ...r2_combine <dataset> [siblings]   (dev only)
base = setup A with word pairs within 16 words, halved when a passage names none of the question's years."""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER
from experiments.multihiertt.engine import rank
from experiments.multihiertt.exp7_labels import YEAR
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.score import report


def year_rule(d, s):
    """Halve passages that name none of the question's years. Questions without a year are unchanged."""
    has = [set(YEAR.findall(t)) for t in d.text]
    keep = np.array([[1.0 if not (y := set(YEAR.findall(q))) or y & h else 0.5 for h in has] for q in d.q])
    return s * keep


if __name__ == "__main__":
    name, step = sys.argv[1], (sys.argv[2:] or [""])[0]
    d, A = get(name)
    P = best_scores(d)
    Y = year_rule(d, P)
    runs = {"setup A": A}
    if not step:
        from experiments.multihiertt.r2_query_more import best
        runs |= {"A + year rule": year_rule(d, A), "pairs": P, "pairs + year rule": Y, "with hypothetical tables (possible memorisation): A": best(name, d)}
    else:
        from experiments.multihiertt.r2_data_sib import sibling_scores, transfer
        runs["pairs + year rule"] = Y
        if name == "multiheirtt":
            runs["pairs + year rule + sibling step, out of fold"] = sibling_scores(base=Y)
        else:
            runs["pairs + year rule + sibling step trained on MultiHiertt"] = transfer(d, Y)
    base = rank(A, d.ids, d.qids)
    d.eval("setup A", A)
    print(HEADER)
    for n, s in runs.items():
        report(n, d.eval(n, s), d.rel, base)
