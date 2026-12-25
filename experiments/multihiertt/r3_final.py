"""Same-filing step after the header-aware reranker (MultiHiertt dev, out of fold). python -m ...r3_final <none|blend|add>
blend: search and reranker each 0..1 on the top 20, the rest below. add: the reranker's 0..1 score added to the search score."""
import sys

import numpy as np

from experiments.multihiertt.engine import rank
from experiments.multihiertt.r2_combine import year_rule
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.r2_data_sib import sibling_scores
from experiments.multihiertt.r2_rerank import blend
from experiments.multihiertt.r3_focus import Reranker
from experiments.multihiertt.score import report

how = sys.argv[1]
d, _ = get("multiheirtt")
C = year_rule(d, best_scores(d))
top, r, R = np.argsort(-C, 1, kind="stable")[:, :20], Reranker(d, "multiheirtt"), np.full(C.shape, np.nan)
for i, q in enumerate(d.q):
    R[i, top[i]] = r.score(f"{i:04d}", q, top[i])
lo, hi = np.nanmin(R, 1, keepdims=True), np.nanmax(R, 1, keepdims=True)
B = {"none": C, "blend": blend(C, R), "add": C + np.nan_to_num((R - lo) / (hi - lo))}[how]
S = sibling_scores(base=B)
np.save(f"{r.folder}/sib_{how}.npy", S)
for n, s in ((f"{how}, before the same-filing step", B), (f"{how}, with the same-filing step", S)):
    report(n, d.eval(n, s), d.rel, rank(C, d.ids, d.qids))
