"""Round 8: learn the weights of the signals by logistic regression, 5 folds over dev questions, scored out of fold."""
import numpy as np
from sklearn.linear_model import LogisticRegression

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm
from experiments.multihiertt.exp6_query import quoted_labels
from experiments.multihiertt.exp7_labels import by_table, in_text, spans
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.views import bm25, view

d = Data()
d.eval("(baseline)", Fast([[t] for t in d.raw]).score(d.q))
print(HEADER)
sp = spans(d)
feats = [norm(bm25(Fast(view(v, d), "wx"), d.q)) for v in ("full", "rows+textwin", "win128/64")]
feats += [norm(quoted_labels(d)), norm(in_text(d, sp)), norm(by_table(d, sp, True))]
equal = sum(feats)
d.eval("equal weights", equal)
F = np.stack(feats, -1)
y = np.array([[i in d.rel[q] for i in d.ids] for q in d.qids])
pool = np.argsort(-equal, axis=1, kind="stable")[:, :300]
fold = np.arange(len(d.qids)) % 5          # question order is a hash of the text
for name, X in (("linear", F), ("linear + squares", np.concatenate([F, F ** 2], -1))):
    out = np.zeros_like(equal)
    for k in range(5):
        tr = np.flatnonzero(fold != k)
        m = LogisticRegression(C=1.0, max_iter=500).fit(
            np.concatenate([X[i, pool[i]] for i in tr]), np.concatenate([y[i, pool[i]] for i in tr]))
        for i in np.flatnonzero(fold == k):
            out[i] = X[i] @ m.coef_[0]
    d.eval(f"learned weights, out of fold: {name}", out)
print("last-fold weights:", m.coef_[0].round(1))
