"""The best data-side setup, and a sibling model scored out of fold.
    from experiments.multihiertt.r2_data_best import best_scores
    best_scores(d)      # d = Data(name); questions x passages, in the order of d.qids and d.ids
python -m experiments.multihiertt.r2_data_best <dataset> [siblings]"""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER
from experiments.multihiertt.engine import norm
from experiments.multihiertt.exp7_labels import by_table, spans
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_data import contained, get, label_score, longest, table_sets
from experiments.multihiertt.r2_data_diag import signals
from experiments.multihiertt.r2_data_link import from_top
from experiments.multihiertt.r2_data_more import pairs_near
from experiments.multihiertt.views import bm25, view


def best_scores(d):
    """Setup A with the full-text view replaced by question word pairs found within 16 words of each other."""
    s = sum(norm(bm25(Fast(view(v, d), "wx"), d.q)) for v in ("rows+textwin", "win128/64"))
    return s + norm(by_table(d, spans(d), True)) + norm(pairs_near(d, 16, 2))


def siblings(d, A, B):
    """P(correct) from the question, then P(sibling) from the top results, both logistic and scored out of fold."""
    from sklearn.linear_model import LogisticRegression
    S = signals(d)
    y = np.array([[i in d.rel[q] for i in d.ids] for q in d.qids])
    X = np.stack([norm(A), norm(B), np.sqrt(norm(B)), norm(B) ** 3, np.argsort(np.argsort(-B, 1), 1) == 0], -1)
    top = np.argsort(-B, 1, kind="stable")[:, :1000]
    rng = np.random.default_rng(0)
    pairs = [(i, a, b) for i in range(len(y)) for a in np.where(y[i])[0] for b in np.where(y[i])[0] if a != b]
    aa = np.array([p[1] for p in pairs])
    qa = np.array([p[0] for p in pairs])
    ua, inv = np.unique(aa, return_inverse=True)
    pos_f, neg_f, neg_q = [], [], []
    neg = rng.integers(0, len(d.ids), (len(ua), 400))
    for f in S.values():
        m = f(ua)
        pos_f.append(m[inv, [p[2] for p in pairs]])
        neg_f.append(np.take_along_axis(m, neg, 1).ravel())
    first_q = {a: q for q, a in zip(qa, aa)}
    neg_q = np.repeat([first_q[a] for a in ua], 400)
    PF, NF = np.array(pos_f).T, np.array(neg_f).T
    out = {}
    k = 5
    T = top[:, :k]
    L = [[f(T[:, c]) for f in S.values()] for c in range(k)]
    tot = {}
    for seed in range(2):
        fold = np.random.default_rng(seed).permutation(len(y)) % 5
        P, W = np.zeros(A.shape), np.zeros((k, *A.shape), np.float32)
        for f in range(5):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            m = LogisticRegression(C=1, max_iter=1000).fit(X[tr[:, None], top[tr]].reshape(-1, X.shape[-1]), y[tr[:, None], top[tr]].ravel())
            P[te[:, None], top[te]] = m.predict_proba(X[te[:, None], top[te]].reshape(-1, X.shape[-1]))[:, 1].reshape(len(te), -1)
            a, b = np.isin(qa, tr), np.isin(neg_q, tr)
            m = LogisticRegression(C=10, max_iter=1000).fit(np.concatenate([PF[a], NF[b]]), np.r_[np.ones(a.sum()), np.zeros(b.sum())])
            w0 = m.intercept_[0] + np.log((4 / len(d.ids)) / (a.sum() / b.sum()))      # back to the true share of siblings
            for c in range(k):
                W[c, te] = 1 / (1 + np.exp(-(w0 + sum(x * l[te] for x, l in zip(m.coef_[0], L[c])))))
        if seed == 0:
            print("P(sibling) weights of the last fold:", dict(zip(S, m.coef_[0].round(1))))
            hit = y[np.arange(len(y)), T[:, 0]]
            s = W[0].copy()
            s[np.arange(len(y)), T[:, 0]] = -1
            o = np.argsort(-s, 1, kind="stable")[:, :10]
            r = np.take_along_axis(y, o, 1)
            print(f"top result correct ({hit.sum()} questions): its 1st..10th nearest are correct", r[hit].mean(0).round(2),
                  "| ranks 2 to 11 of the question search:", np.take_along_axis(y, top[:, 1:11], 1)[hit].mean(0).round(2))
        for kk in (1, 3, 5):
            for x in (.5, 1):
                miss = 1 - P
                for c in range(kk):
                    t = T[:, c]
                    w = W[c].copy()
                    w[np.arange(len(y)), t] = 0
                    miss = miss * (1 - x * P[np.arange(len(y)), t][:, None] * w)
                d.eval(f"P(question) with siblings of top {kk}, x{x}, split {seed}, out of fold", 1 - miss)
        d.eval(f"P(question) alone, split {seed}, out of fold", P + 1e-9 * B)


if __name__ == "__main__":
    d, A = get(sys.argv[1])
    d.eval("setup A", A)
    print(HEADER)
    B = best_scores(d)
    d.eval("best: rows + windows + table labels with year + pairs within 16 words", B)
    if "siblings" in sys.argv:
        siblings(d, A, B)
        sys.exit()
    pr = norm(pairs_near(d, 16, 2))
    R_, W_ = (norm(bm25(Fast(view(v, d), "wx"), d.q)) for v in ("rows+textwin", "win128/64"))
    T = table_sets(d)
    known = {k for s in T[0] for k in s}
    lab = norm(label_score(d, T, [longest(T[3](q), known) for q in d.q]) + label_score(d, T, contained(d, T[0], T[3])))
    d.eval("best, labels in both ways", R_ + W_ + lab + pr)
    for w in (24, 40):
        d.eval(f"best, pairs within {w}", B - pr + norm(pairs_near(d, w, 2)))
    for x in (.5, 1.5):
        d.eval(f"best, pairs x{x}", B - pr + x * pr)
    names = norm(from_top(d, B, signals(d)["names"], 3))
    for x in (.5, 1):
        d.eval(f"best + {x} x names from the top 3", B + x * names)
    r = lambda s: np.argsort(-s, 1, kind="stable")
    one = np.array([[i in d.rel[q] for i in d.ids] for q in d.qids])
    diff = (np.take_along_axis(one, r(B)[:, :10], 1).sum(1) - np.take_along_axis(one, r(A)[:, :10], 1).sum(1))
    print("correct in the top 10, best against A: more", (diff > 0).sum(), "fewer", (diff < 0).sum(), "same", (diff == 0).sum())
