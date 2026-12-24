"""Sibling step: passages from the same filing as the top results, found from their text. Every model is out of fold.
    from experiments.multihiertt.r2_data_sib import sibling_scores
    S = sibling_scores("multiheirtt")     # questions x passages, order of d.qids x d.ids (probabilities)
python -m experiments.multihiertt.r2_data_sib multiheirtt [ablate]"""
import re
import sys
from collections import Counter

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from experiments.multihiertt.common import HEADER
from experiments.multihiertt.engine import norm
from experiments.multihiertt.exp7_labels import YEAR
from experiments.multihiertt.r2_data import CACHE, content, get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.r2_data_diag import amounts, names, tfidf

K, NEAR = 5, 200


def groups_of(y):
    """Questions that share a correct passage always go into the same fold."""
    g = np.arange(len(y))
    M = (y @ y.T.astype(int)) > 0
    for _ in range(20):
        g = np.array([g[M[i]].min() for i in range(len(y))])
    return g


def folds(y, seed, n=5):
    g = groups_of(y)
    f, size = {}, np.zeros(n)
    c = Counter(g)
    for x in np.random.default_rng(seed).permutation(sorted(c)):
        k = int(np.argmin(size))
        f[x], size[k] = k, size[k] + c[x]
    return np.array([f[x] for x in g])


class Pairs:
    """Features of (anchor passage, other passage), for the 200 nearest passages on each of three views."""

    def __init__(self, d, anchors):
        C = [content(t) for t in d.text]
        nm = names(d)
        w = tfidf(C, high=.5)
        lsa = TruncatedSVD(100, random_state=0).fit_transform(w)
        lsa /= np.maximum(np.linalg.norm(lsa, axis=1, keepdims=True), 1e-9)
        m = {"names": tfidf(nm), "rare names": tfidf(nm, high=.01, power=2), "words": w, "rare words": tfidf(C, high=.02, power=2),
             "word pairs": tfidf([list(zip(x, x[1:])) for x in C], high=.02), "amounts": tfidf(amounts(d), high=.002),
             "years": tfidf([YEAR.findall(t) for t in d.text], high=1),
             "marks": tfidf([re.findall(r"[^\w\s]{1,4}|\(\w{1,2}\)|\n\S{1,3}", t.lower()) for t in d.text], high=1),
             "first line": tfidf([content(t.strip().split("\n")[0])[:12] for t in d.text])}
        ys = [[int(y) for y in YEAR.findall(t)] for t in d.text]
        last = np.array([max((y for y in y_ if y <= 2020), default=0) for y_ in ys])
        mode = np.array([Counter(y_).most_common(1)[0][0] if y_ else 0 for y_ in ys])
        tab = np.array(["|" in t for t in d.text], float)
        ln = np.log([1 + len(t.split()) for t in d.text])
        self.names = [*m, "topics", "last year apart", "main year apart", "no year", "other has table", "other's length"]
        self.at, self.other, self.F = {}, [], []
        for s in range(0, len(anchors), 200):
            a = anchors[s:s + 200]
            sims = {k: (x[a] @ x.T).toarray() for k, x in m.items()}
            sims["topics"] = lsa[a] @ lsa.T
            for r, j in enumerate(a):
                near = np.unique(np.concatenate([np.argpartition(-sims[k][r], NEAR)[:NEAR] for k in ("names", "words", "word pairs")]))
                near = near[near != j]
                gap = lambda y: np.where((y[near] > 0) & (y[j] > 0), np.minimum(abs(y[near] - y[j]), 5), 2.5)
                self.at[j] = len(self.F)
                self.other.append(near)
                self.F.append(np.column_stack([*(sims[k][r][near] for k in (*m, "topics")), gap(last), gap(mode),
                                               (last[near] == 0) | (last[j] == 0), tab[near], ln[near]]).astype(np.float32))


def run(d, B, ablate=False):
    y = np.array([[i in d.rel[q] for i in d.ids] for q in d.qids])
    n, X = len(d.ids), np.stack([norm(B), np.sqrt(norm(B)), norm(B) ** 3, np.argsort(np.argsort(-B, 1), 1) == 0], -1).astype(float)
    X[..., 3] = 0
    top = np.argsort(-B, 1, kind="stable")[:, :1000]
    X[np.arange(len(y)), top[:, 0], 3] = 1
    P2 = Pairs(d, np.unique(np.concatenate([np.where(y.any(0))[0], top[:, :K].ravel()])))
    print("questions in shared-passage groups:", (np.unique(groups_of(y), return_counts=True)[1]).max(), "is the largest group")

    def train_pairs(tr):
        a = [(i, j) for i in tr for j in np.where(y[i])[0]]
        return (np.concatenate([P2.F[P2.at[j]] for i, j in a]), np.concatenate([y[i, P2.other[P2.at[j]]] for i, j in a]))

    def score(make, seed, cols=None, k=3, x=1., shuffle=False, rounds=1):
        cols = list(range(len(P2.names))) if cols is None else cols
        fold, S = folds(y, seed), np.zeros(B.shape)
        for f in range(5):
            tr, te = np.where(fold != f)[0], np.where(fold == f)[0]
            q = LogisticRegression(C=1, max_iter=1000).fit(X[tr[:, None], top[tr]].reshape(-1, 4), y[tr[:, None], top[tr]].ravel())
            Fx, Fy = train_pairs(tr)
            s = make().fit(Fx[:, cols], Fy)
            for i in te:
                p = np.zeros(n)
                p[top[i]] = q.predict_proba(X[i, top[i]])[:, 1]
                miss = 1 - p
                for t in top[i, :k]:
                    a = P2.at[t if not shuffle else np.random.default_rng(int(i)).choice(list(P2.at))]
                    miss[P2.other[a]] *= 1 - x * p[t] * s.predict_proba(P2.F[a][:, cols])[:, 1]
                S[i] = 1 - miss + 1e-9 * B[i]
        return S

    logit = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000))
    trees = lambda: HistGradientBoostingClassifier(max_iter=60, max_leaf_nodes=8, learning_rate=.05, min_samples_leaf=60, early_stopping=False, random_state=0)

    class Both:
        def fit(self, a, b):
            self.m = [logit().fit(a, b), trees().fit(a, b)]
            return self

        def predict_proba(self, a):
            return sum(m.predict_proba(a) for m in self.m) / 2
    if not ablate:
        return score, logit, trees, Both
    tot = {}
    for seed in range(3):
        for nme, mk in (("logistic", logit), ("trees", trees), ("both", Both)):
            for k in ((1, 3, 5) if seed == 0 else (3,)):
                S = score(mk, seed, k=k)
                d.eval(f"siblings of top {k}, {nme}, split {seed}", S)
                if k == 3:
                    tot[nme] = tot.get(nme, 0) + S / 3
    for nme, S in tot.items():
        d.eval(f"siblings of top 3, {nme}, mean of 3 splits", S)
    d.eval("control: anchors drawn at random", score(logit, 0, shuffle=True))
    for c in P2.names:
        d.eval(f"logistic, split 0, without {c}", score(logit, 0, [i for i, x in enumerate(P2.names) if x != c]))
    Fx, Fy = train_pairs(np.arange(len(y)))
    print("pair weights, all of dev:", dict(zip(P2.names, logit().fit(Fx, Fy)[-1].coef_[0].round(2).tolist())), "| siblings among candidates:", Fy.mean().round(4))


def sibling_scores(name="multiheirtt", seeds=3, base=None):
    """Mean of three out-of-fold runs of the sibling step (logistic + trees) on best_scores (or on `base`)."""
    d, _ = get(name)
    score, _, _, both = run(d, best_scores(d) if base is None else base)
    return sum(score(both, s) for s in range(seeds)) / seeds


def transfer(d, B, source="multiheirtt"):
    """The step with both models trained on all of the source's dev half, applied to d. No labels of d are used."""
    def x4(B):
        top = np.argsort(-B, 1, kind="stable")[:, :1000]
        X = np.stack([norm(B), np.sqrt(norm(B)), norm(B) ** 3, np.zeros(B.shape)], -1)
        X[np.arange(len(B)), top[:, 0], 3] = 1
        return X, top
    s, _ = get(source)
    y = np.array([[i in s.rel[q] for i in s.ids] for q in s.qids])
    X, top = x4(best_scores(s))
    q = LogisticRegression(C=1, max_iter=1000).fit(np.take_along_axis(X, top[..., None], 1).reshape(-1, 4), np.take_along_axis(y, top, 1).ravel())
    P = Pairs(s, np.where(y.any(0))[0])
    a = [(i, j) for i in range(len(y)) for j in np.where(y[i])[0]]
    m = make_pipeline(StandardScaler(), LogisticRegression(C=.1, max_iter=1000)).fit(
        np.concatenate([P.F[P.at[j]] for i, j in a]), np.concatenate([y[i, P.other[P.at[j]]] for i, j in a]))
    X, top = x4(B)
    P, S = Pairs(d, np.unique(top[:, :3])), np.zeros(B.shape)
    for i in range(len(B)):
        p = np.zeros(B.shape[1])
        p[top[i]] = q.predict_proba(X[i, top[i]])[:, 1]
        miss = 1 - p
        for t in top[i, :3]:
            miss[P.other[P.at[t]]] *= 1 - p[t] * m.predict_proba(P.F[P.at[t]])[:, 1]
        S[i] = 1 - miss + 1e-9 * B[i]
    return S


if __name__ == "__main__":
    d, A = get(sys.argv[1])
    d.eval("setup A", A)
    print(HEADER)
    B = best_scores(d)
    d.eval("best without labels (r2_data_best)", B)
    if "ablate" in sys.argv:
        run(d, B, True)
    elif sys.argv[1] == "multiheirtt":
        S = sibling_scores()
        np.savez_compressed(f"{CACHE}/sibling_scores.npz", S=S.astype(np.float32))
        d.eval("best + sibling step (sibling_scores), out of fold", S)
        d.eval("setup A + sibling step, out of fold", sibling_scores(base=A))
    else:
        d.eval("sibling step trained on MultiHiertt dev only", transfer(d, B))
