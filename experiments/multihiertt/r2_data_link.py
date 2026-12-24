"""Links from the top results to other passages, a learned mix (scored out of fold), and a chance-controlled diagnosis.
python -m experiments.multihiertt.r2_data_link <dataset> <link|learn|diag>"""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER
from experiments.multihiertt.engine import norm
from experiments.multihiertt.exp6_query import quoted_labels
from experiments.multihiertt.exp7_labels import YEAR, by_table, in_text, spans
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_data import Fielded, fields, get, label_score, longest, table_sets
from experiments.multihiertt.r2_data_diag import ranks, signals
from experiments.multihiertt.r2_data_more import cell_scores, pairs_near
from experiments.multihiertt.views import bm25, view


def from_top(d, A, f, k=1):
    """Similarity of every passage to the top k results, weighted by their share of the best score, themselves left at 0."""
    top = np.argsort(-A, 1, kind="stable")[:, :k]
    out = np.zeros_like(A)
    for c in range(k):
        s = f(top[:, c])
        s[np.arange(len(s)), top[:, c]] = 0
        w = A[np.arange(len(A)), top[:, c]] / np.maximum(A.max(1), 1e-9)
        out = np.maximum(out, w[:, None] * s)
    return out


def link(d, A):
    S = signals(d)
    S["names + pairs"] = lambda j: S["names"](j) + S["word pairs"](j)
    for k in (1, 3):
        for n in ("names", "all words", "word pairs", "amounts", "names + pairs", "layout and marks (style)"):
            x = norm(from_top(d, A, S[n], k))
            for w in (.2, .5, 1):
                d.eval(f"A + {w} x {n}, from top {k}", A + w * x)
    # Only when the top result stands out.
    t = -np.sort(-A, 1)[:, :2]
    sure = np.clip((t[:, :1] - t[:, 1:]) / t[:, :1] * 5, 0, 1)
    x = norm(from_top(d, A, S["names + pairs"], 1))
    for w in (.5, 1, 2):
        d.eval(f"A + {w} x (names + pairs, from top 1) x how far the top result leads", A + w * sure * x)


def features(d, A):
    T = table_sets(d)
    known = {k for s in T[0] for k in s}
    L, sp_ = [longest(T[3](q), known) for q in d.q], spans(d)
    F = Fielded(d, fields(d))
    zero = dict(label=0, header=0, caption=0, body=0, number=0)
    X = {v: bm25(Fast(view(v, d), "wx"), d.q) for v in ("full", "rows+textwin", "win128/64")}
    X |= {"table+year": by_table(d, sp_, True), "labels in passage": quoted_labels(d), "labels in text": in_text(d, sp_),
          "clean labels": label_score(d, T, L), "coverage": label_score(d, T, L, cover=1), "near": pairs_near(d, 8),
          "cell": cell_scores(d, sp_)[0]}
    X |= {f"field {k}": F.score({**zero, k: 1}) for k in ("label", "header", "caption", "body")}
    X |= {f"link {k}": from_top(d, A, f, 1) for k, f in signals(d).items()}
    X = {k: norm(v) for k, v in X.items()}
    X["A"] = norm(A)
    lead = -np.sort(-X["A"], 1)[:, 1:2]
    has = np.array([[float(bool(set(YEAR.findall(q)) & y)) for y in [set(YEAR.findall(t)) for t in d.text]] for q in d.q])
    ln = np.log([1 + len(t.split()) for t in d.text])
    X |= {"length": np.tile((ln - ln.mean()) / ln.std(), (len(d.q), 1)), "table": np.tile([float("|" in t) for t in d.text], (len(d.q), 1)),
          "year in text": has, "second best": np.tile(lead, (1, len(d.text)))}
    return X


def learn(d, A):
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    X = features(d, A)
    names = list(X)
    X = np.stack([X[k] for k in names], -1).astype(np.float32)
    y = np.array([[i in d.rel[q] for i in d.ids] for q in d.qids])
    seen = np.argsort(-A, 1, kind="stable")[:, :1000]
    sub = {"no links": [i for i, k in enumerate(names) if not k.startswith("link")], "all": list(range(len(names)))}
    for sn, cols in sub.items():
        for mn, make in (("logistic", lambda s: LogisticRegression(C=.1, max_iter=500)),
                         ("boosted trees", lambda s: HistGradientBoostingClassifier(max_iter=80, max_leaf_nodes=6, learning_rate=.05, min_samples_leaf=40, random_state=s))):
            tot, each = 0, []
            for seed in range(3):
                fold = np.random.default_rng(seed).permutation(len(A)) % 5
                S = np.full(A.shape, -99.)
                for f in range(5):
                    tr = np.where(fold != f)[0]
                    a = np.concatenate([np.full(1000, i) for i in tr])
                    b = seen[tr].ravel()
                    m = make(seed).fit(X[a, b][:, cols], y[a, b])
                    for i in np.where(fold == f)[0]:
                        S[i, seen[i]] = np.log(m.predict_proba(X[i, seen[i]][:, cols])[:, 1])
                tot = tot + S / 3
                d.eval(f"{mn}, {sn}, seed {seed}, out of fold", S)
            d.eval(f"{mn}, {sn}, mean of 3 splits, out of fold", tot)
            z = np.exp(np.maximum(tot, -20))
            d.eval(f"A + {mn}, {sn}, out of fold", norm(A) + norm(z))


def diag(d, A):
    pos, n = {x: i for i, x in enumerate(d.ids)}, len(d.ids)
    gold = [[pos[g] for g in d.rel[q]] for q in d.qids]
    S = signals(d)
    use = ("names", "amounts", "all words", "word pairs", "first line")
    size = np.array([len(t.split()) for t in d.text])
    tab = np.array(["|" in t for t in d.text])
    rng = np.random.default_rng(0)
    res = []
    for i, g in enumerate(gold):
        r = ranks(A[i], g)
        fake = [rng.choice(np.where((tab == tab[j]) & (abs(np.log(size / size[j])) < .3) & ~np.isin(np.arange(n), g))[0]) for j in g]
        for f in use:
            m = S[f](np.array(g))
            m[np.arange(len(g)), g] = -1
            for side, js in (("correct", g), ("random", fake)):
                for c, j in enumerate(js):
                    # best rank of j seen from any OTHER correct passage of the question
                    o = [ranks(m[a], [j])[0] for a in range(len(g)) if a != c]
                    res.append((side, f, i, c, min(o, default=n), r[c]))
    for lim in (20, 100):
        print(f"\nShare linked to at least one OTHER correct passage (in its nearest {lim}); random = other passages of the same length and kind")
        print("| signal | all correct | random | bottom half for the question | random |")
        for f in use + ("any of these",):
            out = []
            for low in (0, n / 2):
                for side in ("correct", "random"):
                    best = {}
                    for s, k, i, c, o, r in res:
                        if s == side and f in (k, "any of these") and r >= low:
                            best[i, c] = min(best.get((i, c), n), o)
                    out.append(np.mean([v < lim for v in best.values()]))
            print(f"| {f} | " + " | ".join(f"{x:.0%}" for x in out) + " |")
    # Upper limits
    ideal = lambda k: sum(1 / np.log2(x + 2) for x in range(min(10, k)))
    b = {}
    for s, k, i, c, o, r in res:
        if s == "correct":
            b[i, c] = (min(b.get((i, c), (n,))[0], o), r)
    for t, ok in (("in setup A's top 100", lambda o, r: r < 100), ("in the top 100, or in the nearest 20 of another correct one", lambda o, r: r < 100 or o < 20),
                  ("in the top half for the question", lambda o, r: r < n / 2)):
        print(f"perfect order, only passages {t}:", round(np.mean([ideal(sum(ok(*b[i, c]) for c in range(len(g)))) / ideal(len(g)) for i, g in enumerate(gold)]), 3))
    got = np.argsort(-A, 1, kind="stable")[:, :10]
    h = np.array([[j in g for j in t] for t, g in zip(got, gold)])
    print("correct share at ranks 1..10 of A:", h.mean(0).round(2), "| questions with 0/1/2/3+ correct in the top 10:", np.bincount(np.minimum(h.sum(1), 3), minlength=4))


if __name__ == "__main__":
    d, A = get(sys.argv[1])
    for g in sys.argv[2:]:
        if g != "diag":
            d.eval("setup A", A)
            print(HEADER)
        {"link": link, "learn": learn, "diag": diag}[g](d, A)
