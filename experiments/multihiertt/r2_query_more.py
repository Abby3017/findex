"""Follow-up to r2_query: where the HyDE gain comes from, the combined setup, and a listing of misses.
python -m experiments.multihiertt.r2_query_more multiheirtt|convfinqa+tables [misses]
"""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm
from experiments.multihiertt.exp7_labels import YEAR
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_query import cached, per_item, setup
from experiments.multihiertt.text import FUNCTION_WORDS, words
from experiments.multihiertt.views import bm25, view


def year_missing(d):
    """True where the question names a year and the passage names none of them."""
    body = [set(YEAR.findall(t)) for t in d.text]
    out = np.zeros((len(d.q), len(body)), bool)
    for i, q in enumerate(d.q):
        ys = set(YEAR.findall(q))
        if ys:
            out[i] = [not ys & b for b in body]
    return out


def hyde(d, name, rw):
    """Best hypothetical table per question (most have one), scored by the three views."""
    from experiments.multihiertt.exp7_labels import views_sum
    return cached(f"{name.replace('+', '_')}_H",
                  lambda: np.array([x.max(0) for x in per_item([r["hyde"] for r in rw], lambda q: views_sum(d, q))]))


def best(name, d=None):
    """Score matrix (questions x passages, in the order of d.qids and d.ids) of setup Q: A halved without the year + HyDE."""
    d = d or Data(name)
    rw, _, V, L = setup(d, name)
    return np.where(year_missing(d), 0.5, 1) * (V + norm(L)) + hyde(d, name, rw)


def controls(name):
    from experiments.multihiertt.exp7_labels import views_sum
    d = Data(name)
    rw, _, V, L = setup(d, name)
    A, H, miss = V + norm(L), hyde(d, name, rw), year_missing(d)
    print(HEADER)
    e = d.eval
    e("setup A", A)
    e("A + HyDE views", A + H)
    Ay = np.where(miss, 0.5, 1) * A
    e("A, halved without the year", Ay)
    e("setup Q: A halved without the year + HyDE views", Ay + H)
    e("both halved without the year", np.where(miss, 0.5, 1) * (A + H))
    search = lambda qs: norm(views_sum(d, qs))
    pairs = [(set(words(q)), words(" ".join(r["hyde"]))) for q, r in zip(d.q, rw)]
    year = lambda w: bool(YEAR.fullmatch(w))
    join = lambda f: [" ".join(w for w in h if f(w, q)) or "zzz" for q, h in pairs]
    for n, qs in (("HyDE as one bag of words", join(lambda w, q: True)),
                  ("HyDE, only words already in the question", join(lambda w, q: w in q)),
                  ("HyDE, only words not in the question", join(lambda w, q: w not in q)),
                  ("HyDE without years", join(lambda w, q: not year(w))),
                  ("HyDE without years the question lacks", join(lambda w, q: not year(w) or w in q))):
        x = search(qs)
        e(f"A + {n}", A + x)
    plain = [" ".join(dict.fromkeys(w for w in words(q) if w not in FUNCTION_WORDS)) for q in d.q]
    e("A + the question again (weight control)", A + search(plain))
    gen = np.random.default_rng(0).permutation(len(d.q))
    e("A + HyDE of another question (placebo)", A + H[gen])
    for v in ("full", "rows+textwin", "win128/64"):
        e(f"A + HyDE on {v} only", A + norm(bm25(Fast(view(v, d), "wx"), join(lambda w, q: True))))
    from experiments.multihiertt.score import scores
    from experiments.multihiertt.engine import rank
    a, b = (scores(rank(x, d.ids, d.qids), d.rel)[:, 0] for x in (A, A + H))
    print("questions better / same / worse with HyDE:", (b > a).sum(), (b == a).sum(), (b < a).sum())
    for i in np.argsort(a - b)[:8]:
        print(f"  {b[i] - a[i]:+.2f} {d.q[i][:110]}")


def misses(name, limit=15):
    d = Data(name)
    rw, _, V, L = setup(d, name)
    A = V + norm(L)
    pos = {x: j for j, x in enumerate(d.ids)}
    n = 0
    none = [i for i, q in enumerate(d.qids) if not any(d.ids[j] in d.rel[q] for j in np.argsort(-A[i], kind="stable")[:10])]
    print("questions with no correct passage in the top 10:", len(none), "of", len(d.q))
    for i in np.random.default_rng(0).permutation(none)[:limit]:
        w = {x for x in words(d.q[i]) if x not in FUNCTION_WORDS}
        gold = sorted((pos[g] for g in d.rel[d.qids[i]]), key=lambda j: -A[i, j])
        order = np.argsort(-A[i], kind="stable")
        print("\n###", d.q[i], "\nrank of correct:", [int((A[i] > A[i, j]).sum()) + 1 for j in gold])
        for tag, js in (("TOP", order[:2]), ("GOLD", gold[:3])):
            for j in js:
                t = d.text[j]
                got = w & set(words(t))
                lines = sorted(t.split("\n"), key=lambda s: -len(w & set(words(s))))[:3]
                print(f"  {tag} words {len(got)}/{len(w)} missing {sorted(w - got)} |", " || ".join(s[:230] for s in lines))


if __name__ == "__main__":
    (misses if "misses" in sys.argv else controls)(sys.argv[1])
