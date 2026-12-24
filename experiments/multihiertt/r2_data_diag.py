"""What the correct passages are, and which text signals link them to the question or to each other.
Diagnosis only: uses dev labels, never ids or order. python -m experiments.multihiertt.r2_data_diag <dataset>"""
import re
import sys
from collections import Counter

import numpy as np
import scipy.sparse as sp

from experiments.multihiertt.exp7_labels import YEAR, spans
from experiments.multihiertt.r2_data import content, get, table_sets
from experiments.multihiertt.text import FUNCTION_WORDS, words


def tfidf(sets, low=2, high=.05, power=1.):
    """Row-normalised tf-idf over arbitrary items; keeps items in at least `low` and at most `high` of the passages."""
    df = Counter(x for s in sets for x in set(s))
    v = {x: i for i, x in enumerate(x for x, n in df.items() if low <= n <= high * len(sets))}
    r, c, x = [], [], []
    for i, s in enumerate(sets):
        for w, n in Counter(s).items():
            if w in v:
                r.append(i); c.append(v[w]); x.append((1 + np.log(n)) * np.log(len(sets) / df[w]) ** power)
    m = sp.csr_matrix((x, (r, c)), shape=(len(sets), len(v)))
    return sp.diags(1 / np.maximum(np.sqrt(np.array(m.multiply(m).sum(1)).ravel()), 1e-9)) @ m


def names(d):
    """Words written with a capital in at least 90% of their uses inside a line: company, product and place names."""
    up, low = Counter(), Counter()
    for t in d.text:
        for w in re.findall(r"(?<=[a-z,] )([A-Za-z][A-Za-z&]+)", t):
            (up if w[0].isupper() else low)[w.lower()] += 1
    ok = {w for w in up if up[w] >= .9 * (up[w] + low[w])}
    return [[w for w in re.findall(r"[a-z&]{2,}", t.lower()) if w in ok and w not in FUNCTION_WORDS] for t in d.text]


def amounts(d):
    """Amounts with at least four digits, years left out: the same figure is often repeated within one filing."""
    return [[x for x in (m.replace(",", "").rstrip(".") for m in re.findall(r"\d[\d,]*(?:\.\d+)?", t))
             if len(x.replace(".", "")) >= 4 and not re.fullmatch(r"(?:19|20)\d\d", x)] for t in d.text]


def signals(d):
    """name -> function (passage index array -> similarity to every passage)."""
    low = [t.lower() for t in d.text]
    f = {"names": tfidf(names(d)), "amounts": tfidf(amounts(d), high=.002), "all words": tfidf([content(t) for t in d.text], high=.5),
         "word pairs": tfidf([list(zip(w, w[1:])) for w in map(content, d.text)], high=.02),
         "years": tfidf([YEAR.findall(t) for t in d.text], high=1),
         "function words (style)": tfidf([[w for w in words(t) if w in FUNCTION_WORDS] for t in d.text], high=1),
         "layout and marks (style)": tfidf([re.findall(r"[^\w\s]{1,4}|\(\w{1,2}\)|\n\S{1,3}", t) for t in low], high=1),
         "first line": tfidf([content(t.strip().split("\n")[0])[:12] for t in d.text], high=.05)}
    return {k: (lambda j, m=m: (m[j] @ m.T).toarray()) for k, m in f.items()}


def ranks(row, js):
    return np.array([(row > row[j]).sum() + (row == row[j]).sum() / 2 for j in js])   # ties: middle rank


if __name__ == "__main__":
    d, A = get(sys.argv[1])
    n, pos = len(d.ids), {x: i for i, x in enumerate(d.ids)}
    gold = [[pos[g] for g in d.rel[q]] for q in d.qids]
    print("questions", len(gold), "correct passages", sum(map(len, gold)))
    # 1. kinds
    keys, years, owner, _ = table_sets(d)
    sets = [set() for _ in d.text]
    for k, j in zip(keys, owner):
        sets[j] |= k
    L = [set(s) for s in spans(d)]
    rows = []
    for i, g in enumerate(gold):
        w = {x for x in content(d.q[i]) if not x.isdigit()}
        ys = set(YEAR.findall(d.q[i]))
        idf = {x: 1 for x in w}
        r = ranks(A[i], g)
        for j, rk in zip(g, r):
            t = set(content(d.text[j]))
            lab, cov = len(L[i] & sets[j]), len(w & t) / max(1, len(w))
            year = not ys or bool(ys & set(YEAR.findall(d.text[j])))
            kind = ("table holds a quoted label, year fits" if lab and year else "table holds a quoted label, year missing" if lab else
                    "no label, at least 2/3 of the question's words" if cov >= 2 / 3 else
                    "no label, 1/3 to 2/3 of the words" if cov >= 1 / 3 else "under 1/3 of the words")
            rows.append((kind, rk, "|" in d.text[j], cov, i, j))
    print("\n| kind | count | share | has a table | top 10 | top 100 | bottom half |")
    for k, c in Counter(r[0] for r in rows).most_common():
        x = [r for r in rows if r[0] == k]
        rk = np.array([r[1] for r in x])
        print(f"| {k} | {c} | {c / len(rows):.0%} | {np.mean([r[2] for r in x]):.0%} | {(rk < 10).mean():.0%} | {(rk < 100).mean():.0%} | {(rk >= n / 2).mean():.0%} |")
    bott = [r for r in rows if r[1] >= n / 2]
    print("bottom half:", len(bott), "| zero question words:", sum(r[3] == 0 for r in bott))
    # 2. links from the best-ranked correct passage, and from the top result of setup A
    S = signals(d)
    best = [g[int(np.argmin(ranks(A[i], g)))] for i, g in enumerate(gold)]
    print("\nfrom the best-ranked correct passage to the others: rank of each other one")
    print("| signal | median rank | top 10 | top 50 | top 100 | same, only those in the bottom half for the question: median | top 10 | top 100 |")
    ok = np.array([rk >= n / 2 for i, g in enumerate(gold) for j, rk in zip(g, ranks(A[i], g)) if j != best[i]])
    M = {k: f(np.array(best)) for k, f in S.items()}
    M["names + amounts + word pairs"] = M["names"] + M["amounts"] + M["word pairs"]
    M["names + amounts + word pairs + years"] = M["names + amounts + word pairs"] + M["years"]
    hits = {}
    for k, m in M.items():
        m = m.copy()
        m[np.arange(len(best)), best] = -1
        r = np.concatenate([ranks(m[i], [j for j in g if j != best[i]]) for i, g in enumerate(gold) if len(g) > 1])
        hits[k] = r
        f = lambda r: f"{np.median(r):.0f} | {(r < 10).mean():.0%} | {(r < 50).mean():.0%} | {(r < 100).mean():.0%}"
        b = r[ok]
        print(f"| {k} | {f(r)} | {np.median(b):.0f} | {(b < 10).mean():.0%} | {(b < 100).mean():.0%} |")
    print("others:", len(ok), "in the bottom half:", ok.sum())
    any100 = np.min([hits[k] for k in S], 0) < 100
    rnd = 1 - (1 - 100 / n) ** len(S)
    print(f"linked to the best one by ANY signal in its top 100: all {any100.mean():.0%}, bottom half {any100[ok].mean():.0%} (chance about {rnd:.0%})")
    for need in (1, 2, 3):
        c = np.sum([hits[k] < 100 for k in S], 0) >= need
        print(f"at least {need} signals: all {c.mean():.0%}, bottom half {c[ok].mean():.0%}")
