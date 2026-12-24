"""Round 7: variants of the quoted-label signal, then hops and two-step search on the best mix."""
import re
import sys
from collections import Counter

import numpy as np

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm, rrf
from experiments.multihiertt.exp6_query import label_key, quoted_labels
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.text import FUNCTION_WORDS, blocks, words
from experiments.multihiertt.views import bm25, view

YEAR = re.compile(r"\b(?:19|20)\d\d\b")


def spans(d):
    """The quoted labels of each question (longest match against all labels in the corpus)."""
    known = {k for ls in d.labels for k in map(label_key, ls) if k and not all(w.isdigit() for w in k)}
    out = []
    for q in d.q:
        w, a, got = label_key(q), 0, []
        while a < len(w):
            n = next((n for n in range(min(12, len(w) - a), 0, -1) if w[a:a + n] in known), 0)
            if n:
                got.append(w[a:a + n])
            a += max(n, 1)
        out.append(list(dict.fromkeys(got)))
    return out


def in_text(d, sp):
    """Quoted labels found anywhere in the passage, as an unbroken run of words."""
    docs = [" " + " ".join(label_key(t)) + " " for t in d.text]
    uniq = list(dict.fromkeys(k for s in sp for k in s))
    if not uniq:                             # no tables recognised, so no labels to quote
        return np.zeros((len(sp), len(docs)))
    hit = np.array([[f" {' '.join(k)} " in t for t in docs] for k in uniq])
    idf = np.log(len(docs) / np.maximum(hit.sum(1), 1))
    at = {k: i for i, k in enumerate(uniq)}
    return np.array([(hit[[at[k] for k in s]] * idf[[at[k] for k in s], None]).sum(0) if s else np.zeros(len(docs)) for s in sp])


def by_table(d, sp, years=False):
    """Quoted labels that sit in the same table; with years, a table naming the question's year counts it too."""
    tabs, owner = [], []
    for j, t in enumerate(d.text):
        for kind, rows in blocks(t):
            if kind == "table":
                keys = {label_key(c) for r in rows for c in ([r[0]] if r is not rows[0] else r)}
                tabs.append(keys | {("year", y) for r in rows[:4] for c in r for y in YEAR.findall(c)})
                owner.append(j)
    df = Counter(k for s in tabs for k in s)
    inv = {}
    for i, s in enumerate(sp):
        ks = s + ([("year", y) for y in set(YEAR.findall(d.q[i]))] if years else [])
        for k in ks:
            inv.setdefault(k, []).append(i)
    if not tabs:
        return np.zeros((len(d.q), len(d.text)))
    s = np.zeros((len(d.q), len(tabs)))
    for j, keys in enumerate(tabs):
        for k in keys & inv.keys():
            s[inv[k], j] += np.log(len(tabs) / df[k])
    out = np.zeros((len(d.q), len(d.text)))
    np.maximum.at(out.T, np.array(owner), s.T)
    return out


def views_sum(d, q=None):
    return sum(norm(bm25(Fast(view(v, d), "wx"), q or d.q)) for v in ("full", "rows+textwin", "win128/64"))


def expansion_score(d, start, k=1, n=30):
    """Two-step: words of the top k passages, rarest first, searched over the full text."""
    whole = Fast(view("full", d), "wx")
    sets = [{w for w in words(t) if w not in FUNCTION_WORDS and not w.isdigit() and len(w) > 2} for t in d.text]
    df = Counter(w for s in sets for w in s)
    qs = []
    for row in start:
        c = Counter(w for j in np.argsort(-row, kind="stable")[:k] for w in sets[j])
        qs.append(" ".join(sorted((w for w in c if df[w] >= 5), key=lambda w: (-c[w] * np.log(len(sets) / df[w]), w))[:n]))
    return whole.score(qs)


if __name__ == "__main__":
    d = Data(*sys.argv[1:2])
    d.eval("(baseline)", Fast([[t] for t in d.raw]).score(d.q))
    print(HEADER)
    sp = spans(d)
    V, lab, txt, tab, taby = views_sum(d), quoted_labels(d), in_text(d, sp), by_table(d, sp), by_table(d, sp, True)
    d.eval("views", V)
    for n, x in (("labels in passage", lab), ("labels anywhere in text", txt), ("labels in one table", tab), ("labels + year in one table", taby)):
        d.eval(f"{n} alone", x)
        d.eval(f"views + {n}", V + norm(x))
    A = V + norm(lab)
    for n, x in (("text", txt), ("one table", tab), ("one table with year", taby)):
        d.eval(f"views + labels in passage + {n}", A + norm(x))
    B = A + norm(txt) + norm(taby)
    d.eval("all label signals", B)
    d.eval("views/3 + all label signals/3", V / 3 + (B - V) / 3)
    d.eval("views/3 + labels in passage", V / 3 + norm(lab))
    # hops: mean of the per-fact view scores, multi-hop questions only
    flat = [x for f in d.facts for x in f]
    at = np.cumsum([0] + [len(f) for f in d.facts])
    pf = views_sum(d, flat)
    fact = np.array([pf[a:b].mean(0) for a, b in zip(at, at[1:])]) * d.multi[:, None]
    d.eval("views + labels in passage + facts", A + fact)
    d.eval("all label signals + facts", B + fact)
    for n, base in (("views + labels in passage", A), ("all label signals", B)):
        ex = expansion_score(d, base)
        d.eval(f"{n} + two-step", base + norm(ex))
    print("\nceiling: nDCG@10 if the correct passages in the pool were ranked perfectly")
    for k in (10, 100, 1000):
        o = [[j for j in np.argsort(-r, kind="stable")[:k] if d.ids[j] in d.rel[q]] for r, q in zip(B, d.qids)]
        ideal = lambda n: sum(1 / np.log2(i + 2) for i in range(min(10, n)))
        print(k, round(np.mean([ideal(len(x)) / ideal(len(d.rel[q])) for x, q in zip(o, d.qids)]), 3))
    pos = {i: n for n, i in enumerate(d.ids)}
    share = []
    for i, q in enumerate(d.qids):
        w = {x for x in words(d.q[i]) if x not in FUNCTION_WORDS}
        for g in d.rel[q]:
            r = int((B[i] > B[i, pos[g]]).sum())
            share.append(r)
    share = np.array(share)
    print("rank of every correct passage: share in top 10/100/1000/half:", *(round((share < k).mean(), 2) for k in (10, 100, 1000, len(d.ids) // 2)))
