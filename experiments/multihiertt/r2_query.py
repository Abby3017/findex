"""Round 2, question side: a frozen structured parse and hypothetical table rows (r2_query_rewrites.json) on top of setup A.
python -m experiments.multihiertt.r2_query multiheirtt|convfinqa+tables
Set R2_CACHE to a scratch folder to keep the slow score matrices between runs.
"""
import json
import os
import pathlib
import re
import sys
from collections import Counter

import numpy as np

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm
from experiments.multihiertt.exp6_query import label_key
from experiments.multihiertt.exp7_labels import YEAR, by_table, spans, views_sum
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.text import FUNCTION_WORDS, blocks, words
from experiments.multihiertt.views import bm25, view

FILE = pathlib.Path(__file__).with_name("r2_query_rewrites.json")


def rewrites(d, name):
    r = json.load(open(FILE))[name.split("+")[0]]
    return [r[q] for q in d.q]


def cached(key, f):
    root = os.environ.get("R2_CACHE")
    if not root:
        return f()
    p = pathlib.Path(root) / f"{key}.npy"
    if not p.exists():
        np.save(p, f())
    return np.load(p)


class Tables:
    """Every table as a set of labels plus the years in its first four rows (same reading as by_table)."""

    def __init__(self, d):
        self.keys, self.owner, self.n = [], [], len(d.text)
        for j, t in enumerate(d.text):
            for kind, rows in blocks(t):
                if kind == "table":
                    k = {label_key(c) for r in rows for c in ([r[0]] if r is not rows[0] else r)} - {()}
                    self.keys.append(k | {("year", y) for r in rows[:4] for c in r for y in YEAR.findall(c)})
                    self.owner.append(j)
        self.owner = np.array(self.owner)
        self.df = Counter(k for s in self.keys for k in s)
        self.rows = {}
        for j, s in enumerate(self.keys):
            for k in s:
                self.rows.setdefault(k, []).append(j)

    def cut(self, item):
        """The item itself when it is a label, else its longest-match runs."""
        w, a, out = label_key(item), 0, []
        while a < len(w):
            n = next((n for n in range(min(12, len(w) - a), 0, -1)
                      if w[a:a + n] in self.df and not all(x.isdigit() for x in w[a:a + n])), 0)
            if n:
                out.append(w[a:a + n])
            a += max(n, 1)
        return out

    def score(self, wants, power=1.0, cover=0.0):
        """wants: per question {label: weight}. cover > 0 multiplies by (share of the wanted weight present) ** cover."""
        out = np.zeros((len(wants), self.n))
        for i, want in enumerate(wants):
            s, total = np.zeros(len(self.keys)), 0
            for k, w in want.items():
                if k in self.rows:
                    x = w * np.log(len(self.keys) / self.df[k]) ** power
                    s[self.rows[k]] += x
                    total += x
            if cover and total:
                s = s * (s / total) ** cover
            np.maximum.at(out[i], self.owner, s)
        return out


def wants(T, d, rw, target=1.0, cond=1.0, section=1.0, year=1.0, years="question"):
    out = []
    for q, r in zip(d.q, rw):
        w = {}
        for part, x in (("targets", target), ("conditions", cond), ("sections", section)):
            for item in r[part]:
                for k in T.cut(item):
                    w[k] = max(w.get(k, 0), x)
        ys = set(YEAR.findall(q))
        if years == "parse":
            ys = {y for s in r["years"] for y in YEAR.findall(s)}
        if years == "before" and r["type"] == "project":     # a projected year is not in the table, the one before it is
            ys = {str(int(y) - 1) for y in ys} | (ys if len(ys) > 1 else set())
        for y in ys:
            w[("year", y)] = year
        out.append({k: x for k, x in w.items() if x})
    return out


def shortlist(base, extra, k):
    """Add `extra` only to the top k passages of `base`; everything else keeps its order below them."""
    out = base.copy()
    for i, row in enumerate(base):
        top = np.argsort(-row, kind="stable")[:k]
        out[i, top] = row[top] + extra[i, top] + 100
    return out


def per_item(items, search):
    flat = [x for it in items for x in it]
    at = np.cumsum([0] + [len(x) for x in items])
    s = norm(search(flat))
    return [s[a:b] for a, b in zip(at, at[1:])]


def setup(d, name):
    """Shared score matrices for the variants below."""
    rw, tag = rewrites(d, name), name.replace("+", "_")
    T = Tables(d)
    V = cached(f"{tag}_V", lambda: views_sum(d))
    L = cached(f"{tag}_L", lambda: by_table(d, spans(d), True))
    return rw, T, V, L


def run(name):
    d = Data(name)
    rw, T, V, L = setup(d, name)
    tag = name.replace("+", "_")
    A = V + norm(L)
    print(HEADER)
    d.eval("setup A", A)
    e = d.eval

    # 1. the parse as spans
    p = lambda **k: norm(T.score(wants(T, d, rw, **k)))
    P = p()
    e("parse labels alone (sum)", P)
    e("setup A labels alone", L)
    e("views + parse labels (replaces longest match)", V + P)
    e("A + parse labels", A + P)
    e("A labels and parse labels, half each", V + (norm(L) + P) / 2)
    q = "\n".join
    full = [q(r["targets"] + r["conditions"] + r["sections"] + r["years"]) for r in rw]
    PV = cached(f"{tag}_PV", lambda: views_sum(d, full))
    e("views of parse text instead of the question + labels", PV + norm(L))
    e("A + views of parse text", A + PV)

    # 2. weights, same table, soft-AND
    for k in (dict(target=2), dict(cond=2), dict(section=0), dict(section=0.5), dict(year=0), dict(year=0.5), dict(year=2)):
        e(f"views + parse labels, {k}", V + p(**k))
    for c in (0.5, 1, 2):
        e(f"views + parse labels, soft-AND power {c}", V + norm(T.score(wants(T, d, rw), cover=c)))
    e("views + parse labels, no rarity weight", V + norm(T.score(wants(T, d, rw), power=0)))
    for w in (0.5, 1.5, 2, 3):
        e(f"A with label weight {w}", V + w * norm(L))

    # 3. HyDE as another search
    H = cached(f"{tag}_H", lambda: np.array([x.max(0) for x in per_item([r["hyde"] for r in rw], lambda qs: views_sum(d, qs))]))
    head = [[label_key(x) for h in r["hyde"] for x in re.split(r"[:;,]", h)] for r in rw]
    HT = norm(T.score([{k: 1.0 for k in ks if k in T.df} for ks in head]))
    e("HyDE alone (views)", H)
    e("HyDE alone (labels in one table)", HT)
    for w in (0.5, 1, 2):
        e(f"A + {w} x HyDE views", A + w * H)
        e(f"A + {w} x HyDE labels", A + w * HT)
    e("A + 1 x HyDE views + 1 x HyDE labels", A + H + HT)
    e("A + parse labels + HyDE views + HyDE labels", A + P + H + HT)

    # 4. decomposition: whole collection against shortlist only
    items = [(r["targets"] + r["conditions"]) or [x] for r, x in zip(rw, d.q)]
    z = cached(f"{tag}_I", lambda: np.concatenate(per_item(items, lambda qs: views_sum(d, qs))))
    at = np.cumsum([0] + [len(x) for x in items])
    I = [z[a:b] for a, b in zip(at, at[1:])]
    for n, f in (("mean", lambda x: x.mean(0)), ("best", lambda x: x.max(0)), ("worst", lambda x: x.min(0)),
                 ("geometric mean", lambda x: np.exp(np.log(x + 0.05).mean(0)))):
        X = np.array([f(x) for x in I])
        e(f"A + items {n}, whole collection", A + X)
        for k in (100, 200):
            e(f"A + items {n}, top {k} only", shortlist(A, X, k))
    M = np.array([x.mean(0) for x in I])
    e("items mean replaces A inside the top 100", shortlist(A, M - A, 100))
    e("A + HyDE (views + labels), top 100 only", shortlist(A, H + HT, 100))

    # 5. years and units
    for y in ("parse", "before"):
        e(f"views + parse labels, years={y}", V + p(years=y))
    body = [set(YEAR.findall(t)) for t in d.text]
    Y = np.array([[np.mean([y in b for y in ys]) if ys else 0 for b in body] for ys in (set(YEAR.findall(x)) for x in d.q)])
    e("A + 0.5 x year anywhere in passage", A + 0.5 * Y)
    e("A, halved when no question year is in the passage", A * np.where(np.array([bool(YEAR.search(x)) for x in d.q])[:, None] & (Y == 0), 0.5, 1))
    low = [t.lower() for t in d.text]
    U = np.array([[bool(r["unit"]) and r["unit"] in ("thousand", "million", "billion") and r["unit"] in t for t in low] for r in rw], float)
    e("A + 0.3 x unit named in passage", A + 0.3 * U)

    # 6. routing: the mix depends on the parsed type; text questions lean on views, the rest on tables
    tabular = np.array([r["type"] not in ("text", "fact", "growth", "change") for r in rw])[:, None]
    print("table-style questions:", int(tabular.sum()), dict(Counter(r["type"] for r in rw)))
    for a, b in ((2, 0.5), (2, 1), (1, 0.5), (1, 0)):
        e(f"route: label weight {a} for table questions, {b} for others", V + np.where(tabular, a, b) * norm(L))
    e("route: HyDE only for text questions", A + np.where(tabular, 0, 1) * (H + HT))
    e("route: HyDE only for table questions", A + np.where(tabular, 1, 0) * (H + HT))
    return d, A


if __name__ == "__main__":
    run(sys.argv[1])
