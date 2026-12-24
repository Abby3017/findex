"""Round 2, data side: fields, cleaner labels, proximity, expansions, synonyms, diversity, priors.
Dev only. Ids and passage order are never read; every row is reported against setup A.
  python -m experiments.multihiertt.r2_data <dataset> <group> [...]"""
import os
import pickle
import re
import sys
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm
from experiments.multihiertt.exp6_query import label_key
from experiments.multihiertt.exp7_labels import YEAR, by_table, spans, views_sum
from experiments.multihiertt.text import FUNCTION_WORDS, blocks, header_rows, words

CACHE = os.environ.get("R2_DATA_CACHE", "/tmp/claude-0/-home-user-findex/c87f6314-7b86-5d50-910c-8169d20fc7e1/scratchpad/data")


def get(name):
    """(Data, setup A score matrix), cached outside the repository."""
    p = f"{CACHE}/{name}.pkl"
    if not os.path.exists(p):
        d = Data(name)
        A = views_sum(d) + norm(by_table(d, spans(d), True))
        pickle.dump((d, A), open(p, "wb"))
    return pickle.load(open(p, "rb"))


def content(s):
    return [w for w in words(s) if w not in FUNCTION_WORDS]


# ---- cleaning and table structure -------------------------------------------------------------------------------
def clean_label(c):
    """Footnote markers: "Occupancy-2", "Occupancy (2)", "Occupancy(a)", "Total(1)(2)"."""
    c = re.sub(r"(?:\s*\((?:\d{1,2}|[a-z])\))+\s*(?=:|$)", "", c)
    return re.sub(r"(?<=[A-Za-z).])-\d{1,2}(?=\s*:?$)", "", c).strip(" :")


def tables(t, fix=True):
    """Per table: caption, column headers (all header levels joined, spans carried right), rows (section path, label, cells)."""
    out, before = [], ""
    f = clean_label if fix else (lambda c: c)
    for kind, rows in blocks(t):
        if kind == "text":
            before = " ".join(rows[-1].split()[-40:])
            continue
        h, width = header_rows(rows), max(map(len, rows))
        cols = [[] for _ in range(width)]
        for r in rows[:h]:
            last = ""
            for j in range(width):
                c = f(r[j]) if j < len(r) else ""
                last = c or (last if j and fix else "")       # a spanning header applies to the columns after it
                if last and last not in cols[j]:
                    cols[j].append(last)
        section, body = "", []
        for r in rows[h:]:
            if not any(r[1:]):
                section = f(r[0])
                continue
            body.append((section, f(r[0]), r[1:]))
        out.append((before, [" ".join(c) for c in cols], body))
        before = ""
    return out


def glued(d):
    """Split a word glued from two words, when both halves are common in the corpus and the whole is rare."""
    df = Counter(w for t in d.text for w in set(re.findall(r"[a-z]{3,}", t.lower())))
    out = {}
    for w, n in df.items():
        if len(w) >= 9 and n <= 3:
            cut = max(range(4, len(w) - 3), key=lambda i: min(df[w[:i]], df[w[i:]]))
            if min(df[w[:cut]], df[w[cut:]]) >= 200:
                out[w] = f"{w[:cut]} {w[cut:]}"
    return out


def plural_map(d):
    """word -> joint form, only where the singular and the plural both occur in the corpus."""
    v = {w for t in d.text for w in words(t)}
    m = {}
    for w in v:
        for a, b in (("ies", "y"), ("es", ""), ("s", "")):
            if len(w) > 4 and w.endswith(a) and not w.endswith("ss") and w[:-len(a)] + b in v:
                m[w] = w[:-len(a)] + b
                break
    return m


# ---- fields -----------------------------------------------------------------------------------------------------
def fields(d, fix=True):
    out = []
    for t in d.text:
        f = {k: [] for k in ("label", "header", "caption", "body", "number")}
        f["body"] = [" ".join(b) for k, b in blocks(t) if k == "text"]
        for cap, cols, rows in tables(t, fix):
            f["caption"].append(cap)
            f["header"] += [c for c in cols if c]
            for s, l, cells in rows:
                f["label"].append(f"{s} {l}")
                f["number"].append(" ".join(cells))
            f["label"] += [s for s in dict.fromkeys(s for s, _, _ in rows) if s]
        out.append({k: "\n".join(v) for k, v in f.items()})
    return out


class Fielded:
    """BM25F over question words and word pairs."""

    def __init__(self, d, docs, sub=None, queries=None):
        tok = lambda s: [sub.get(w, w) for w in content(s)] if sub else content(s)
        grams = lambda w: w + list(zip(w, w[1:]))
        self.qs = [Counter(grams(tok(q))) for q in (queries or d.q)]
        at = {g: i for i, g in enumerate(dict.fromkeys(g for q in self.qs for g in q))}
        self.n, self.names = len(docs), list(docs[0])
        self.tf, self.len = {}, {}
        df = [set() for _ in at]
        for k in self.names:
            r, c, v, ln = [], [], [], np.zeros(self.n)
            for j, doc in enumerate(docs):
                w = [x for line in doc[k].split("\n") for x in tok(line) + [""]]
                ln[j] = len(w)
                for g, m in Counter(at[g] for g in grams(w) if g in at).items():
                    r.append(j); c.append(g); v.append(m); df[g].add(j)
            self.tf[k] = sp.csr_matrix((np.array(v, float), (r, c)), shape=(self.n, len(at)))
            self.len[k] = ln
        n = np.array([len(x) for x in df])
        self.idf = np.log(1 + (self.n - n + .5) / (n + .5))
        self.Q = sp.csr_matrix(([v for q in self.qs for v in q.values()],
                                ([i for i, q in enumerate(self.qs) for _ in q], [at[g] for q in self.qs for g in q])),
                               shape=(len(self.qs), len(at)))

    def score(self, w, b=.75, k1=1.5, delta=0):
        tot = 0
        for k in self.names:
            bk = b[k] if isinstance(b, dict) else b
            z = w[k] / (1 - bk + bk * self.len[k] / self.len[k].mean())
            tot = tot + sp.diags(z) @ self.tf[k]
        tot = tot.tocsr()
        tot.eliminate_zeros()
        tot.data = tot.data * (k1 + 1) / (tot.data + k1) + delta
        return (self.Q @ (tot @ sp.diags(self.idf)).T).toarray()


# ---- labels -----------------------------------------------------------------------------------------------------
def table_sets(d, fix=True, sub=None):
    """Per table: label keys (row labels, column headers, sections), years in headers; and the passage it is in."""
    key = lambda c: tuple(sub.get(w, w) for w in label_key(c)) if sub else label_key(c)
    keys, years, owner = [], [], []
    for j, t in enumerate(d.text):
        for _, cols, rows in tables(t, fix):
            ks = {key(c) for c in cols} | {key(l) for _, l, _ in rows} | {key(s) for s, _, _ in rows}
            keys.append({k for k in ks if k and not all(w.isdigit() for w in k)})
            years.append({y for c in cols for y in YEAR.findall(c)} | {y for _, l, _ in rows for y in YEAR.findall(l)})
            owner.append(j)
    return keys, years, np.array(owner), key


def longest(w, known):
    a, got = 0, []
    while a < len(w):
        n = next((n for n in range(min(12, len(w) - a), 0, -1) if w[a:a + n] in known), 0)
        if n:
            got.append(w[a:a + n])
        a += max(n, 1)
    return list(dict.fromkeys(got))


def contained(d, keys, key):
    """Labels whose words all occur in the question, in any order; drops a label inside a longer matched one."""
    df = Counter(k for s in keys for k in s)
    first = defaultdict(list)
    wf = Counter(w for k in df for w in set(k))
    for k in df:
        first[min(k, key=lambda w: (wf[w], w))].append(k)
    out = []
    for q in d.q:
        w = set(key(q))
        got = [k for x in w for k in first[x] if set(k) <= w]
        out.append([k for k in got if not any(set(k) < set(o) for o in got)])
    return out


def label_score(d, T, sp_, years=True, same=None, cover=0., top=1):
    """Sum of log(tables / tables with the label) for the labels a table has, plus the question's years."""
    keys, yrs, owner, key = T
    sets = [k | {("year", y) for y in ys} for k, ys in zip(keys, yrs)] if years else keys
    df = Counter(k for s in sets for k in s)
    W = [{k: 1. for k in s} for s in sp_]
    for i, w in enumerate(W):
        if same:
            for k in list(w):
                for k2, x in same.get(k, ()):
                    w[k2] = max(w.get(k2, 0), x)
        if years:
            w.update({("year", y): 1. for y in set(YEAR.findall(d.q[i]))})
    inv = defaultdict(list)
    for i, w in enumerate(W):
        for k, x in w.items():
            inv[k].append((i, x))
    s, n = np.zeros((len(d.q), len(sets))), np.zeros((len(d.q), len(sets)))
    for j, ks in enumerate(sets):
        for k in ks & inv.keys():
            for i, x in inv[k]:
                s[i, j] += x * np.log(len(sets) / df[k])
                n[i, j] += x
    if cover:                                                 # reward tables holding all quoted items
        s *= (n / np.maximum([[len(w)] for w in W], 1)) ** cover
    out = np.zeros((len(d.q), len(d.text)))
    if len(owner):
        np.maximum.at(out.T, owner, s.T)
    return out


def run(name, groups):
    d, A = get(name)
    d.eval("setup A", A)
    print(HEADER)
    for g in groups:
        GROUPS[g](d, A)


def g_fields(d, A):
    for fix in (False, True):
        F = Fielded(d, fields(d, fix))
        one = dict(label=1, header=1, caption=0, body=1, number=.0)
        base = f"BM25F {'clean, carried headers' if fix else 'raw labels'}"
        d.eval(base + ", equal", F.score(one))
        for k, v in (("label", 2), ("label", 4), ("header", 2), ("caption", 1), ("number", .5), ("body", .5)):
            d.eval(f"{base}, {k}={v}", F.score({**one, k: v}))
        if fix:
            best = {**one, "label": 3, "header": 2, "caption": 1}
            d.eval("BM25F label3 header2 caption1", F.score(best))
            d.eval("BM25F .. b label/header 0.3", F.score(best, dict(label=.3, header=.3, caption=0, body=.75, number=.75)))
            d.eval("BM25F .. b body 0.9", F.score(best, dict(label=.75, header=.75, caption=0, body=.9, number=.75)))
            for k1 in (.8, 3):
                d.eval(f"BM25F .. k1={k1}", F.score(best, k1=k1))
            d.eval("BM25F+ delta=1", F.score(best, delta=1))
            d.eval("BM25F+ delta=0.5", F.score(best, delta=.5))
            s = F.score(best)
            d.eval("A + BM25F", A + norm(s))
            d.eval("A + BM25F+ (delta 1)", A + norm(F.score(best, delta=1)))


def g_labels(d, A):
    V = A - norm(by_table(d, spans(d), True))
    pl = plural_map(d)
    for n, fix, sub in (("round-1 cells", False, None), ("clean labels, carried headers + sections", True, None),
                        ("clean + plural joined", True, pl)):
        T = table_sets(d, fix, sub)
        known = {k for s in T[0] for k in s}
        L = [longest(T[3](q), known) for q in d.q]
        C = contained(d, T[0], T[3])
        d.eval(f"views + {n}, quoted run", V + norm(label_score(d, T, L)))
        d.eval(f"views + {n}, any order", V + norm(label_score(d, T, C)))
        d.eval(f"views + {n}, both", V + norm(label_score(d, T, L) + label_score(d, T, C)))
        for c in (.5, 1):
            d.eval(f"views + {n}, quoted run, coverage^{c}", V + norm(label_score(d, T, L, cover=c)))
    for w in (.5, 1.5, 2):
        d.eval(f"views + {w} x (clean labels, quoted run)", V + w * norm(label_score(d, T, L)))
    gl = glued(d)
    print("glued words found:", len(gl), list(gl.items())[:6])
    F1 = Fielded(d, [{"all": t} for t in d.text])
    F2 = Fielded(d, [{"all": re.sub(r"[A-Za-z]{9,}", lambda m: gl.get(m[0].lower(), m[0]), t)} for t in d.text])
    F3 = Fielded(d, [{"all": t} for t in d.text], pl)
    for n, F in (("full text", F1), ("full text, glued words split", F2), ("full text, plurals joined", F3)):
        d.eval(n, F.score({"all": 1}))
        d.eval(f"A + {n}", A + norm(F.score({"all": 1})))


GROUPS = {"fields": g_fields, "labels": g_labels}

if __name__ == "__main__":
    from experiments.multihiertt import r2_data, r2_data_more  # noqa: F401  (the second adds its groups to the first)
    r2_data.run(sys.argv[1], sys.argv[2:])
