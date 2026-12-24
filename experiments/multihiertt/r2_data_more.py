"""More data-side groups: proximity, cells, expansions, synonyms, diversity, priors."""
import re
from collections import Counter, defaultdict

import numpy as np
import scipy.sparse as sp

from experiments.multihiertt import r2_data as R
from experiments.multihiertt.engine import norm
from experiments.multihiertt.exp7_labels import YEAR, by_table, spans
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.text import is_num
from experiments.multihiertt.views import bm25

def pairs_near(d, window, gap=1):
    """BM25 over unordered question word pairs (gap 1: neighbours; 2: also one apart) within `window` words."""
    toks = [R.content(t) for t in d.text]
    vocab = {}
    flat = np.array([vocab.setdefault(w, len(vocab)) for t in toks for w in t])
    lens = np.array([len(t) for t in toks])
    doc = np.repeat(np.arange(len(toks)), lens)
    order = np.argsort(flat, kind="stable")
    st = np.searchsorted(flat[order], np.arange(len(vocab) + 1))
    at = lambda w: order[st[vocab[w]]:st[vocab[w] + 1]] if w in vocab else np.array([], int)
    out, K = np.zeros((len(d.q), len(toks))), 1.5 * (.25 + .75 * lens / lens.mean())
    memo = {}
    for i, q in enumerate(d.q):
        w = R.content(q)
        ps = {tuple(sorted((w[a], w[a + g]))) for g in range(1, gap + 1) for a in range(len(w) - g) if w[a] != w[a + g]}
        for p in ps:
            if p not in memo:
                a, b = at(p[0]), at(p[1])
                if len(a) > len(b):
                    a, b = b, a
                if not len(a):
                    memo[p] = None
                    continue
                k = np.searchsorted(b, a)
                hit = np.zeros(len(a), bool)
                for m in (np.minimum(k, len(b) - 1), np.maximum(k - 1, 0)):
                    hit |= (abs(b[m] - a) < window) & (doc[b[m]] == doc[a])
                tf = np.bincount(doc[a[hit]], minlength=len(toks)).astype(float)
                n = (tf > 0).sum()
                memo[p] = np.log(1 + (len(toks) - n + .5) / (n + .5)) * tf * 2.5 / (tf + K)
            if memo[p] is not None:
                out[i] += memo[p]
    return out


def g_near(d, A):
    for w in (4, 8, 16):
        for g in (1, 2):
            s = pairs_near(d, w, g)
            d.eval(f"unordered pairs, window {w}, up to {g} apart in question", s)
            d.eval(f"A + the same", A + norm(s))
            if w == 8:
                d.eval(f"A + half of the same", A + .5 * norm(s))


def cell_scores(d, sp_):
    """Best cell per passage: quoted labels in the row (label or section) and in the column header, year in the
    same column or row, and the cell must hold a number."""
    df, tabs = Counter(), []
    known = {k for s in sp_ for k in s}
    for j, t in enumerate(d.text):
        for _, cols, rows in R.tables(t):
            ck = [({R.label_key(c)} & known) | {("year", y) for y in YEAR.findall(c)} for c in cols]
            rk = [({R.label_key(l), R.label_key(s)} & known) | {("year", y) for y in YEAR.findall(l)} for s, l, _ in rows]
            ok = [[b < len(cells) and is_num(cells[b]) for b in range(len(cols) - 1)] for _, _, cells in rows]
            tabs.append((j, ck[1:], rk, ok))
            df.update(set().union(*ck, *rk) if rk else set())
    N = len(tabs)
    want = [set(s) | {("year", y) for y in YEAR.findall(q)} for s, q in zip(sp_, d.q)]
    inv = defaultdict(list)
    for i, w in enumerate(want):
        for k in w:
            inv[k].append(i)
    best, total = np.zeros((len(d.q), len(d.text))), np.zeros((len(d.q), len(d.text)))
    for j, ck, rk, ok in tabs:
        qs = {i for ks in (*ck, *rk) for k in ks for i in inv[k]}
        for i in qs:
            idf = lambda ks: sum(np.log(N / df[k]) for k in ks & want[i])
            c, r = [idf(k) for k in ck], [idf(k) for k in rk]
            tops = [max((x + y for y, o in zip(c, row) if o and y), default=.5 * x) for x, row in zip(r, ok) if x]
            m = max(tops + [.5 * max(c, default=0)])
            best[i, j] = max(best[i, j], m)
            total[i, j] = max(total[i, j], sum(tops))
    return best, total


def g_cells(d, A):
    L = spans(d)
    best, total = cell_scores(d, L)
    V = A - norm(by_table(d, L, True))
    for n, s in (("best cell (row label x column x year)", best), ("sum of matched rows", total)):
        d.eval(n, s)
        d.eval(f"views + {n}", V + norm(s))
        d.eval(f"A + {n}", A + norm(s))


def g_expand(d, A):
    """Question-like text per table: every label x column (no values), per cell, per row, and appended to the passage."""
    cell, row, app = [], [], []
    for t in d.text:
        c, r = [], []
        for cap, cols, rows in R.tables(t):
            yrs = " ".join(dict.fromkeys(y for h in cols for y in YEAR.findall(h)))
            heads = [h for h in dict.fromkeys(cols[1:]) if h]
            for s, l, cells in rows:
                c += [f"{l} {s} in {h}" for h in heads]
                r.append(f"{l} {s} in {yrs} {' '.join(h for h in heads if not YEAR.search(h))}")
        cell.append(c)
        row.append(r)
        app.append([t + "\n" + "\n".join(r)])
    for n, v in (("one per cell", cell), ("one per row", row), ("appended to the passage", app)):
        s = bm25(Fast(v, "wx"), d.q)
        d.eval(f"expansions, {n}", s)
        d.eval(f"A + expansions, {n}", A + norm(s))


def synonyms(T, k=3, low=.35):
    """Labels with the same neighbouring labels across tables (positive PMI, cosine) that do not share a table."""
    keys = T[0]
    df = Counter(x for s in keys for x in s)
    v = {x: i for i, x in enumerate(x for x, n in df.items() if 3 <= n)}
    r, c = zip(*[(i, v[x]) for i, s in enumerate(keys) for x in s if x in v]) if v else ((), ())
    X = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(keys), len(v)))
    co = (X.T @ X).tocoo()
    n = np.array(X.sum(0)).ravel()
    pmi = np.log(co.data * len(keys) / (n[co.row] * n[co.col]))
    ok = (pmi > 0) & (co.row != co.col) & (co.data >= 2)
    P = sp.csr_matrix((pmi[ok], (co.row[ok], co.col[ok])), shape=(len(v),) * 2)
    P = sp.diags(1 / np.maximum(np.sqrt(np.array(P.multiply(P).sum(1)).ravel()), 1e-9)) @ P
    C = co.tocsr()
    names, out = list(v), {}

    def near(x):
        if x not in v:
            return ()
        i = v[x]
        s = (P[i] @ P.T).toarray().ravel()
        together = C[i].toarray().ravel() / n[i]
        s[(together > .05)] = 0
        return [(names[j], float(s[j])) for j in np.argsort(-s)[:k] if s[j] >= low]
    return near


def g_syn(d, A):
    T = R.table_sets(d)
    known = {k for s in T[0] for k in s}
    L = [R.longest(T[3](q), known) for q in d.q]
    V = A - norm(by_table(d, spans(d), True))
    for low, k in ((.35, 3), (.5, 3), (.35, 10)):
        near = synonyms(T, k, low)
        same = {x: near(x) for s in L for x in s}
        if low == .35 and k == 3:
            print("examples:", [(" ".join(x), [(" ".join(a), round(b, 2)) for a, b in y]) for x, y in same.items() if y][:12])
        for f in (1, .5):
            sm = {x: [(a, f * b) for a, b in y] for x, y in same.items()}
            d.eval(f"views + clean labels with synonyms (cos>{low}, {k}, x{f}; {sum(map(bool, same.values()))}/{len(same)} labels)",
                   V + norm(R.label_score(d, T, L, same=sm)))


def g_div(d, A):
    keys, _, owner, _ = R.table_sets(d)
    sets = [set() for _ in d.text]
    for k, j in zip(keys, owner):
        sets[j] |= k
    jac = lambda a, b: len(sets[a] & sets[b]) / len(sets[a] | sets[b]) if sets[a] and sets[b] else 0
    gold = [{j for j, x in enumerate(d.ids) if x in d.rel[q]} for q in d.qids]
    top = np.argsort(-A, 1, kind="stable")[:, :200]
    for lim in (.3, .5, .7):
        dup = [[any(jac(a, b) >= lim for b in t[:i]) for i, a in enumerate(t[:10])] for t in top]
        hit = [[a in g for a in t[:10]] for t, g in zip(top, gold)]
        x, h = np.array(dup), np.array(hit)
        print(f"labels overlap >= {lim}: {x.sum(1).mean():.2f} of the top 10 repeat an earlier passage; correct share: repeats "
              f"{h[x].mean() if x.any() else 0:.2f}, others at the same ranks {h[:, 1:][~x[:, 1:]].mean():.2f}")
    N = norm(A)
    for lam in (.1, .2, .4, -.1, -.2):
        S = N.copy()
        for i, t in enumerate(top):
            left, got = list(t), []
            while left and len(got) < 10:
                j = max(left, key=lambda a: N[i, a] - lam * max((jac(a, b) for b in got), default=0))
                got.append(j)
                left.remove(j)
            S[i, got] = 2 - np.arange(len(got)) / 100
        d.eval(f"A, {'diversity' if lam > 0 else 'reward near-duplicates'} {abs(lam)} in the top 10", S)


def g_prior(d, A):
    ln = np.log([1 + len(t.split()) for t in d.text])
    tab = np.array(["\n|" in "\n" + t for t in d.text], float)
    ntab = np.array([len(R.tables(t)) for t in d.text], float)
    num = np.array([len(re.findall(r"\d[\d,.]*", t)) for t in d.text], float)
    z = lambda x: (x - x.mean()) / x.std()
    says = np.array([[bool(re.search(r"\btables?\b", q, re.I))] for q in d.q], float)
    N = 4 * norm(A)
    for n, p in (("length", z(ln)), ("has a table", tab), ("number of tables", z(np.log1p(ntab))), ("count of numbers", z(np.log1p(num)))):
        for w in (-.1, .1, .2):
            d.eval(f"A + {w} x {n}", N + w * p)
    d.eval("A + 0.3 x has a table, when the question says 'table'", N + .3 * says * tab)
    for w in (.25, .5, 1):
        d.eval(f"A - {w} x mean score over the other questions", N - w * (N.sum(0) - N) / (len(N) - 1))


def g_mix(d, A):
    """Proximity settings and combinations; the last ones are the candidates."""
    V = A - norm(by_table(d, spans(d), True))
    P = {(w, g): norm(pairs_near(d, w, g)) for w in (12, 16, 24, 40) for g in (2, 3)}
    for (w, g), p in P.items():
        d.eval(f"A + pairs within {w}, up to {g} apart", A + p)
    p = P[16, 2]
    for x in (.5, 1.5, 2):
        d.eval(f"A + {x} x pairs within 16, up to 2 apart", A + x * p)
    F = norm(R.Fielded(d, R.fields(d)).score(dict(label=3, header=2, caption=1, body=1, number=0), delta=1))
    for n, sub in (("", None), (", plurals joined", R.plural_map(d))):
        T = R.table_sets(d, True, sub)
        known = {k for s in T[0] for k in s}
        lab = norm(R.label_score(d, T, [R.longest(T[3](q), known) for q in d.q]) + R.label_score(d, T, R.contained(d, T[0], T[3])))
        d.eval(f"views + labels both ways{n} + pairs 16/2", V + lab + p)
        d.eval(f"views + labels both ways{n} + pairs 16/2 + BM25F+", V + lab + p + F)
    d.eval("A + pairs 16/2 + BM25F+", A + p + F)


def g_vary(d, A):
    """Leave-one-out of the four parts of A, with proximity."""
    from experiments.multihiertt.views import view
    X = {v: norm(bm25(Fast(view(v, d), "wx"), d.q)) for v in ("full", "rows+textwin", "win128/64")}
    X["labels"] = norm(by_table(d, spans(d), True))
    X["pairs"] = norm(pairs_near(d, 16, 2))
    for k in X:
        d.eval(f"all five parts without {k}", sum(x for n, x in X.items() if n != k))


R.GROUPS.update(mix=g_mix, vary=g_vary, near=g_near, cells=g_cells, expand=g_expand, syn=g_syn, div=g_div, prior=g_prior)
