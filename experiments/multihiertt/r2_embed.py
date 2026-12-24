"""Vectors trained on the corpus only (no pretrained weights): LSA, word vectors, MaxSim, character n-grams.

python -m experiments.multihiertt.r2_embed <dataset> [lsa|words|chars|mix ...]
Every function returns questions x passages in the order of Data (d.qids, d.ids). Dev questions are only searched with, never trained on.
"""
import os
import re
import sys
import time

os.environ.setdefault("OMP_NUM_THREADS", "2")
import numpy as np
import scipy.sparse as sp
from rank_bm25 import BM25Okapi
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer, TfidfVectorizer
from sklearn.preprocessing import normalize
from sklearn.utils.extmath import randomized_svd

from experiments.multihiertt.common import Data
from experiments.multihiertt.engine import norm, rank
from experiments.multihiertt.exp7_labels import by_table, spans, views_sum
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.score import scores
from experiments.multihiertt.text import FUNCTION_WORDS
from experiments.multihiertt.views import view

SCRATCH = os.environ.get("EMBED_SCRATCH", "/tmp/claude-0/-home-user-findex/c87f6314-7b86-5d50-910c-8169d20fc7e1/scratchpad/embed")
STOP = sorted(FUNCTION_WORDS)
VIEWS = ("full", "rows+textwin", "win128/64")
T0 = time.time()


def cached(d, name, make):
    f = f"{SCRATCH}/{d.name.replace('+', '_')}.{re.sub('[^A-Za-z0-9]+', '_', name)}.npy"
    if not os.path.exists(f):
        np.save(f, make().astype(np.float32))
    return np.load(f)


def open_data(name):
    d = Data(name)
    d.name = name
    d.A = cached(d, "A", lambda: views_sum(d) + norm(by_table(d, spans(d), True)))
    d.bm25 = cached(d, "bm25", lambda: Fast([[t] for t in d.raw]).score(d.q))
    d.gold = np.array([[i in d.rel[q] for i in d.ids] for q in d.qids])
    return d


def flat(d, v):
    """Pieces of a view in one list, and where each passage starts."""
    p = view(v, d)
    p = [g or [""] for g in p]
    return [x for g in p for x in g], np.cumsum([0] + [len(g) for g in p])[:-1]


def rescale(x):
    """0 at the question's mean score, 1 at its best: cosines have a high floor that plain division would keep."""
    m = x.mean(1, keepdims=True)
    return (x - m) / np.maximum(x.max(1, keepdims=True) - m, 1e-9)


def best(q, p, start):
    """Cosine of every question with every piece, best piece per passage."""
    out = [np.maximum.reduceat(q[i:i + 32] @ p.T, start, axis=1) for i in range(0, len(q), 32)]
    return np.vstack(out)


def top(s, k=100):
    t = np.zeros(s.shape, bool)
    np.put_along_axis(t, np.argsort(-s, axis=1, kind="stable")[:, :k], True, 1)
    return t


def show(d, name, x, alone=True):
    """Alone, added to A (one more equal vote), and which correct passages the two top 100s do not share."""
    if d.base is None:
        print("(columns as common.HEADER, differences against setup A)")
        d.eval("setup A", d.A)
    if alone:
        d.eval(name, x)
    d.eval(f"A + {name}", d.A + rescale(x))
    v, a = top(x) & d.gold, top(d.A) & d.gold
    print(f"|   correct in top 100: vectors {v.sum()}, A {a.sum()}, only vectors {(v & ~a).sum()}, only A {(a & ~v).sum()}, "
          f"of {d.gold.sum()}   [{time.time() - T0:.0f}s]", flush=True)


def okapi(d):
    """rank_bm25 on the raw text, as in score.py and the project's own index."""
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    b = BM25Okapi([tok(t) for t in d.raw])
    return np.array([b.get_scores(tok(q)) for q in d.q])


def combsum(vectors, words_, w=0.8, k=100):
    """The project's mix: each list's top 100 scaled to 0..1, absent passages 0, then w * vectors + (1 - w) * BM25."""
    def scale(s):
        t = np.where(top(s, k), s, np.nan)
        lo, hi = np.nanmin(t, 1, keepdims=True), np.nanmax(t, 1, keepdims=True)
        return np.nan_to_num((t - lo) / np.maximum(hi - lo, 1e-9))
    return w * scale(vectors) + (1 - w) * scale(words_)


def clue(d, named):
    """BM25 alone, vectors alone and the 80/20 mix on the same questions. The weight is fixed, not tuned."""
    lib = cached(d, "okapi", lambda: okapi(d))
    d.eval("setup A", d.A)
    d.eval("BM25 alone, rank_bm25 weights", lib)
    d.eval("BM25 alone, standard weights", d.bm25)
    for n, x in named:
        d.eval(f"{n} alone", x)
        for b, y in (("rank_bm25", lib), ("standard", d.bm25)):
            m = combsum(x, y)
            d.eval(f"80/20 {n} + BM25 {b}", m)
            diff = scores(rank(m, d.ids, d.qids), d.rel)[:, 0] - scores(rank(y, d.ids, d.qids), d.rel)[:, 0]
            lo, hi = np.percentile(np.random.default_rng(0).choice(diff, (2000, len(diff))).mean(1), [2.5, 97.5])
            print(f"|   mix against that BM25 alone: {diff.mean():+.3f} [{lo:+.3f}, {hi:+.3f}]", flush=True)


def lsa(d, dims, v):
    """TF-IDF + truncated SVD fitted on full passages and windows, applied to the pieces of view v."""
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", stop_words=STOP, sublinear_tf=True, min_df=2, dtype=np.float32)
    fit = vec.fit_transform(flat(d, "full")[0] + flat(d, "win128/64")[0])
    basis = randomized_svd(fit, max(dims), n_iter=3, random_state=0)[2]
    q = vec.transform(d.q)
    out = {}
    for w in v:
        texts, start = flat(d, w)
        p = vec.transform(texts)
        P, Q = p @ basis.T, q @ basis.T
        for k in dims:
            out[k, w] = best(normalize(Q[:, :k]), normalize(P[:, :k]), start)
        out["none", w] = np.vstack([np.maximum.reduceat((q[i:i + 32] @ p.T).toarray(), start, axis=1) for i in range(0, len(d.q), 32)])
    return out


def word_vectors(d, dim=200, window=5, cache=True):
    """PPMI + SVD word vectors from the rows and text windows. Returns vocabulary, vectors, idf."""
    texts = flat(d, "rows+textwin")[0]
    vec = TfidfVectorizer(token_pattern=r"[a-z0-9]+", stop_words=STOP, min_df=5, dtype=np.float32)
    vec.fit(texts)
    voc, tok = vec.vocabulary_, re.compile(r"[a-z0-9]+")
    ids, piece = [], []
    for n, t in enumerate(texts):
        x = [voc[w] for w in tok.findall(t.lower()) if w in voc]
        ids += x
        piece += [n] * len(x)
    ids, piece, V = np.array(ids), np.array(piece), len(voc)
    C = sp.csr_matrix((V, V), dtype=np.float32)
    for k in range(1, window + 1):
        ok = piece[:-k] == piece[k:]
        C = C + sp.csr_matrix((np.full(ok.sum(), 1 / k, np.float32), (ids[:-k][ok], ids[k:][ok])), shape=(V, V))
    C = (C + C.T).tocoo()
    row, col = np.asarray(C.sum(1)).ravel(), np.asarray(C.sum(0)).ravel() ** 0.75
    x = np.log(C.data * col.sum() / (row[C.row] * col[C.col]))
    M = sp.csr_matrix((np.maximum(x, 0), (C.row, C.col)), shape=(V, V))
    M.eliminate_zeros()
    u, s, _ = randomized_svd(M, dim, n_iter=3, random_state=0)
    return vec, normalize(u * np.sqrt(s)).astype(np.float32)


def averaged(d, vec, W, v, centre=False):
    texts, start = flat(d, v)
    P, Q = vec.transform(texts) @ W, vec.transform(d.q) @ W
    if centre:                                           # first try: subtracting the mean lifts near-empty pieces to the top
        return best(normalize(Q - P.mean(0)), normalize(P - P.mean(0)), start)
    P, Q = normalize(P), normalize(Q)
    common = randomized_svd(P, 1, random_state=0)[2]     # remove the direction all pieces share (SIF)
    return best(normalize(Q - Q @ common.T @ common), P - P @ common.T @ common, start)


def maxsim(d, vec, W, k=1000, floor=0.0, v="full"):
    """Each question word takes its most similar word in the passage, weighted by idf. Top k of A only; the rest stay below."""
    count = TfidfVectorizer(token_pattern=r"[a-z0-9]+", vocabulary=vec.vocabulary_, binary=True, use_idf=False, norm=None)
    texts, start = flat(d, v)
    X = count.fit_transform(texts).tocsr()
    end = np.append(start[1:], len(texts))
    out = np.zeros((len(d.q), len(d.ids)), np.float32)
    for i, q in enumerate(count.transform(d.q)):
        w = q.indices
        sim = np.maximum(W[w] @ W.T - floor, 0) / (1 - floor)
        for j in np.argsort(-d.A[i], kind="stable")[:k]:
            s = 0
            for a in range(start[j], end[j]):
                t = X.indices[X.indptr[a]:X.indptr[a + 1]]
                if len(t):
                    s = max(s, float(sim[:, t].max(1) @ vec.idf_[w]))
            out[i, j] = s
    return out


def chars(d, v, n=(3, 5), idf=True):
    """Hashed character n-grams inside words, idf-weighted cosine."""
    h = HashingVectorizer(analyzer="char_wb", ngram_range=n, n_features=2 ** 20, alternate_sign=False, norm=None, dtype=np.float32)
    drop = lambda s: " ".join(w for w in re.findall(r"[a-z0-9]+", s.lower()) if w not in FUNCTION_WORDS)
    texts, start = flat(d, v)
    X = h.transform(map(drop, texts))
    tf = TfidfTransformer(sublinear_tf=True).fit(X)
    p, q = tf.transform(X), tf.transform(h.transform(map(drop, d.q)))
    p = p.T.tocsr()
    return np.vstack([np.maximum.reduceat((q[i:i + 16] @ p).toarray(), start, axis=1) for i in range(0, len(d.q), 16)])


if __name__ == "__main__":
    d = open_data(sys.argv[1])
    for what in sys.argv[2:]:
        if what == "mix":                                # after the others; reads their cached scores
            names = ("lsa 256 full", "lsa 256 win128/64", "lsa 512 win128/64", "chars rows+textwin", "tower bag", "tower attn", "tower late")
            clue(d, [(n, cached(d, n, None)) for n in names])
        if what == "lsa":
            for (k, v), x in lsa(d, (64, 128, 256, 512), VIEWS).items():
                cached(d, f"lsa {k} {v}", lambda: x)
                show(d, f"LSA {k}, {v}" if k != "none" else f"TF-IDF cosine without SVD, {v}", x)
        if what == "words":
            for dim in (100, 300):
                vec, W = word_vectors(d, dim)
                for w in ("revenue", "impairment", "2009"):
                    if w in vec.vocabulary_:
                        near = np.argsort(-W @ W[vec.vocabulary_[w]])[1:7]
                        print(w, "->", [vec.get_feature_names_out()[j] for j in near])
                for v in VIEWS:
                    show(d, f"PPMI vectors {dim}, mean subtracted, {v}",
                         cached(d, f"ppmi {dim} {v}", lambda: averaged(d, vec, W, v, True)))
                    x = cached(d, f"ppmi sif {dim} {v}", lambda: averaged(d, vec, W, v))
                    show(d, f"PPMI vectors {dim}, idf average, {v}", x)
                for fl in (0.0, 0.5, 0.99):
                    x = cached(d, f"maxsim {dim} {fl}", lambda: maxsim(d, vec, W, floor=fl))
                    show(d, f"MaxSim {dim}, floor {fl}, A's top 1,000", x)
                show(d, f"MaxSim {dim}, best window, A's top 1,000",
                     cached(d, f"maxsim {dim} win", lambda: maxsim(d, vec, W, v="win128/64")))
        if what == "chars":
            for v in ("full", "rows+textwin"):
                x = cached(d, f"chars {v}", lambda: chars(d, v))
                show(d, f"character 3-5-grams, {v}", x)
