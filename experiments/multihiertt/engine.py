"""Small sparse BM25 over pieces. A passage scores its best piece. Ties never follow file order."""
import hashlib
from collections import Counter

import numpy as np
import scipy.sparse as sp

from experiments.multihiertt.text import FUNCTION_WORDS, stem, words


def terms(s, bigrams=False):
    w = [stem(x) for x in words(s) if x not in FUNCTION_WORDS]
    return w + [f"{a}_{b}" for a, b in zip(w, w[1:])] if bigrams else w


class BM25:
    """pieces: list per passage of piece strings (or token lists)."""

    def __init__(self, pieces, tok=terms, k1=1.5, b=0.75):
        self.tok, self.vocab = tok, {}
        rows, cols, vals, lens, self.owner = [], [], [], [], []
        for p, group in enumerate(pieces):
            for piece in group or [""]:
                t = tok(piece) if isinstance(piece, str) else piece
                r = len(lens)
                lens.append(len(t))
                self.owner.append(p)
                for w, n in Counter(t).items():
                    rows.append(r); cols.append(self.vocab.setdefault(w, len(self.vocab))); vals.append(n)
        rows, cols, tf = np.array(rows), np.array(cols), np.array(vals, float)
        lens = np.array(lens, float)
        n = len(lens)
        df = np.bincount(cols, minlength=len(self.vocab))
        self.idf = np.log(1 + (n - df + 0.5) / (df + 0.5))
        w = self.idf[cols] * tf * (k1 + 1) / (tf + k1 * (1 - b + b * lens[rows] / lens.mean()))
        self.m = sp.csr_matrix((w, (rows, cols)), shape=(n, len(self.vocab)))
        self.start = np.unique(self.owner, return_index=True)[1]

    def qmatrix(self, queries):
        """queries: strings, or {term: weight} dicts."""
        r, c, v = [], [], []
        for i, q in enumerate(queries):
            for w, x in (q if isinstance(q, dict) else Counter(self.tok(q))).items():
                if w in self.vocab:
                    r.append(i); c.append(self.vocab[w]); v.append(x)
        return sp.csr_matrix((v, (r, c)), shape=(len(queries), len(self.vocab)))

    def score(self, queries):
        """queries x passages, best piece."""
        s = (self.qmatrix(queries) @ self.m.T).toarray()
        return np.maximum.reduceat(s, self.start, axis=1)


def norm(s):
    """Per query, divide by the best score (CombMAX-style scale, no tuning)."""
    return s / np.maximum(s.max(1, keepdims=True), 1e-9)


def order_of(corpus):
    """Passage order by a hash of the text, so ties are unrelated to ids or file position."""
    return sorted(corpus, key=lambda i: hashlib.sha256(corpus[i].encode()).hexdigest())


def rank(s, ids, qids, k=1000):
    return {q: [ids[j] for j in np.argsort(-row, kind="stable")[:k]] for q, row in zip(qids, s)}


def rrf(mats, k=60):
    out = 0
    for s in mats:
        r = np.empty_like(s)
        np.put_along_axis(r, np.argsort(-s, axis=1, kind="stable"), np.arange(s.shape[1])[None].astype(float), 1)
        out = out + 1 / (k + r + 1)
    return out
