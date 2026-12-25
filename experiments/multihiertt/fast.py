"""Vectorised BM25 for words, pairs and triples: only n-grams that occur in the queries are counted."""
import re

import numpy as np
import scipy.sparse as sp

from experiments.multihiertt.text import FUNCTION_WORDS, stem

TOKEN = re.compile(r"[a-z0-9]+")


class Fast:
    def __init__(self, pieces, mode="w"):
        """mode: 'w' plain words, 's' stemmed, 'wx' / 'sx' without stop words."""
        self.vocab, self.mode, self.map = {}, mode, {}
        flat, lens, owner = [], [], []
        for p, group in enumerate(pieces):
            for piece in group or [""]:
                t = self.encode(piece, grow=True)
                flat += t
                lens.append(len(t))
                owner.append(p)
        self.flat, self.lens = np.array(flat, np.int64), np.array(lens)
        self.piece = np.repeat(np.arange(len(lens)), self.lens)
        self.start = np.unique(owner, return_index=True)[1]
        self.owner = np.array(owner)

    def encode(self, s, grow=False):
        out = []
        for w in TOKEN.findall(s.lower()):
            i = self.map.get(w)
            if i is None:
                if "x" in self.mode and w in FUNCTION_WORDS:
                    i = -1
                else:
                    k = stem(w) if "s" in self.mode else w
                    i = self.vocab.setdefault(k, len(self.vocab)) if grow else self.vocab.get(k, -2)
                if grow:
                    self.map[w] = i
            if i != -1:
                out.append(i)
        return out

    def grams(self, a, n):
        """Integer key of every n-gram in array a; -1 where a word is unknown."""
        a, v = np.asarray(a, np.int64), len(self.vocab) + 1
        if len(a) < n:
            return np.array([], np.int64)
        key, bad = np.zeros(len(a) - n + 1, np.int64), np.zeros(len(a) - n + 1, bool)
        for k in range(n):
            x = a[k:len(a) - n + 1 + k]
            key, bad = key * v + x, bad | (x < 0)
        return np.where(bad, -1, key)

    def score(self, queries, n=1, k1=1.5, b=0.75, best=True, idf=None):
        """queries x passages for n-grams of length n; the best piece per passage."""
        qg = [self.grams(self.encode(q), n) for q in queries]
        used = np.unique(np.concatenate(qg + [np.array([-1])]))
        used = used[used >= 0]
        if not len(used):
            return np.zeros((len(queries), len(self.start) if best else len(self.lens)))
        g = self.grams(self.flat, n)
        same = self.piece[:len(g)] == self.piece[n - 1:]
        col = np.minimum(np.searchsorted(used, g), len(used) - 1)
        hit = same & (used[col] == g)
        tf = sp.csr_matrix((np.ones(hit.sum()), (self.piece[:len(g)][hit], col[hit])), shape=(len(self.lens), len(used)))
        tf.sum_duplicates()
        df = np.bincount(tf.indices, minlength=len(used))
        idf = np.log(1 + (len(self.lens) - df + 0.5) / (df + 0.5))
        rows = np.repeat(np.arange(tf.shape[0]), np.diff(tf.indptr))
        tf.data = idf[tf.indices] * tf.data * (k1 + 1) / (tf.data + k1 * (1 - b + b * self.lens[rows] / self.lens.mean()))
        r = np.concatenate([np.full((x >= 0).sum(), i) for i, x in enumerate(qg)])
        c = np.searchsorted(used, np.concatenate([x[x >= 0] for x in qg]))
        q = sp.csr_matrix((np.ones(len(r)), (r, c)), shape=(len(queries), len(used)))
        s = (q @ tf.T).toarray()
        return np.maximum.reduceat(s, self.start, axis=1) if best else s
