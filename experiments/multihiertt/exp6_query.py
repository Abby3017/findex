"""Round 6: question-side weighting and quoted row labels. Nothing hand-listed: both come from counts."""
import sys
from collections import Counter

import numpy as np

from experiments.multihiertt.common import HEADER, Data
from experiments.multihiertt.engine import norm
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.score import load
from experiments.multihiertt.text import FUNCTION_WORDS, words
from experiments.multihiertt.views import bm25, view


def rare_words(questions, seen, limit):
    """Drop words that occur in more than `limit` of the dev questions: phrasing, not subject."""
    df = Counter(w for q in seen for w in set(words(q)))
    return [" ".join(w for w in words(q) if df[w] <= limit * len(seen)) or q for q in questions]


def label_key(s):
    return tuple(w for w in words(s) if w not in FUNCTION_WORDS)


def quoted_labels(d):
    """Cut each question into the longest runs that are row labels or headers somewhere in the corpus;
    a passage gets log(N / passages with the label) for each quoted label it has."""
    has = [{k for k in map(label_key, ls) if k and not all(w.isdigit() for w in k)} for ls in d.labels]
    df = Counter(k for s in has for k in s)
    out = np.zeros((len(d.q), len(has)))
    where = {}
    for i, q in enumerate(d.q):
        w, a = label_key(q), 0
        while a < len(w):
            n = next((n for n in range(min(12, len(w) - a), 0, -1) if w[a:a + n] in df), 0)
            if n:
                where.setdefault(w[a:a + n], []).append(i)
            a += max(n, 1)
    for j, s in enumerate(has):
        for k in s & where.keys():
            out[where[k], j] += np.log(len(has) / df[k])
    return out


if __name__ == "__main__":
    d = Data(*sys.argv[1:2])
    d.eval("(baseline)", Fast([[t] for t in d.raw]).score(d.q))
    print(HEADER)
    seen = [q for q in d.q]  # dev questions only, never labels
    lab = quoted_labels(d)
    d.eval("quoted labels alone", lab)
    base = {}
    for v in ("full", "rows+textwin", "win128/64"):
        f = Fast(view(v, d), "wx")
        base[v] = bm25(f, d.q)
        d.eval(v, base[v])
        for lim in (0.2, 0.1, 0.05):
            x = bm25(f, rare_words(d.q, seen, lim))
            d.eval(f"{v}, without words in over {lim:.0%} of questions", x)
            if lim == 0.1:
                base[v + "*"] = x
        d.eval(f"{v} + quoted labels", norm(base[v]) + norm(lab))
    for star in ("", "*"):
        s = sum(norm(base[v + star]) for v in ("full", "rows+textwin", "win128/64"))
        n = "full + rows+textwin + win128/64" + (" (rare question words)" if star else "")
        d.eval(n, s)
        d.eval(n + " + quoted labels", s + norm(lab))
