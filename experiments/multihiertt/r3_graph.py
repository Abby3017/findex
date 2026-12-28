"""Personalised PageRank over a graph of similar passages, after T-RAG (arXiv 2504.01346, section 3.3). No labels are used.
python -m ...r3_graph <dataset>
Nodes: the top 200 of the combined setup plus the 10 nearest passages of its top 5. Links: text similarity of one kind.
Start vector: the search score ("as is", as in the paper, or raised to the 4th power so the top results dominate).
T-RAG first narrows the collection by clustering. That step saves time and can drop correct tables, so it is left out here."""
import sys

import numpy as np

from experiments.multihiertt.common import HEADER
from experiments.multihiertt.engine import norm
from experiments.multihiertt.r2_combine import year_rule
from experiments.multihiertt.r2_data import content, get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.r2_data_diag import names, tfidf
from experiments.multihiertt.r2_embed import open_data
from experiments.multihiertt.r2_embed_pretrained import encode


def pagerank(W, h, alpha, steps=60):
    W = W / np.maximum(W.sum(1, keepdims=True), 1e-12)
    v = h
    for _ in range(steps):
        v = (1 - alpha) * h + alpha * (v @ W)
    return v


if __name__ == "__main__":
    name = sys.argv[1]
    d, _ = get(name)
    C = year_rule(d, best_scores(d))
    words = tfidf([content(t) for t in d.text], high=.02, power=2)
    graphs = {"names": tfidf(names(d)), "rare words": words, "bge vectors": encode(open_data(name), "BAAI/bge-small-en-v1.5", "full")[0]}
    d.eval("combined (search)", C)
    print(HEADER)
    order = np.argsort(-C, 1, kind="stable")
    for g, X in graphs.items():
        dense = isinstance(X, np.ndarray)
        rows = lambda a: X[a] @ X.T if dense else (X[a] @ X.T).toarray()
        cand, links = [], []
        for i in range(len(C)):
            near = rows(order[i, :5])
            near[np.arange(5), order[i, :5]] = -1
            c = np.unique(np.concatenate([order[i, :200], np.argsort(-near, 1, kind="stable")[:, :10].ravel()]))
            W = X[c] @ X[c].T if dense else (X[c] @ X[c].T).toarray()
            np.fill_diagonal(W, 0)
            keep = np.sort(W, 1)[:, [-10]]                       # each passage links to its 10 nearest (their threshold tau)
            cand.append(c)
            links.append(np.where(W >= np.maximum(keep, 1e-6), W, 0))
        for power, start in ((1, "score as is"), (4, "top-heavy start")):
            for alpha in (.15, .5, .85):
                S = norm(C) * 1e-6
                for i, c in enumerate(cand):
                    h = norm(C)[i, c] ** power
                    S[i, c] += pagerank(links[i], h / h.sum(), alpha)
                d.eval(f"{g}, {start}, alpha {alpha}", S)
                if alpha == .5:
                    d.eval(f"{g}, {start}, alpha {alpha}, added to the search score", norm(C) + .5 * norm(S))
