"""Pretrained bge-small and the MiniLM reranker, on dev. python -m ...r2_models <dataset> [siblings]
Needs the vectors from r2_embed_pretrained and the scores from r2_rerank. The 80/20 weight is the project's, not tuned."""
import re
import sys

import numpy as np
from rank_bm25 import BM25Okapi

from experiments.multihiertt.common import HEADER
from experiments.multihiertt.engine import norm, rank
from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_combine import year_rule
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.r2_embed import open_data
from experiments.multihiertt.r2_embed_pretrained import score_matrix
from experiments.multihiertt.r2_rerank import blend, rerank_scores
from experiments.multihiertt.score import report

BGE, MINI = "BAAI/bge-small-en-v1.5", "cross-encoder/ms-marco-MiniLM-L6-v2"


def scale(s):
    """0..1 over each question's top 100, 0 below it: the project's CombSUM."""
    t = -np.sort(-s, 1)[:, :100]
    return np.clip((s - t[:, -1:]) / np.maximum(t[:, :1] - t[:, -1:], 1e-9), 0, 1)


if __name__ == "__main__":
    name = sys.argv[1]
    d, A = get(name)
    e = open_data(name)
    assert e.ids == d.ids and e.qids == d.qids
    C = year_rule(d, best_scores(d))
    R = rerank_scores(d, name, C, MINI)
    both = blend(C, R)
    base = rank(C, d.ids, d.qids)
    if "siblings" in sys.argv:
        from experiments.multihiertt.r2_data_sib import sibling_scores
        E = scale(score_matrix(e, BGE, "win256/0"))
        runs = {"combined + reranker + same-filing": sibling_scores(base=both),
                "combined + bge windows + same-filing": sibling_scores(base=C + E)}
    else:
        tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
        ok = BM25Okapi([tok(t) for t in d.raw])
        old, std = np.array([ok.get_scores(tok(q)) for q in d.q]), Fast([[t] for t in d.raw]).score(d.q)
        runs = {"BM25, rank_bm25": old, "BM25, standard": std}
        for v in ("full", "win256/0"):
            E = score_matrix(e, BGE, v)
            runs |= {f"bge {v} alone": E, f"80/20 bge {v} + rank_bm25": .8 * scale(E) + .2 * scale(old),
                     f"80/20 bge {v} + standard": .8 * scale(E) + .2 * scale(std),
                     f"combined + bge {v}": C + scale(E)}
        runs |= {"reranker only": blend(C, R, "only"), "combined + reranker": both}
        ce = np.argsort(-C, 1, kind="stable")[:, :100]
        be = np.argsort(-score_matrix(e, BGE, "win256/0"), 1, kind="stable")[:, :100]
        gold = [{j for j, x in enumerate(d.ids) if x in d.rel[q]} for q in d.qids]
        print("correct in combined top 100:", sum(len(g & set(c)) for g, c in zip(gold, ce.tolist())), "| only in bge's:",
              sum(len(g & set(b) - set(c)) for g, b, c in zip(gold, be.tolist(), ce.tolist())), "| of", sum(map(len, gold)))
    d.base = None
    d.eval("combined (round 2)", C)
    print(HEADER)
    for n, s in runs.items():
        report(n, d.eval(n, s), d.rel, base)
