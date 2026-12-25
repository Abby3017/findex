"""Two ideas from recent papers, tested with bge-reranker-v2-m3 on the combined setup's list. Dev only, resumable.
python -m ...r3_focus <dataset> [depth]
focus  The reranker reads the two best pieces of a passage; a table piece always carries its caption line and header rows.
       (tables with their headers: arXiv 2605.05409; context in front of each piece: arXiv 2604.01733)
facts  Multi-hop questions are also scored fact by fact, in the reranker only (arXiv 2606.08577). Facts come from hops.py,
       whose rules were fixed before any score was seen."""
import os
import sys
import time

import numpy as np

from experiments.multihiertt.fast import Fast
from experiments.multihiertt.r2_combine import year_rule
from experiments.multihiertt.r2_data import get
from experiments.multihiertt.r2_data_best import best_scores
from experiments.multihiertt.r2_embed import SCRATCH
from experiments.multihiertt.r2_rerank import blend
from experiments.multihiertt.r3_rerank import NAME
from experiments.multihiertt.text import blocks, header_rows, windows


def pieces(t, size=900):
    """Text windows of 128 words, and table parts of about `size` characters, each with caption and header rows."""
    out, caption = [], ""
    for kind, rows in blocks(t):
        if kind == "text":
            out += windows(" ".join(rows), 128)
            caption = " ".join(rows[-1].split()[-25:])
            continue
        line = lambda r: " | ".join(" ".join(c.split()) for c in r)
        h = header_rows(rows)
        top, part = [caption] * bool(caption) + [line(r) for r in rows[:h]], []
        for r in map(line, rows[h:]):
            if part and sum(map(len, part)) + len(r) > size:
                out.append("\n".join(top + part))
                part = []
            part.append(r)
        out.append("\n".join(top + part))
        caption = ""
    return out or [t]


class Reranker:
    def __init__(self, d, dataset):
        groups = [pieces(t) for t in d.text]
        self.f = Fast(groups, "wx")
        self.flat = [x for g in groups for x in g]
        self.end = np.append(self.f.start[1:], len(self.flat))
        self.folder, self.model = f"{SCRATCH}/rerank/focus_{dataset.replace('+', '_')}", None
        os.makedirs(self.folder, exist_ok=True)

    def score(self, key, q, js):
        """One question (or fact) against passages js; the pieces shown are the best two for that same question."""
        path = f"{self.folder}/{key}.npz"
        have = dict(zip(*np.load(path).values())) if os.path.exists(path) else {}
        new = [j for j in js if j not in have]
        if new:
            if self.model is None:
                import torch
                from sentence_transformers import CrossEncoder
                self.model = CrossEncoder(NAME, device="cpu", trust_remote_code=False, max_length=640, model_kwargs={"dtype": torch.bfloat16})
            s = (self.f.score([q], 1, best=False) + self.f.score([q], 2, best=False))[0]
            show = []
            for j in new:
                a, b = self.f.start[j], self.end[j]
                show.append("\n".join(self.flat[p] for p in sorted(a + np.argsort(-s[a:b], kind="stable")[:2])))
            have |= dict(zip(new, self.model.predict([(q, x) for x in show], batch_size=8, show_progress_bar=False).tolist()))
            np.savez(path, j=np.array(list(have)), s=np.array(list(have.values())))
        return np.array([have[j] for j in js])


if __name__ == "__main__":
    dataset, depth = sys.argv[1], int((sys.argv[2:] or [20])[0])
    d, _ = get(dataset)
    C = year_rule(d, best_scores(d))
    top = np.argsort(-C, 1, kind="stable")[:, :depth]
    r, R, F, t0 = Reranker(d, dataset), np.full(C.shape, np.nan), np.full(C.shape, np.nan), time.time()
    for i, q in enumerate(d.q):
        R[i, top[i]] = F[i, top[i]] = r.score(f"{i:04d}", q, top[i])
        if d.multi[i]:
            F[i, top[i]] = R[i, top[i]] + np.mean([r.score(f"{i:04d}_{k}", x, top[i]) for k, x in enumerate(d.facts[i])], 0)
        if i % 10 == 9:
            print(f"{i + 1}/{len(d.q)} questions, {time.time() - t0:.0f}s", flush=True)
    d.eval("combined (search)", C)
    for n, x in (("focus", R), ("focus + facts", F)):
        d.eval(f"{n} only, top {depth}", blend(C, x, "only"))
        d.eval(f"combined + {n}, equal weight, top {depth}", blend(C, x))
